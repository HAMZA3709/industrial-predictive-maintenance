"""Tests unitaires : base de données, simulateur, détection d'anomalies, assistant, risque, PDF."""
import io
from datetime import date
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from src.assistant import copilot as C
from src.database import db_manager as DB
from src.models import anomaly_detection as AD
from src.reports.pdf_report import build_engine_report
from src.services.inference import risk_level
from src.services.recommendations import recommend
from src.simulation import sensor_simulator as SIM


# ---------- base de données ----------
@pytest.fixture
def db(tmp_path):
    p = tmp_path / "t.db"; DB.init_db(p); return p


def test_db_persistence_across_connections(db):
    i = DB.add_intervention(7, "FD001", "High", "Température élevée", date(2026, 12, 1), db)
    assert DB.read_table("maintenance_interventions", db).iloc[0].status == "Pending"
    DB.update_intervention_status(i, "In Progress", db); DB.update_intervention_status(i, "Completed", db)
    row = DB.read_table("maintenance_interventions", db).iloc[0]
    assert row.status == "Completed" and row.engine_id == 7           # relu depuis le disque : persiste


def test_db_validation(db):
    with pytest.raises(ValueError): DB.add_intervention(1, "FD001", "Urgent!", "x", None, db)
    with pytest.raises(ValueError): DB.add_intervention(1, "FD001", "High", "   ", None, db)
    with pytest.raises(ValueError): DB.update_intervention_status(1, "Done", db)
    with pytest.raises(KeyError): DB.delete_intervention(999, db)
    with pytest.raises(ValueError): DB.read_table("sqlite_master", db)
    with pytest.raises(ValueError): DB.clear_table("engines", db)


def test_db_logs(db):
    DB.log_prediction("FD001", 3, 100, 55.0, 48.0, "Degraded", "30/80", db_path=db)
    DB.log_simulation("FD001", "High Temperature", 3, "{}", 40.0, 35.0, True, db)
    DB.log_anomalies(pd.DataFrame({"engine_id": [3], "cycle": [99], "anomaly_score": [-0.1], "top_sensors": ["sensor_4"]}), "FD001", db)
    assert len(DB.read_table("predictions", db)) == 1 and DB.read_table("simulation_history", db).iloc[0].ood_warning == 1
    assert len(DB.read_table("anomalies", db)) == 1


# ---------- risque / recommandations ----------
def test_risk_levels_and_invalid_thresholds():
    assert risk_level(10) == "Critical" and risk_level(50) == "Degraded" and risk_level(150) == "Healthy"
    assert risk_level(float("nan")) == "Unknown"
    with pytest.raises(ValueError): risk_level(10, critical=80, warning=30)


def test_recommendations_are_cautious_and_flag_disagreement():
    r = recommend(100.0, 40.0, "Degraded", 0.5)
    txt = " ".join(r)
    assert "divergent" in txt and "expérimentaux" in txt and "remplacent pas" in txt


# ---------- simulateur ----------
def _stats():
    S = ["a", "b"]
    return S, {"healthy_mean": pd.Series({"a": 0.0, "b": 0.0}), "std": pd.Series({"a": 2.0, "b": 1.0}),
               "direction_z": pd.Series({"a": -3.0, "b": 2.0}), "min": pd.Series({"a": -5.0, "b": -5.0}), "max": pd.Series({"a": 5.0, "b": 5.0})}


def test_scenarios_availability():
    S, st = _stats()
    assert SIM.scenario_shifts("Normal Operation", st, S, ["a"]) == {"a": 0.0, "b": 0.0}
    assert SIM.scenario_shifts("Abnormal Vibration", st, S, ["a"], has_vibration=False) is None
    assert SIM.scenario_shifts("High Temperature", st, S, []) is None
    assert SIM.scenario_shifts("Progressive Degradation", st, S, ["a"], severity=0.5) == {"a": -1.5, "b": 1.0}
    with pytest.raises(ValueError): SIM.scenario_shifts("Inconnu", st, S, [])


def test_perturbation_ramp_only_touches_last_rows_and_keeps_original():
    S, st = _stats()
    h = pd.DataFrame({"cycle": range(1, 11), "a": 1.0, "b": 1.0}); orig = h.copy()
    out = SIM.apply_perturbation(h, {"a": 2.0, "b": 0.0}, st["std"], ramp_cycles=4)
    assert (out.a.iloc[:6] == 1.0).all()                     # passé intact
    assert out.a.iloc[-1] == pytest.approx(1.0 + 2.0 * 2.0)   # décalage complet = z * std
    assert (out.b == 1.0).all()
    assert h.equals(orig)                                    # entrée non modifiée


def test_ood_report():
    S, st = _stats()
    bad = SIM.ood_report(pd.Series({"a": 9.0, "b": 0.0}), st, S)
    assert [b["sensor"] for b in bad] == ["a"]


# ---------- détection d'anomalies ----------
def test_isolation_forest_flags_shifted_points():
    rng = np.random.default_rng(0); F = ["x", "y"]
    ref = pd.DataFrame(rng.normal(0, 1, (500, 2)), columns=F)
    det = AD.fit_detector(ref, F, 0.01)
    normal = pd.DataFrame(rng.normal(0, 1, (200, 2)), columns=F); far = pd.DataFrame(rng.normal(8, 1, (200, 2)), columns=F)
    assert AD.score(det, normal).is_anomaly.mean() < 0.1
    assert AD.score(det, far).is_anomaly.mean() > 0.9
    assert (AD.sensor_contributions(det, far) > 3).all().all()
    with pytest.raises(ValueError): AD.fit_detector(ref.head(5), F)
    with pytest.raises(FileNotFoundError): AD.load("/inexistant/x.joblib")


# ---------- assistant ----------
def test_assistant_without_data_says_so_instead_of_inventing():
    out = C.rule_based_answer("Quel moteur nécessite une intervention en priorité ?", C.Context())
    assert "pas de données" in out
    assert "pas de données" in C.rule_based_answer("Compare les résultats Random Forest et LSTM", C.Context())


def test_assistant_uses_real_numbers():
    snap = pd.DataFrame({"engine_id": [1, 2, 3], "cycle": 100, "pred": [90.0, 12.0, 50.0], "state": ["Healthy", "Critical", "Degraded"], "split": "test"})
    out = C.rule_based_answer("Quel moteur en priorité ?", C.Context(snapshot=snap, cutoff_cycle=100))
    assert out.index("Moteur 2") < out.index("Moteur 3") < out.index("Moteur 1") and "12" in out


def test_assistant_env_config_and_fallback(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False); monkeypatch.delenv("LLM_API_URL", raising=False)
    assert C.llm_config() is None and C.answer("anomalies ?", C.Context())[1] == "sans LLM"
    monkeypatch.setenv("OLLAMA_MODEL", "llama3")
    assert C.llm_config()["kind"] == "ollama"
    with mock.patch("requests.post", side_effect=ConnectionError("down")):      # serveur injoignable -> repli signalé
        ans, mode = C.answer("anomalies ?", C.Context())
    assert mode == "sans LLM (repli)" and "injoignable" in ans


def test_llm_payload_contains_facts_and_no_secret(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "http://x/v1/chat"); monkeypatch.setenv("LLM_API_KEY", "SECRET123"); monkeypatch.setenv("LLM_MODEL", "m")
    resp = mock.Mock(); resp.json.return_value = {"choices": [{"message": {"content": "ok"}}]}; resp.raise_for_status = lambda: None
    with mock.patch("requests.post", return_value=resp) as post:
        ans, mode = C.answer("test", C.Context(cutoff_cycle=77))
    body = post.call_args.kwargs["json"]
    assert ans == "ok" and "77" in body["messages"][1]["content"] and "SECRET123" not in str(body)
    assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer SECRET123"


# ---------- PDF ----------
def test_pdf_report_valid():
    h = pd.DataFrame({"cycle": range(1, 61), "RUL_capped": np.linspace(60, 0, 60), "pred_rf": np.linspace(55, 5, 60), "pred_lstm": np.linspace(58, 2, 60)})
    cmp_ = pd.DataFrame({"MAE (vs plafonnée)": [12.8, 7.4], "RMSE (vs plafonnée)": [18.6, 11.2], "R² (vs plafonnée)": [0.8, 0.93]}, index=["Random Forest", "LSTM"])
    pdf = build_engine_report(5, h, 50, (30, 80), "Critical", ["Inspecter."], cmp_, h.head(3), "Explication.")
    assert pdf[:5] == b"%PDF-" and len(pdf) > 5000
    with pytest.raises(ValueError): build_engine_report(5, h, 999, (30, 80), "Critical", [], None, None, "")
