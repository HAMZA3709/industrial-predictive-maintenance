"""Flux utilisateur réels exécutés via AppTest (clics, formulaires, état de session, base de données)."""
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.database import db_manager as DB
from src.services import inference as I

APP = Path(__file__).resolve().parents[1] / "app"


@pytest.fixture
def env(tmp_path, monkeypatch):
    p = tmp_path / "flow.db"; monkeypatch.setenv("PDM_DB_PATH", str(p)); DB.init_db(p); return p


def run(page): return AppTest.from_file(str(APP / page), default_timeout=180).run()


def test_planner_create_update_delete_flow(env):
    at = run("pages/8_Maintenance_Planner.py")
    at.text_area[0].input("   ")                                        # description vide : doit être refusée
    [b for b in at.button if "Créer" in b.label][0].click().run()
    assert any("obligatoire" in e.value for e in at.error) and DB.read_table("maintenance_interventions", env).empty
    at.text_area[0].input("RUL faible et anomalie soutenue")
    [b for b in at.button if "Créer" in b.label][0].click().run()
    df = DB.read_table("maintenance_interventions", env); assert len(df) == 1 and df.iloc[0].status == "Pending"
    at = run("pages/8_Maintenance_Planner.py")
    at.selectbox(key="st_new").set_value("In Progress").run()
    [b for b in at.button if b.label == "Mettre à jour"][0].click().run()
    assert DB.read_table("maintenance_interventions", env).iloc[0].status == "In Progress"
    at = run("pages/8_Maintenance_Planner.py")
    assert [b for b in at.button if b.label == "Supprimer"][0].disabled           # sans confirmation : bloqué
    at.checkbox[0].check().run(); [b for b in at.button if b.label == "Supprimer"][0].click().run()
    assert DB.read_table("maintenance_interventions", env).empty


def test_assistant_answers_match_computed_data(env):
    at = run("pages/9_AI_Assistant.py")
    snap = I.fleet_snapshot(pd.read_csv(I.CACHE), at.session_state.replay_cycle, "pred_lstm", 30, 80)
    expected = int(snap[snap.state != "Failed"].sort_values("pred").iloc[0].engine_id)
    [b for b in at.button if "priorité" in b.label][0].click().run()
    assert not at.exception
    answer = [m for m in at.session_state.chat if m["role"] == "assistant"][0]["content"]
    assert f"Moteur {expected}" in answer
    at.chat_input[0].set_value("Compare les résultats Random Forest et LSTM.").run()
    cmp_ans = at.session_state.chat[-1]["content"]; assert "LSTM" in cmp_ans and "Limites" in cmp_ans


def test_reports_pdf_generation(env):
    at = run("pages/10_Reports.py")
    [b for b in at.button if "Générer" in b.label][0].click().run()
    assert not at.exception and not at.error
    pdf, name = at.session_state.pdf; assert pdf[:5] == b"%PDF-" and name.endswith(".pdf")


def test_invalid_upload_is_rejected_gracefully(env):
    from app.components import data
    class F:  # faux fichier uploadé
        def __init__(self, name, b): self.name, self._b = name, b
        def getvalue(self): return self._b
    from src.data.loaders import DataValidationError
    with pytest.raises(DataValidationError): data.parse_upload(F("x.txt", b"1 2 3\n4 5 6\n"))
    with pytest.raises(DataValidationError): data.parse_upload(F("x.csv", b""))
    assert data.parse_upload(F("ok.csv", b"a,b\n1,2\n")).shape == (1, 2)


def test_anomaly_alert_saved(env):
    at = run("pages/5_Anomaly_Detection.py")
    [b for b in at.button if "Enregistrer les alertes" in b.label][0].click().run()
    assert not at.exception and len(DB.read_table("anomalies", env)) > 0
