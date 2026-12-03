"""Couche de services (sans Streamlit) : chargement, prédictions, niveaux de risque.
Aucune valeur n'est inventée : si un modèle ou un fichier manque, une exception explicite est levée."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loaders import load_fd001, load_induction
from src.data.preprocessing import load_splits
from src.features.rul import add_rul_columns

ROOT = Path(__file__).resolve().parents[2]
RAW, PROC, MODELS, GEN = ROOT / "data/raw", ROOT / "data/processed", ROOT / "models", ROOT / "reports/generated"
CACHE = PROC / "all_predictions.csv"

# Seuils EXPÉRIMENTALS (configurables dans l'UI) — pas des seuils industriels.
DEFAULT_CRITICAL, DEFAULT_WARNING = 30, 80
LEVELS = ("Healthy", "Degraded", "Critical")

# Noms documentés dans C-MAPSS (PAS dans le fichier, qui est anonymisé).
FD001_DOC_NAMES = {
    "sensor_2": "T24 – temp. sortie LPC", "sensor_3": "T30 – temp. sortie HPC", "sensor_4": "T50 – temp. sortie LPT",
    "sensor_7": "P30 – pression sortie HPC", "sensor_8": "Nf – vitesse fan physique", "sensor_9": "Nc – vitesse cœur physique",
    "sensor_11": "Ps30 – pression statique HPC", "sensor_12": "phi – ratio carburant/Ps30", "sensor_13": "NRf – vitesse fan corrigée",
    "sensor_14": "NRc – vitesse cœur corrigée", "sensor_15": "BPR – taux de dilution", "sensor_17": "htBleed – enthalpie purge",
    "sensor_20": "W31 – débit refroidissement HPT", "sensor_21": "W32 – débit refroidissement LPT",
}
FD001_TEMPERATURE_SENSORS = ["sensor_2", "sensor_3", "sensor_4"]


class ModelNotAvailable(RuntimeError):
    pass


def risk_level(rul: float | None, critical: float = DEFAULT_CRITICAL, warning: float = DEFAULT_WARNING) -> str:
    if rul is None or (isinstance(rul, float) and np.isnan(rul)):
        return "Unknown"
    if critical >= warning:
        raise ValueError("Le seuil critique doit être inférieur au seuil d'avertissement.")
    return "Critical" if rul <= critical else "Degraded" if rul <= warning else "Healthy"


def preprocessing_config() -> dict:
    p = PROC / "preprocessing_config.json"
    if not p.exists():
        raise FileNotFoundError("preprocessing_config.json absent : lancez scripts/phase3_preprocessing.py")
    return json.loads(p.read_text())


def fd001_sensors() -> list[str]:
    return preprocessing_config()["fd001"]["sensors"]


def load_fd001_ref() -> pd.DataFrame:
    """FD001 brut + RUL + colonne split (train/val/test)."""
    df = add_rul_columns(load_fd001(RAW / "train_FD001.txt"))
    sp = load_splits(PROC / "fd001_splits.json")
    m = {e: k for k, v in sp.items() for e in v}
    df["split"] = df.engine_id.map(m)
    return df


def load_induction_ref() -> pd.DataFrame:
    df = load_induction(RAW / "induction_OTG_motor.csv")
    sp = load_splits(PROC / "induction_splits.json")
    df["split"] = df.trajectory_id.map({e: k for k, v in sp.items() for e in v})
    return df


def models_status() -> dict[str, bool]:
    return {"Random Forest (FD001)": (MODELS / "random_forest_best.joblib").exists(),
            "LSTM (FD001)": (MODELS / "lstm_best.keras").exists(),
            "Isolation Forest (FD001)": (MODELS / "isolation_forest_fd001.joblib").exists(),
            "Isolation Forest (induction)": (MODELS / "isolation_forest_induction.joblib").exists(),
            "RF RUL (induction)": (MODELS / "induction_rf.joblib").exists()}


def predict_rf(df_raw: pd.DataFrame) -> pd.DataFrame:
    from src.models import random_forest as RF
    b = RF.load_bundle(MODELS / "random_forest_best.joblib")
    d = df_raw.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    out = d[["engine_id", "cycle"]].copy(); out["pred_rf"] = RF.predict_rul(b, d)
    return out


def predict_lstm(df_raw: pd.DataFrame) -> pd.DataFrame:
    from src.models import lstm as L
    b = L.load_bundle(MODELS / "lstm_best.keras")
    return L.predict_rul(b, df_raw)


def build_prediction_cache(force: bool = False) -> pd.DataFrame:
    """Prédictions RF + LSTM réelles pour chaque cycle de chaque moteur FD001 (mise en cache disque)."""
    if CACHE.exists() and not force:
        return pd.read_csv(CACHE)
    for name, ok in models_status().items():
        if name in ("Random Forest (FD001)", "LSTM (FD001)") and not ok:
            raise ModelNotAvailable(f"{name} non entraîné : lancez les scripts phase5/phase6.")
    ref = load_fd001_ref()
    out = ref[["engine_id", "cycle", "RUL", "RUL_capped", "split"]].sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    rf = predict_rf(ref); ls = predict_lstm(ref)
    out = out.merge(rf, on=["engine_id", "cycle"]).merge(ls, on=["engine_id", "cycle"])
    out.to_csv(CACHE, index=False)
    return out


def fleet_snapshot(preds: pd.DataFrame, cutoff_cycle: int, model: str = "pred_lstm",
                   critical: float = DEFAULT_CRITICAL, warning: float = DEFAULT_WARNING) -> pd.DataFrame:
    """État de la flotte au cycle ``cutoff_cycle`` (REJEU : les moteurs déjà arrivés en fin
    de vie à ce cycle sont marqués 'Failed')."""
    rows = []
    for eid, g in preds.groupby("engine_id"):
        life = int(g.cycle.max())
        if life < cutoff_cycle:
            rows.append(dict(engine_id=eid, cycle=life, pred=np.nan, true_RUL=0.0, state="Failed", split=g.split.iloc[0])); continue
        r = g[g.cycle == cutoff_cycle].iloc[0]
        rows.append(dict(engine_id=eid, cycle=cutoff_cycle, pred=float(r[model]), true_RUL=float(r.RUL),
                         state=risk_level(float(r[model]), critical, warning), split=r.split))
    return pd.DataFrame(rows)
