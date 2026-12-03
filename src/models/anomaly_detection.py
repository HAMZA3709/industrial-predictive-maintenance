"""Détection d'anomalies non supervisée (Isolation Forest).

IMPORTANT : aucun des deux fichiers ne contient de label d'anomalie. Le détecteur
est ajusté sur une phase supposée « saine » (début de vie), HYPOTHÈSE explicite.
Une anomalie détectée n'est PAS une prédiction de panne : c'est une observation
atypique par rapport à cette phase de référence.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def fit_detector(X_ref: pd.DataFrame, features: list[str], contamination_quantile: float = 0.01,
                 seed: int = 42, n_estimators: int = 200) -> dict:
    """Ajuste scaler + IsolationForest sur X_ref ; le seuil d'alerte est le quantile bas
    (``contamination_quantile``) des scores de la référence."""
    if len(X_ref) < 20:
        raise ValueError("Référence trop petite pour ajuster le détecteur.")
    sc = StandardScaler().fit(X_ref[features])
    iso = IsolationForest(n_estimators=n_estimators, random_state=seed, n_jobs=1).fit(sc.transform(X_ref[features]))
    ref_scores = iso.decision_function(sc.transform(X_ref[features]))
    return {"scaler": sc, "model": iso, "features": list(features),
            "threshold": float(np.quantile(ref_scores, contamination_quantile)), "seed": seed}


def score(det: dict, df: pd.DataFrame) -> pd.DataFrame:
    """decision_function : plus BAS = plus anormal. ``is_anomaly`` = score < seuil."""
    Z = det["scaler"].transform(df[det["features"]])
    s = det["model"].decision_function(Z)
    return pd.DataFrame({"anomaly_score": s, "is_anomaly": s < det["threshold"]}, index=df.index)


def sensor_contributions(det: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Indication (heuristique, non causale) des capteurs impliqués : écart absolu
    standardisé à la référence (z-score) de chaque capteur."""
    Z = np.abs(det["scaler"].transform(df[det["features"]]))
    return pd.DataFrame(Z, index=df.index, columns=det["features"])


def save(det: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True); joblib.dump(det, path)


def load(path: str | Path) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"Détecteur introuvable : {path}. Lancez scripts/phase7b_induction_anomaly.py")
    return joblib.load(path)
