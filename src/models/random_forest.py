"""Random Forest pour l'estimation de la RUL (FD001). Entraîné sur valeurs BRUTES :
les arbres sont invariants aux transformations monotones, aucun scaler requis."""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, RandomizedSearchCV

from src.features.engineering import add_rolling_features, rolling_feature_names

PARAM_DIST = {
    "n_estimators": [100, 200, 300],
    "max_depth": [8, 12, 16, 20, None],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 5, 10],
    "max_features": ["sqrt", 0.3, 0.5, 1.0],
}


def build_features(df: pd.DataFrame, sensors: list[str], window: int = 10,
                   use_rolling: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """Retourne (df enrichi, liste des colonnes de features)."""
    if not use_rolling:
        return df, list(sensors)
    out = add_rolling_features(df, sensors, window)
    return out, list(sensors) + rolling_feature_names(sensors, window)


def tune(X, y, groups, n_iter=20, n_splits=5, seed=42, n_jobs=-1):
    """RandomizedSearchCV avec GroupKFold : un moteur n'est jamais à la fois
    en apprentissage et en validation au sein d'un pli."""
    search = RandomizedSearchCV(
        RandomForestRegressor(random_state=seed, n_jobs=1),
        PARAM_DIST, n_iter=n_iter, cv=GroupKFold(n_splits=n_splits),
        scoring="neg_root_mean_squared_error", random_state=seed, n_jobs=n_jobs, refit=True,
    )
    t0 = time.perf_counter()
    search.fit(X, y, groups=groups)
    return search, time.perf_counter() - t0


def save_bundle(model, meta: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "meta": meta}, path)


def load_bundle(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Modèle Random Forest introuvable : {path}. Lancez scripts/phase5_random_forest.py")
    return joblib.load(path)


def predict_rul(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    """Prédit la RUL pour chaque ligne de ``df`` (données BRUTES, triées par moteur/cycle)."""
    meta = bundle["meta"]
    d, feats = build_features(df, meta["sensors"], meta["rolling_window"], meta["use_rolling"])
    return bundle["model"].predict(d[feats])
