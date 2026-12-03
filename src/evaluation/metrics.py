"""Métriques de régression de la RUL."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def nasa_score(y_true, y_pred) -> float:
    """Score asymétrique C-MAPSS (PHM08) : pénalise plus les prédictions tardives
    (d = pred - true > 0) que les précoces. Plus bas = mieux."""
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def evaluate(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true et y_pred doivent avoir la même forme non vide")
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)) if (y_true.size > 1 and np.var(y_true) > 0) else float("nan"),  # indéfini si y_true constant
        "NASA_score": nasa_score(y_true, y_pred),
        "n": int(y_true.size),
    }


def last_cycle_mask(engine_ids, cycles) -> np.ndarray:
    """Masque booléen du dernier cycle observé de chaque moteur."""
    import pandas as pd
    df = pd.DataFrame({"e": engine_ids, "c": cycles})
    return (df.c == df.groupby("e").c.transform("max")).to_numpy()
