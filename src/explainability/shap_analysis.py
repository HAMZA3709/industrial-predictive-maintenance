"""Explicabilité. SHAP (TreeExplainer) pour le Random Forest ; analyse de perturbation
(permutation / occlusion) pour le LSTM. Ce sont des attributions du MODÈLE, pas des causes physiques."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rf_shap(bundle: dict, X: pd.DataFrame, max_rows: int = 600, seed: int = 42):
    import shap
    feats = bundle["meta"]["features"]
    Xs = X[feats].sample(min(max_rows, len(X)), random_state=seed) if len(X) > max_rows else X[feats]
    explainer = shap.TreeExplainer(bundle["model"])
    sv = explainer.shap_values(Xs)
    return explainer, sv, Xs


def rf_explain_row(bundle: dict, row: pd.DataFrame) -> pd.DataFrame:
    """Contribution SHAP de chaque variable pour UNE prédiction (somme + base = prédiction)."""
    import shap
    feats = bundle["meta"]["features"]
    ex = shap.TreeExplainer(bundle["model"]); sv = ex.shap_values(row[feats])[0]
    base = float(np.ravel(ex.expected_value)[0])
    df = pd.DataFrame({"feature": feats, "value": row[feats].iloc[0].to_numpy(), "shap": sv})
    df.attrs["base_value"] = base; df.attrs["prediction"] = float(base + sv.sum())
    return df.reindex(df.shap.abs().sort_values(ascending=False).index).reset_index(drop=True)


def lstm_permutation_importance(model, X: np.ndarray, y_true: np.ndarray, features: list[str],
                                target_scale: float, n_repeats: int = 3, seed: int = 42) -> pd.DataFrame:
    """Hausse du RMSE quand les valeurs d'UN capteur sont permutées entre échantillons (structure temporelle de
    chaque fenêtre conservée). Plus la hausse est grande, plus le modèle s'appuie sur ce capteur."""
    rng = np.random.default_rng(seed)
    base = np.sqrt(np.mean((model.predict(X, verbose=0).ravel() * target_scale - y_true) ** 2))
    rows = []
    for j, f in enumerate(features):
        inc = []
        for _ in range(n_repeats):
            Xp = X.copy(); Xp[:, :, j] = X[rng.permutation(len(X)), :, j]
            inc.append(np.sqrt(np.mean((model.predict(Xp, verbose=0).ravel() * target_scale - y_true) ** 2)) - base)
        rows.append({"sensor": f, "rmse_increase": float(np.mean(inc)), "std": float(np.std(inc))})
    out = pd.DataFrame(rows).sort_values("rmse_increase", ascending=False).reset_index(drop=True)
    out.attrs["baseline_rmse"] = float(base)
    return out


def lstm_occlusion_row(model, window: np.ndarray, features: list[str], baseline: np.ndarray, target_scale: float) -> pd.DataFrame:
    """Pour UNE fenêtre (window, n_features) : variation de la prédiction quand chaque capteur est remplacé
    par sa valeur de référence (baseline, dans l'espace normalisé). Négatif = le capteur « tire » la RUL vers le bas."""
    p0 = float(model.predict(window[None], verbose=0).ravel()[0] * target_scale)
    rows = []
    for j, f in enumerate(features):
        w = window.copy(); w[:, j] = baseline[j]
        p = float(model.predict(w[None], verbose=0).ravel()[0] * target_scale)
        rows.append({"sensor": f, "effect_on_prediction": p0 - p})   # p0 - p : contribution du capteur observé
    out = pd.DataFrame(rows).reindex()
    out = out.reindex(out.effect_on_prediction.abs().sort_values(ascending=False).index).reset_index(drop=True)
    out.attrs["prediction"] = p0
    return out
