"""Preprocessing sans fuite de données : séparation par groupe, scalers ajustés
sur le train uniquement, séquences temporelles par moteur."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def constant_columns(df: pd.DataFrame, cols: list[str], tol: float = 0.0) -> list[str]:
    return [c for c in cols if df[c].std() <= tol]


def split_groups(group_ids, val_frac=0.15, test_frac=0.15, seed=42) -> dict[str, list[int]]:
    """Sépare des IDENTIFIANTS de groupes (moteurs / trajectoires), jamais des lignes."""
    ids = np.array(sorted(set(int(g) for g in group_ids)))
    if not 0 < val_frac + test_frac < 1:
        raise ValueError("val_frac + test_frac doit être dans ]0, 1[")
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_test = max(1, int(round(len(ids) * test_frac)))
    n_val = max(1, int(round(len(ids) * val_frac)))
    return {
        "test": sorted(ids[:n_test].tolist()),
        "val": sorted(ids[n_test:n_test + n_val].tolist()),
        "train": sorted(ids[n_test + n_val:].tolist()),
    }


def save_splits(splits: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(splits, indent=2))


def load_splits(path: str | Path) -> dict[str, list[int]]:
    return json.loads(Path(path).read_text())


def fit_scaler(train_df: pd.DataFrame, features: list[str]) -> MinMaxScaler:
    """Le scaler ne voit QUE les données d'entraînement."""
    return MinMaxScaler().fit(train_df[features])


def apply_scaler(df: pd.DataFrame, scaler: MinMaxScaler, features: list[str]) -> pd.DataFrame:
    out = df.copy()
    out[features] = scaler.transform(df[features])
    return out


def make_sequences(df: pd.DataFrame, features: list[str], target: str, window: int,
                   id_col: str = "engine_id", time_col: str = "cycle",
                   pad: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fenêtres glissantes par moteur (jamais à cheval sur deux moteurs).

    Une fenêtre se termine au pas t et contient les ``window`` derniers pas
    (passé uniquement). Si ``pad`` est vrai, les premiers pas (t < window) sont
    complétés en répétant la première mesure ; sinon ils sont ignorés.
    Retourne X (n, window, n_features), y (n,), ids (n,) = moteur de chaque fenêtre.
    """
    X, y, ids = [], [], []
    for gid, g in df.sort_values([id_col, time_col]).groupby(id_col):
        arr = g[features].to_numpy(dtype=np.float32)
        tgt = g[target].to_numpy(dtype=np.float32)
        if pad and len(arr) > 0:
            arr = np.vstack([np.repeat(arr[:1], window - 1, axis=0), arr])
            start = 0
        else:
            start = window - 1
        base = window - 1 if pad else 0
        for t in range(start, len(g)):
            end = t + base + 1 if pad else t + 1
            X.append(arr[end - window:end])
            y.append(tgt[t])
            ids.append(gid)
    if not X:
        return (np.empty((0, window, len(features)), np.float32),
                np.empty((0,), np.float32), np.empty((0,), int))
    return np.stack(X), np.array(y, np.float32), np.array(ids)
