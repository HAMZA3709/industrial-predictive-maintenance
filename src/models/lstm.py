"""LSTM (TensorFlow/Keras) pour l'estimation de la RUL sur fenêtres glissantes."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.preprocessing import apply_scaler, make_sequences


def set_seed(seed: int = 42) -> None:
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)


def build_lstm(window: int, n_features: int, units=(64, 32), dropout=0.2, dense=16, lr=1e-3):
    """Architecture de référence du cahier des charges :
    LSTM(64, seq) -> Dropout -> LSTM(32) -> Dropout -> Dense(16, relu) -> Dense(1, linear)."""
    import tensorflow as tf
    L = tf.keras.layers
    m = tf.keras.Sequential([
        L.Input(shape=(window, n_features)),
        L.LSTM(units[0], return_sequences=True),
        L.Dropout(dropout),
        L.LSTM(units[1]),
        L.Dropout(dropout),
        L.Dense(dense, activation="relu"),
        L.Dense(1, activation="linear"),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="mse", metrics=["mae"])
    return m


def get_callbacks(checkpoint_path: str | Path, patience=10):
    import tensorflow as tf
    C = tf.keras.callbacks
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
    return [
        C.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        C.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(2, patience // 3), min_lr=1e-5),
        C.ModelCheckpoint(str(checkpoint_path), monitor="val_loss", save_best_only=True),
    ]


def save_bundle(model, meta: dict, scaler, model_path: str | Path) -> None:
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    model_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    joblib.dump(scaler, model_path.with_suffix(".scaler.joblib"))


def load_bundle(model_path: str | Path) -> dict:
    import tensorflow as tf
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Modèle LSTM introuvable : {model_path}. Lancez scripts/phase6_lstm.py")
    return {
        "model": tf.keras.models.load_model(model_path),
        "meta": json.loads(model_path.with_suffix(".meta.json").read_text()),
        "scaler": joblib.load(model_path.with_suffix(".scaler.joblib")),
    }


def predict_rul(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Prédit la RUL à CHAQUE cycle de ``df`` (données BRUTES, un ou plusieurs moteurs).
    Retourne un DataFrame (engine_id, cycle, pred_lstm). Les premiers cycles (< window)
    sont complétés par répétition de la première mesure (signalé dans le rapport)."""
    meta = bundle["meta"]
    feats = meta["features"]
    d = df.sort_values(["engine_id", "cycle"]).copy()
    d["_y"] = 0.0
    d = apply_scaler(d, bundle["scaler"], feats)
    X, _, ids = make_sequences(d, feats, "_y", meta["window"], pad=True)
    pred = bundle["model"].predict(X, verbose=0).ravel() * meta["target_scale"]
    out = d[["engine_id", "cycle"]].reset_index(drop=True)
    out["pred_lstm"] = pred
    return out
