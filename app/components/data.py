"""Chargements mis en cache. Chaque fonction lève une erreur explicite si un artefact manque."""
from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import streamlit as st

from src.services import inference as I
from src.data.loaders import FD001_COLUMNS, DataValidationError
from src.models import anomaly_detection as AD
from src.simulation.sensor_simulator import reference_stats


@st.cache_data(show_spinner="Chargement FD001…")
def fd001() -> pd.DataFrame:
    return I.load_fd001_ref()


@st.cache_data(show_spinner="Chargement du moteur à induction…")
def induction() -> pd.DataFrame:
    return I.load_induction_ref()


@st.cache_data(show_spinner="Chargement des prédictions…")
def predictions() -> pd.DataFrame:
    return I.build_prediction_cache()


@st.cache_resource(show_spinner="Chargement du Random Forest…")
def rf_bundle():
    from src.models import random_forest as RF
    return RF.load_bundle(I.MODELS / "random_forest_best.joblib")


@st.cache_resource(show_spinner="Chargement du LSTM…")
def lstm_bundle():
    from src.models import lstm as L
    return L.load_bundle(I.MODELS / "lstm_best.keras")


@st.cache_resource
def detector(name: str):
    return AD.load(I.MODELS / f"isolation_forest_{name}.joblib")


@st.cache_data(show_spinner="Calcul des scores d'anomalie…")
def fd001_anomaly_scores() -> pd.DataFrame:
    ref = fd001(); det = detector("fd001")
    s = AD.score(det, ref); out = ref[["engine_id", "cycle"]].join(s)
    out["sustained"] = out.groupby("engine_id").is_anomaly.transform(lambda x: x.rolling(3).sum().eq(3))
    return out


@st.cache_data
def fd001_stats() -> dict:
    ref = fd001(); tr = ref[ref.split == "train"]; S = I.fd001_sensors()
    last = tr.groupby("engine_id").cycle.transform("max")
    return reference_stats(tr, S, tr.RUL > 125, tr.cycle >= last - 4)


@st.cache_data
def induction_stats() -> dict:
    ind = induction(); tr = ind[ind.split == "train"]; F = I.preprocessing_config()["induction"]["features"]
    return reference_stats(tr, F, tr.step < 90, tr.step >= 225)


def read_json(name: str) -> dict:
    p = I.GEN / name
    return json.loads(p.read_text()) if p.exists() else {}


def read_csv_safe(path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def parse_upload(file) -> pd.DataFrame:
    """NASA TXT (26 colonnes sans en-tête) ou CSV avec en-tête. Lève DataValidationError si invalide."""
    name = file.name.lower(); raw = file.getvalue()
    try:
        if name.endswith(".txt"):
            df = pd.read_csv(io.BytesIO(raw), sep=r"\s+", header=None).dropna(axis=1, how="all")
            if df.shape[1] != len(FD001_COLUMNS):
                raise DataValidationError(f"Format NASA attendu : {len(FD001_COLUMNS)} colonnes, {df.shape[1]} trouvées.")
            df.columns = FD001_COLUMNS
            return df
        df = pd.read_csv(io.BytesIO(raw))
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        raise DataValidationError(f"Fichier illisible : {e}")
    if df.empty or df.shape[1] < 2:
        raise DataValidationError("Le fichier est vide ou n'a pas assez de colonnes.")
    return df


def predict_both(df: pd.DataFrame) -> pd.DataFrame:
    """RF + LSTM sur des données BRUTES (engine_id, cycle, capteurs), avec modèles en cache."""
    from src.models import lstm as L
    from src.models import random_forest as RF
    d = df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    out = d[["engine_id", "cycle"]].copy()
    out["pred_rf"] = RF.predict_rul(rf_bundle(), d)
    return out.merge(L.predict_rul(lstm_bundle(), d), on=["engine_id", "cycle"])


@st.cache_data
def rf_shap_global():
    """(valeurs SHAP, X échantillon) calculés par scripts/phase12_xai_cache.py ; None si absent."""
    import numpy as np
    p = I.PROC / "xai/rf_shap.npz"
    if not p.exists():
        return None
    z = np.load(p); X = pd.read_csv(I.PROC / "xai/rf_shap_X.csv", index_col=0)
    return z["shap"], X


def rf_explain(engine_id: int, cycle: int) -> pd.DataFrame:
    """Contributions SHAP du RF pour UNE prédiction (engine_id, cycle) de FD001."""
    from src.explainability import shap_analysis as X
    from src.models import random_forest as RF
    b = rf_bundle(); m = b["meta"]; ref = fd001()
    d, _ = RF.build_features(ref[ref.engine_id == engine_id].sort_values("cycle"), m["sensors"], m["rolling_window"], m["use_rolling"])
    row = d[d.cycle == cycle]
    if row.empty:
        raise ValueError(f"Cycle {cycle} absent pour le moteur {engine_id}")
    return X.rf_explain_row(b, row)
