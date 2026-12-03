"""Features causales (passé uniquement) pour le Random Forest."""
from __future__ import annotations

import pandas as pd


def add_rolling_features(df: pd.DataFrame, sensors: list[str], window: int = 10,
                         id_col: str = "engine_id", time_col: str = "cycle") -> pd.DataFrame:
    """Moyenne et écart-type glissants par moteur, calculés sur les ``window``
    derniers cycles (incluant le courant). Aucune information future n'est utilisée.
    NB : à utiliser sur des données déjà triées ; les premiers cycles utilisent
    la fenêtre partielle disponible (min_periods=1)."""
    out = df.sort_values([id_col, time_col]).copy()
    g = out.groupby(id_col)
    for s in sensors:
        out[f"{s}_rmean{window}"] = g[s].transform(lambda x: x.rolling(window, min_periods=1).mean())
        out[f"{s}_rstd{window}"] = g[s].transform(lambda x: x.rolling(window, min_periods=1).std()).fillna(0.0)
    return out.sort_index()


def rolling_feature_names(sensors: list[str], window: int = 10) -> list[str]:
    return [f"{s}_{k}{window}" for s in sensors for k in ("rmean", "rstd")]
