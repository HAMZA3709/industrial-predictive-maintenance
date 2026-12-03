"""Calcul de la RUL pour NASA FD001 (run-to-failure)."""
from __future__ import annotations

import numpy as np
import pandas as pd

RUL_CAP_DEFAULT = 125


def compute_rul(df: pd.DataFrame, id_col: str = "engine_id",
                cycle_col: str = "cycle", cap: int | None = None) -> pd.Series:
    """RUL = max(cycle du moteur) - cycle courant. ``cap`` plafonne la valeur
    (RUL « piecewise linear »). Retourne une Series alignée sur ``df``."""
    if cap is not None and cap <= 0:
        raise ValueError("cap doit être strictement positif")
    max_cycle = df.groupby(id_col)[cycle_col].transform("max")
    rul = (max_cycle - df[cycle_col]).astype(float)
    if cap is not None:
        rul = rul.clip(upper=cap)
    return rul.rename("RUL" if cap is None else f"RUL_cap{cap}")


def add_rul_columns(df: pd.DataFrame, cap: int = RUL_CAP_DEFAULT) -> pd.DataFrame:
    out = df.copy()
    out["RUL"] = compute_rul(out)
    out["RUL_capped"] = compute_rul(out, cap=cap)
    return out
