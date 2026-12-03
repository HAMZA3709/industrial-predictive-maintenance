"""Chargement et validation des deux jeux de données.

Règle de conception : aucune hypothèse silencieuse. Chaque chargeur vérifie la
structure réelle du fichier et lève ``DataValidationError`` si elle ne
correspond pas à ce qui est documenté.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Schéma documenté NASA C-MAPSS : id, cycle, 3 paramètres opérationnels, 21 capteurs
FD001_COLUMNS = (
    ["engine_id", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

INDUCTION_COLUMNS = [
    "DC_Bus_Voltage", "Frequency", "High_Resolution_Output_Current",
    "Output_Current", "Output_Voltage", "Speed", "Temperature",
    "RUL_hours", "Load_Index", "Power", "Thermal_Load",
]
INDUCTION_TARGET = "RUL_hours"


class DataValidationError(ValueError):
    """Le fichier ne correspond pas à la structure attendue."""


def load_fd001(path: str | Path) -> pd.DataFrame:
    """Charge train_FD001.txt (séparé par espaces, sans en-tête, 26 colonnes)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")
    raw = pd.read_csv(path, sep=r"\s+", header=None)
    # Certaines versions du fichier contiennent 2 colonnes vides finales (NaN)
    raw = raw.dropna(axis=1, how="all")
    if raw.shape[1] != len(FD001_COLUMNS):
        raise DataValidationError(
            f"{path.name} : {raw.shape[1]} colonnes, {len(FD001_COLUMNS)} attendues "
            "(format NASA C-MAPSS)."
        )
    df = raw.copy()
    df.columns = FD001_COLUMNS
    df["engine_id"] = df["engine_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    _validate_fd001(df)
    return df


def _validate_fd001(df: pd.DataFrame) -> None:
    if df.isna().any().any():
        raise DataValidationError("Valeurs manquantes inattendues dans FD001.")
    for eid, g in df.groupby("engine_id"):
        if not np.array_equal(g["cycle"].to_numpy(), np.arange(1, len(g) + 1)):
            raise DataValidationError(
                f"Moteur {eid} : cycles non contigus ou non triés à partir de 1."
            )


def infer_induction_trajectories(
    rul: np.ndarray, jump_threshold: float = 1000.0
) -> np.ndarray:
    """Reconstruit des identifiants de trajectoire à partir de la colonne RUL.

    Le fichier ne contient AUCUN identifiant de run. Constat empirique : la RUL
    décroît (avec du bruit) puis REMONTE brutalement au début de chaque nouvelle
    trajectoire. Un saut positif > ``jump_threshold`` marque donc une frontière.

    C'est une INFÉRENCE, pas une donnée d'origine ; elle doit être validée
    (longueurs régulières, cohérence avec les capteurs) avant usage et sert
    uniquement à éviter la fuite de données (séparation par groupe).
    """
    rul = np.asarray(rul, dtype=float)
    boundaries = np.where(np.diff(rul) > jump_threshold)[0] + 1
    ids = np.zeros(len(rul), dtype=int)
    for b in boundaries:
        ids[b:] += 1
    return ids


def load_induction(
    path: str | Path, jump_threshold: float = 1000.0
) -> pd.DataFrame:
    """Charge induction_OTG_motor.csv et ajoute ``trajectory_id`` et ``step``
    (colonnes INFÉRÉES, voir ``infer_induction_trajectories``)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")
    df = pd.read_csv(path)
    missing = [c for c in INDUCTION_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"{path.name} : colonnes manquantes {missing}")
    if df[INDUCTION_COLUMNS].isna().any().any():
        raise DataValidationError("Valeurs manquantes inattendues (induction).")
    df = df.reset_index(drop=True)
    df["trajectory_id"] = infer_induction_trajectories(
        df[INDUCTION_TARGET].to_numpy(), jump_threshold
    )
    df["step"] = df.groupby("trajectory_id").cumcount()
    return df
