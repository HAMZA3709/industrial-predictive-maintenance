"""Simulation de capteurs. Les valeurs simulées sont des PERTURBATIONS d'historiques réels
exprimées en écarts-types ; elles ne sont jamais des mesures industrielles."""
from __future__ import annotations

import numpy as np
import pandas as pd

SCENARIOS = ["Normal Operation", "Progressive Degradation", "High Temperature", "Abnormal Vibration", "Critical Condition"]


def reference_stats(ref: pd.DataFrame, sensors: list[str], healthy_mask, failure_mask) -> dict:
    """Statistiques issues des données d'ENTRAÎNEMENT : sain (moyenne, écart-type), fin de vie, bornes."""
    h, f = ref[healthy_mask], ref[failure_mask]
    std = h[sensors].std().replace(0, 1e-9)
    return {"healthy_mean": h[sensors].mean(), "std": std,
            "direction_z": ((f[sensors].mean() - h[sensors].mean()) / std),   # direction de dégradation observée
            "min": ref[sensors].min(), "max": ref[sensors].max()}


def scenario_shifts(name: str, stats: dict, sensors: list[str], temperature_sensors: list[str],
                    severity: float = 1.0, temp_sigma: float = 3.0, has_vibration: bool = False) -> dict[str, float] | None:
    """Décalages (en écarts-types) par capteur. None si le scénario est inapplicable aux colonnes disponibles."""
    z0 = {s: 0.0 for s in sensors}
    if name == "Normal Operation":
        return z0
    if name == "Progressive Degradation":
        return {s: float(stats["direction_z"][s]) * severity for s in sensors}
    if name == "Critical Condition":
        return {s: float(stats["direction_z"][s]) * max(severity, 1.0) for s in sensors}
    if name == "High Temperature":
        if not temperature_sensors:
            return None
        return {s: (temp_sigma if s in temperature_sensors else 0.0) for s in sensors}
    if name == "Abnormal Vibration":
        return None if not has_vibration else z0
    raise ValueError(f"Scénario inconnu : {name}")


def apply_perturbation(history: pd.DataFrame, shifts_z: dict[str, float], std: pd.Series, ramp_cycles: int = 10) -> pd.DataFrame:
    """Perturbe les ``ramp_cycles`` derniers cycles : rampe linéaire de 0 au décalage complet."""
    out = history.sort_values("cycle").copy()
    n = len(out); r = max(1, min(ramp_cycles, n))
    ramp = np.zeros(n); ramp[n - r:] = np.linspace(1 / r, 1.0, r)
    for s, z in shifts_z.items():
        if z:
            out[s] = out[s].to_numpy() + ramp * z * float(std[s])
    return out


def ood_report(row: pd.Series, stats: dict, sensors: list[str], tol: float = 0.0) -> list[dict]:
    """Capteurs dont la valeur simulée sort de l'intervalle [min, max] observé à l'entraînement."""
    bad = []
    for s in sensors:
        lo, hi = stats["min"][s], stats["max"][s]
        v = float(row[s])
        if v < lo - tol or v > hi + tol:
            bad.append({"sensor": s, "value": v, "train_min": float(lo), "train_max": float(hi)})
    return bad
