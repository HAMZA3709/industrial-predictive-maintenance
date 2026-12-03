"""PHASE 1 — Inspection réelle des deux jeux de données.
Écrit reports/generated/phase1_diagnostic.json et phase1_diagnostic.md.
Usage : python scripts/phase1_inspection.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.loaders import (INDUCTION_TARGET, load_fd001, load_induction)  # noqa: E402

OUT = ROOT / "reports" / "generated"
OUT.mkdir(parents=True, exist_ok=True)


def variable_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df.describe().T[["mean", "std", "min", "max"]]
    d["n_unique"] = df.nunique()
    d["dtype"] = df.dtypes.astype(str)
    d["constant"] = d["n_unique"] == 1
    return d


def main() -> dict:
    fd = load_fd001(ROOT / "data/raw/train_FD001.txt")
    ind = load_induction(ROOT / "data/raw/induction_OTG_motor.csv")

    life = fd.groupby("engine_id")["cycle"].max()
    sensors = [c for c in fd.columns if c.startswith("sensor_")]
    const_fd = [c for c in fd.columns[2:] if fd[c].nunique() == 1]

    traj_len = ind.groupby("trajectory_id").size()
    feats_ind = [c for c in ind.columns
                 if c not in (INDUCTION_TARGET, "trajectory_id", "step")]
    corr_global = ind[feats_ind + [INDUCTION_TARGET]].corr()[INDUCTION_TARGET]
    p_vi = (ind["Output_Voltage"] * ind["Output_Current"])

    rep = {
        "fd001": {
            "shape": list(fd.shape), "n_engines": int(fd.engine_id.nunique()),
            "missing": int(fd.isna().sum().sum()), "duplicates": int(fd.duplicated().sum()),
            "life_cycles": {k: float(v) for k, v in life.describe().items()},
            "constant_columns": const_fd,
            "informative_sensors": [s for s in sensors if s not in const_fd],
            "rul_label_in_file": False,
        },
        "induction": {
            "shape": list(ind.shape), "missing": int(ind.isna().sum().sum()),
            "duplicates": int(ind.drop(columns=["trajectory_id", "step"]).duplicated().sum()),
            "rul_label_in_file": True,
            "rul_zero_rows": int((ind[INDUCTION_TARGET] == 0).sum()),
            "inferred_trajectories": int(traj_len.size),
            "trajectory_length_unique": sorted(traj_len.unique().tolist()),
            "corr_with_rul_global": corr_global.drop(INDUCTION_TARGET).round(3).to_dict(),
            "power_equals_V_times_I_max_rel_err": float(((ind.Power - p_vi).abs() / ind.Power).max()),
        },
    }
    (OUT / "phase1_diagnostic.json").write_text(json.dumps(rep, indent=2))

    md = ["# Phase 1 — Diagnostic des datasets\n",
          "## FD001 (NASA C-MAPSS)\n", variable_table(fd).round(4).to_markdown(), "\n",
          "## induction_OTG_motor\n",
          variable_table(ind.drop(columns=["trajectory_id", "step"])).round(4).to_markdown(), "\n"]
    (OUT / "phase1_diagnostic.md").write_text("\n".join(md))
    return rep


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
