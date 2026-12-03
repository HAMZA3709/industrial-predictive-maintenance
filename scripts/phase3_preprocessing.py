"""PHASE 3 : preprocessing FD001 + induction. Séparations par groupe, scalers
ajustés sur le train uniquement, jeux sauvegardés dans data/processed/."""
import json, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.data.loaders import load_fd001, load_induction, INDUCTION_TARGET
from src.data.preprocessing import split_groups, save_splits, fit_scaler, apply_scaler
from src.features.rul import add_rul_columns
from src.features.engineering import add_rolling_features, rolling_feature_names

PROC = ROOT / "data/processed"; PROC.mkdir(parents=True, exist_ok=True)
SEED = 42
cfg = {}

# ---------------- FD001 ----------------
fd = add_rul_columns(load_fd001(ROOT / "data/raw/train_FD001.txt"))
const = [c for c in fd.columns[2:26] if fd[c].nunique() == 1]
sensors_all = [c for c in fd.columns if c.startswith("sensor_")]
# sensor_6 : 2 valeurs distinctes au total, constant dans certains moteurs -> exclu (aucune tendance exploitable)
FD_SENSORS = [s for s in sensors_all if s not in const and s != "sensor_6"]
splits = split_groups(fd.engine_id.unique(), 0.15, 0.15, SEED)
save_splits(splits, PROC / "fd001_splits.json")

fd = add_rolling_features(fd, FD_SENSORS, window=10)         # features causales (non scalées)
roll = rolling_feature_names(FD_SENSORS, 10)
tr = fd[fd.engine_id.isin(splits["train"])]
scaler = fit_scaler(tr, FD_SENSORS + roll)                   # <- train uniquement
fd_scaled = apply_scaler(fd, scaler, FD_SENSORS + roll)
fd_scaled.to_parquet(PROC / "fd001_processed.parquet") if False else fd_scaled.to_csv(PROC / "fd001_processed.csv", index=False)
joblib.dump(scaler, PROC / "fd001_scaler.joblib")
cfg["fd001"] = {"sensors": FD_SENSORS, "rolling_features": roll, "dropped_constant": const + ["sensor_6"],
                "splits_sizes": {k: len(v) for k, v in splits.items()},
                "rows": {k: int(fd.engine_id.isin(v).sum()) for k, v in splits.items()},
                "seed": SEED, "rolling_window": 10}

# ---------------- Induction ----------------
ind = load_induction(ROOT / "data/raw/induction_OTG_motor.csv")
# Power = Output_Voltage x Output_Current exactement -> exclue du modèle ; High_Resolution_Output_Current conservée (r=0.97 avec Output_Current, signal distinct)
IND_FEATS = ["DC_Bus_Voltage", "Frequency", "High_Resolution_Output_Current", "Output_Current",
             "Output_Voltage", "Speed", "Temperature", "Load_Index", "Thermal_Load"]
isplits = split_groups(ind.trajectory_id.unique(), 0.15, 0.15, SEED)
save_splits(isplits, PROC / "induction_splits.json")
itr = ind[ind.trajectory_id.isin(isplits["train"])]
iscaler = fit_scaler(itr, IND_FEATS)
ind_scaled = apply_scaler(ind, iscaler, IND_FEATS)
ind_scaled.to_csv(PROC / "induction_processed.csv", index=False)
joblib.dump(iscaler, PROC / "induction_scaler.joblib")
cfg["induction"] = {"features": IND_FEATS, "excluded": ["Power (= V x I)", INDUCTION_TARGET + " (cible)"],
                    "splits_sizes": {k: len(v) for k, v in isplits.items()},
                    "rows": {k: int(ind.trajectory_id.isin(v).sum()) for k, v in isplits.items()},
                    "trajectory_ids_are_inferred": True, "seed": SEED}
(PROC / "preprocessing_config.json").write_text(json.dumps(cfg, indent=2))
print(json.dumps(cfg, indent=2))
# vérifs anti-fuite
for name, s in (("fd001", splits), ("induction", isplits)):
    a, b, c = map(set, (s["train"], s["val"], s["test"]))
    assert not (a & b or a & c or b & c), f"fuite de groupes {name}"
tr_scaled = fd_scaled[fd_scaled.engine_id.isin(splits["train"])][FD_SENSORS]
print("train scaled min/max:", tr_scaled.min().min(), tr_scaled.max().max(), "| (val/test peuvent sortir de [0,1] : normal)")
te_scaled = fd_scaled[fd_scaled.engine_id.isin(splits["test"])][FD_SENSORS]
print("test scaled min/max :", round(te_scaled.min().min(), 3), round(te_scaled.max().max(), 3))
print("ANTI-FUITE OK")
