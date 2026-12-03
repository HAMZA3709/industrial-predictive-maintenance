"""Sauvegarde le RF induction (utilisé par l'application). Mêmes paramètres que la phase 7b."""
import json, sys
from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestRegressor
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.data.loaders import load_induction, INDUCTION_TARGET as T
from src.data.preprocessing import load_splits
ind = load_induction(ROOT / "data/raw/induction_OTG_motor.csv"); sp = load_splits(ROOT / "data/processed/induction_splits.json")
F = json.loads((ROOT / "data/processed/preprocessing_config.json").read_text())["induction"]["features"]
tr = ind[ind.trajectory_id.isin(sp["train"])]
m = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, max_features=0.5, random_state=42, n_jobs=1).fit(tr[F], tr[T])
joblib.dump({"model": m, "meta": {"features": F, "target": T, "note": "étude complémentaire ; trajectoires inférées"}}, ROOT / "models/induction_rf.joblib")
print("induction_rf.joblib sauvegardé")
