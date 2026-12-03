"""Contrôle EXPLORATOIRE post hoc : le RF s'améliore-t-il avec un contexte temporel plus long
(fenêtres glissantes 30 et 50 cycles), à hyperparamètres identiques ? N'altère pas le RF « officiel »."""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestRegressor
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.data.loaders import load_fd001
from src.data.preprocessing import load_splits
from src.features.rul import add_rul_columns, RUL_CAP_DEFAULT as CAP
from src.models.random_forest import build_features
from src.evaluation.metrics import evaluate
rf = json.loads((ROOT / "reports/generated/rf_results.json").read_text()); P = rf["best_params"]
S = json.loads((ROOT / "data/processed/preprocessing_config.json").read_text())["fd001"]["sensors"]
fd = add_rul_columns(load_fd001(ROOT / "data/raw/train_FD001.txt")); sp = load_splits(ROOT / "data/processed/fd001_splits.json")
out = {}
for w in (10, 30, 50):
    d, feats = build_features(fd, S, w, True); s = lambda k: d[d.engine_id.isin(sp[k])].sort_values(["engine_id", "cycle"])
    tr, va, te = s("train"), s("val"), s("test")
    m = RandomForestRegressor(**P, random_state=42, n_jobs=1).fit(tr[feats], tr.RUL_capped)
    out[f"rolling{w}"] = {"val": evaluate(va.RUL_capped, np.clip(m.predict(va[feats]), 0, CAP)), "test": evaluate(te.RUL_capped, np.clip(m.predict(te[feats]), 0, CAP))}
    print(f"rolling {w:2d}: val RMSE={out[f'rolling{w}']['val']['RMSE']:.2f} MAE={out[f'rolling{w}']['val']['MAE']:.2f} | test RMSE={out[f'rolling{w}']['test']['RMSE']:.2f} MAE={out[f'rolling{w}']['test']['MAE']:.2f}", flush=True)
(ROOT / "reports/generated/rf_context_control.json").write_text(json.dumps(out, indent=2))
