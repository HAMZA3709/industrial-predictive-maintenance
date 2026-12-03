"""PHASE 12 : calcule (une fois) les attributions globales : SHAP du RF et importance par permutation du LSTM, sur les moteurs de TEST."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.services import inference as I
from src.models import random_forest as RF, lstm as L
from src.explainability import shap_analysis as X
from src.data.preprocessing import apply_scaler, make_sequences
(ROOT / "data/processed/xai").mkdir(exist_ok=True, parents=True)
ref = I.load_fd001_ref(); te = ref[ref.split == "test"].sort_values(["engine_id", "cycle"])
b = RF.load_bundle(I.MODELS / "random_forest_best.joblib")
d, feats = RF.build_features(te, b["meta"]["sensors"], b["meta"]["rolling_window"], b["meta"]["use_rolling"])
ex, sv, Xs = X.rf_shap(b, d, max_rows=600)
np.savez_compressed(ROOT / "data/processed/xai/rf_shap.npz", shap=sv, base=np.ravel(ex.expected_value)[0])
Xs.to_csv(ROOT / "data/processed/xai/rf_shap_X.csv")
# vérif additivité : base + somme(SHAP) = prédiction RF
pred = b["model"].predict(Xs[feats]); add_err = np.abs(np.ravel(ex.expected_value)[0] + sv.sum(1) - pred).max()
print("SHAP additivité : erreur max =", float(add_err))
lb = L.load_bundle(I.MODELS / "lstm_best.keras"); m = lb["meta"]
dd = apply_scaler(te.assign(_y=te.RUL_capped), lb["scaler"], m["features"])
Xw, y, _ = make_sequences(dd, m["features"], "RUL_capped", m["window"], pad=True)
imp = X.lstm_permutation_importance(lb["model"], Xw, y, m["features"], m["target_scale"], n_repeats=3)
imp.to_csv(ROOT / "reports/generated/lstm_permutation_importance.csv", index=False)
print("LSTM baseline RMSE (vs plafonnée):", round(imp.attrs["baseline_rmse"], 2)); print(imp.round(2).head(8).to_string())
print("RF mean|SHAP| top:", pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False).head(6).round(2).to_dict())
