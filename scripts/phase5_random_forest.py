"""PHASE 5 : Random Forest.
Protocole (fixé AVANT l'exécution) :
 1. Ablation (cible plafonnée ou non, features brutes vs +rolling) -> mesurée sur VALIDATION uniquement.
 2. Règle de décision : plus faible RMSE de validation contre la RUL PLAFONNÉE à 125
    (prédictions écrêtées à 125 pour toutes les configs, afin de comparer sur la même cible).
 3. Recherche d'hyperparamètres : RandomizedSearchCV + GroupKFold (par moteur) sur le TRAIN seul.
 4. Évaluation finale sur le TEST (moteurs jamais vus), une seule fois.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.data.loaders import load_fd001
from src.data.preprocessing import load_splits
from src.features.rul import add_rul_columns, RUL_CAP_DEFAULT as CAP
from src.evaluation.metrics import evaluate, last_cycle_mask
from src.models.random_forest import build_features, tune, save_bundle, PARAM_DIST

SEED = 42; WINDOW = 10
cfgp = json.loads((ROOT / "data/processed/preprocessing_config.json").read_text())["fd001"]
SENSORS = cfgp["sensors"]
fd = add_rul_columns(load_fd001(ROOT / "data/raw/train_FD001.txt"))
sp = load_splits(ROOT / "data/processed/fd001_splits.json")
FIG = ROOT / "reports/figures"; GEN = ROOT / "reports/generated"
sns.set_theme(style="darkgrid")

def subset(df, key): return df[df.engine_id.isin(sp[key])].sort_values(["engine_id", "cycle"])

def score_pair(model, d, feats):
    """Retourne (métriques vs RUL réelle [préd. brutes], métriques vs RUL plafonnée [préd. écrêtées])."""
    p = model.predict(d[feats])
    return evaluate(d.RUL, p), evaluate(d.RUL_capped, np.clip(p, 0, CAP)), p

# ---------------- 1. Ablation sur validation ----------------
base = dict(n_estimators=100, max_features=0.5, min_samples_leaf=5, random_state=SEED, n_jobs=1)
configs = {
    "A_uncapped_raw":        dict(target="RUL",        rolling=False),
    "B_capped125_raw":       dict(target="RUL_capped", rolling=False),
    "C_capped125_rolling10": dict(target="RUL_capped", rolling=True),
}
abl = {}
for name, c in configs.items():
    d, feats = build_features(fd, SENSORS, WINDOW, c["rolling"])
    tr, va = subset(d, "train"), subset(d, "val")
    t0 = time.perf_counter(); m = RandomForestRegressor(**base).fit(tr[feats], tr[c["target"]]); tt = time.perf_counter() - t0
    mu, mc, _ = score_pair(m, va, feats)
    abl[name] = {"val_vs_true_RUL": mu, "val_vs_capped_RUL(clip)": mc, "n_features": len(feats), "fit_s": round(tt, 2)}
    print(f"{name:24s} feats={len(feats):3d} | val RMSE vs RUL réelle={mu['RMSE']:.2f} | vs RUL plafonnée={mc['RMSE']:.2f} (MAE {mc['MAE']:.2f}) | fit {tt:.1f}s", flush=True)

best_name = min(abl, key=lambda k: abl[k]["val_vs_capped_RUL(clip)"]["RMSE"])
bc = configs[best_name]; print("-> config retenue (règle de décision, validation):", best_name, flush=True)

# ---------------- 3. Tuning (GroupKFold, train seul) ----------------
d, feats = build_features(fd, SENSORS, WINDOW, bc["rolling"])
tr, va, te = subset(d, "train"), subset(d, "val"), subset(d, "test")
search, t_tune = tune(tr[feats], tr[bc["target"]], tr.engine_id, n_iter=10, n_splits=4, seed=SEED, n_jobs=1)
print("tuning terminé en %.0fs | meilleurs params: %s | CV RMSE=%.2f" % (t_tune, search.best_params_, -search.best_score_), flush=True)
cvres = pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]].sort_values("rank_test_score")
cvres["cv_RMSE"] = -cvres.mean_test_score
cvres.drop(columns="mean_test_score").to_csv(GEN / "rf_tuning_cv_results.csv", index=False)

# modèle final : refit sur le train avec les meilleurs paramètres (mesure du temps propre)
params = dict(search.best_params_)
t0 = time.perf_counter(); final = RandomForestRegressor(**params, random_state=SEED, n_jobs=1).fit(tr[feats], tr[bc["target"]]); t_fit = time.perf_counter() - t0
t0 = time.perf_counter(); p_te = final.predict(te[feats]); t_pred = time.perf_counter() - t0

# ---------------- 4. Test final ----------------
mu, mc, _ = score_pair(final, te, feats)
mask = last_cycle_mask(te.engine_id, te.cycle)
mu_last = evaluate(te.RUL[mask], p_te[mask]); mc_last = evaluate(te.RUL_capped[mask], np.clip(p_te[mask], 0, CAP))
mu_val, mc_val, _ = score_pair(final, va, feats)

# référence (sans tuning) : config A (cible non plafonnée) évaluée sur test, pour la comparaison des deux approches de RUL
dA, fA = build_features(fd, SENSORS, WINDOW, False); trA, teA = subset(dA, "train"), subset(dA, "test")
mA = RandomForestRegressor(**base).fit(trA[fA], trA["RUL"]); refA_u, refA_c, _ = score_pair(mA, teA, fA)

res = {"selected_config": best_name, "selection_rule": "min val RMSE vs capped RUL (predictions clipped at 125)",
       "ablation_validation": abl, "best_params": params, "cv_rmse_train_groupkfold": float(-search.best_score_),
       "tuning_time_s": round(t_tune, 1), "final_fit_time_s": round(t_fit, 2), "predict_time_s_test": round(t_pred, 4),
       "predict_ms_per_row": round(1000 * t_pred / len(te), 4),
       "test_all_cycles": {"vs_true_RUL": mu, "vs_capped_RUL_clipped": mc},
       "test_last_cycle_per_engine": {"vs_true_RUL": mu_last, "vs_capped_RUL_clipped": mc_last},
       "validation_final_model": {"vs_true_RUL": mu_val, "vs_capped_RUL_clipped": mc_val},
       "reference_untuned_uncapped_test": {"vs_true_RUL": refA_u, "vs_capped_RUL_clipped": refA_c},
       "n_test_engines": int(te.engine_id.nunique()), "n_test_rows": int(len(te))}
(GEN / "rf_results.json").write_text(json.dumps(res, indent=2))

# sauvegarde modèle + prédictions test
meta = {"sensors": SENSORS, "rolling_window": WINDOW, "use_rolling": bc["rolling"], "target": bc["target"],
        "cap": CAP if bc["target"] == "RUL_capped" else None, "features": feats, "params": params, "seed": SEED}
save_bundle(final, meta, ROOT / "models/random_forest_best.joblib")
out = te[["engine_id", "cycle", "RUL", "RUL_capped"]].copy(); out["pred_rf"] = p_te
out.to_csv(ROOT / "data/processed/rf_test_predictions.csv", index=False)

# ---------------- figures ----------------
imp = pd.Series(final.feature_importances_, index=feats).sort_values(ascending=False)
imp.to_csv(GEN / "rf_feature_importance.csv", header=["importance"])
fig, ax = plt.subplots(figsize=(8, 7)); imp.head(20)[::-1].plot.barh(ax=ax, color="#22d3ee")
ax.set(title="Random Forest : importance des variables (impureté, top 20)", xlabel="importance"); fig.savefig(FIG / "rf_feature_importance.png", bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
ref = out.RUL_capped if bc["target"] == "RUL_capped" else out.RUL
ax[0].scatter(ref, p_te, s=5, alpha=.35, color="#38bdf8"); lim = [0, max(ref.max(), p_te.max())]; ax[0].plot(lim, lim, "r--", lw=1)
ax[0].set(title="Test : RUL réelle (cible d'entraînement) vs prédite", xlabel="réelle", ylabel="prédite")
for eid in out.engine_id.unique()[:3]:
    g = out[out.engine_id == eid]; ax[1].plot(g.cycle, g.RUL_capped, "--", lw=1); ax[1].plot(g.cycle, g.pred_rf, lw=1.2, label=f"moteur {eid}")
ax[1].set(title="Trajectoire de RUL : réelle plafonnée (tirets) vs prédite", xlabel="cycle"); ax[1].legend(fontsize=7)
fig.savefig(FIG / "rf_actual_vs_predicted.png", bbox_inches="tight"); plt.close(fig)

res_ = (p_te - ref.to_numpy())
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
sns.histplot(res_, bins=40, kde=True, ax=ax[0], color="#f97316"); ax[0].set(title="Distribution des erreurs (préd. − réel)")
ax[1].scatter(ref, res_, s=4, alpha=.3); ax[1].axhline(0, color="r", lw=1); ax[1].set(title="Résidus vs RUL réelle", xlabel="RUL réelle", ylabel="résidu")
bins = pd.cut(ref, [-1, 25, 50, 75, 100, 125, 400]); eb = pd.Series(np.abs(res_)).groupby(bins.to_numpy()).mean()
eb.plot.bar(ax=ax[2], color="#22d3ee"); ax[2].set(title="MAE par tranche de RUL", ylabel="MAE")
fig.tight_layout(); fig.savefig(FIG / "rf_error_analysis.png"); plt.close(fig)
res["error_by_rul_bin_MAE"] = {str(k): round(float(v), 2) for k, v in eb.items()}
(GEN / "rf_results.json").write_text(json.dumps(res, indent=2))
print(json.dumps({k: res[k] for k in ["selected_config", "best_params", "cv_rmse_train_groupkfold", "final_fit_time_s", "predict_ms_per_row", "test_all_cycles", "test_last_cycle_per_engine", "reference_untuned_uncapped_test", "error_by_rul_bin_MAE"]}, indent=2))
print("TOP10 features:", imp.head(10).round(3).to_dict())
