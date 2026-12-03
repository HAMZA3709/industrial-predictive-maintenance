"""PHASE 7 : comparaison Random Forest vs LSTM sur les MÊMES lignes de test."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.evaluation.metrics import evaluate
from src.features.rul import RUL_CAP_DEFAULT as CAP
GEN, FIG = ROOT / "reports/generated", ROOT / "reports/figures"
sns.set_theme(style="darkgrid")
rf = json.loads((GEN / "rf_results.json").read_text()); ls = json.loads((GEN / "lstm_results.json").read_text())
p_rf = pd.read_csv(ROOT / "data/processed/rf_test_predictions.csv"); p_ls = pd.read_csv(ROOT / "data/processed/lstm_test_predictions.csv")
assert (p_rf.engine_id == p_ls.engine_id).all() and (p_rf.cycle == p_ls.cycle).all(), "lignes non alignées"
d = p_rf.merge(p_ls[["engine_id", "cycle", "pred_lstm"]], on=["engine_id", "cycle"])
d["rf_c"], d["ls_c"] = d.pred_rf.clip(0, CAP), d.pred_lstm.clip(0, CAP)

rows = []
for name, col, cc, fit, tune in [("Random Forest", "pred_rf", "rf_c", rf["final_fit_time_s"], rf["tuning_time_s"]),
                                  ("LSTM", "pred_lstm", "ls_c", ls["config"]["train_time_s"], None)]:
    mc, mu = evaluate(d.RUL_capped, d[cc]), evaluate(d.RUL, d[col])
    rows.append({"Modèle": name, "MAE (vs plafonnée)": mc["MAE"], "RMSE (vs plafonnée)": mc["RMSE"], "R² (vs plafonnée)": mc["R2"],
                 "MAE (vs réelle)": mu["MAE"], "RMSE (vs réelle)": mu["RMSE"], "R² (vs réelle)": mu["R2"],
                 "Fit final (s)": fit, "Prédiction (ms/ligne)": rf["predict_ms_per_row"] if name == "Random Forest" else ls["predict_ms_per_row"]})
tab = pd.DataFrame(rows).set_index("Modèle"); tab.round(3).to_csv(GEN / "model_comparison.csv")
print(tab.round(3).T.to_string())

# --- incertitude : bootstrap PAR MOTEUR (15 moteurs) + Wilcoxon apparié sur MAE par moteur ---
eng = sorted(d.engine_id.unique()); rng = np.random.default_rng(42)
def rmse(g, c): return float(np.sqrt(np.mean((g[c] - g.RUL_capped) ** 2)))
per = {e: d[d.engine_id == e] for e in eng}
boot = []
for _ in range(2000):
    s = rng.choice(eng, len(eng), replace=True); g = pd.concat([per[e] for e in s])
    boot.append((rmse(g, "rf_c"), rmse(g, "ls_c")))
boot = np.array(boot); diff = boot[:, 0] - boot[:, 1]
mae_e = pd.DataFrame({e: {"rf": (per[e].rf_c - per[e].RUL_capped).abs().mean(), "lstm": (per[e].ls_c - per[e].RUL_capped).abs().mean()} for e in eng}).T
w = wilcoxon(mae_e.rf, mae_e.lstm)
stat = {"RMSE_RF_minus_LSTM_mean": float(diff.mean()), "CI95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
        "ci_excludes_zero": bool(np.percentile(diff, 2.5) > 0 or np.percentile(diff, 97.5) < 0),
        "engines_where_lstm_better_MAE": int((mae_e.lstm < mae_e.rf).sum()), "n_engines": len(eng), "wilcoxon_p": float(w.pvalue)}
print(json.dumps(stat, indent=2))
# biais de signe (surestimation = prédiction tardive = risque)
bias = {"RF_mean_error": float((d.rf_c - d.RUL_capped).mean()), "LSTM_mean_error": float((d.ls_c - d.RUL_capped).mean()),
        "RF_share_overestimate>20": float(((d.rf_c - d.RUL_capped) > 20).mean()), "LSTM_share_overestimate>20": float(((d.ls_c - d.RUL_capped) > 20).mean())}
print(bias)
bins = pd.cut(d.RUL_capped, [-1, 25, 50, 75, 100, 125]); by = pd.DataFrame({"RF": (d.rf_c - d.RUL_capped).abs().groupby(bins, observed=True).mean(), "LSTM": (d.ls_c - d.RUL_capped).abs().groupby(bins, observed=True).mean()})
print(by.round(2))
(GEN / "comparison_stats.json").write_text(json.dumps({"bootstrap_wilcoxon": stat, "bias": bias, "mae_by_rul_bin": {str(k): v for k, v in by.round(3).to_dict("index").items()},
                                                      "protocol_caveat": "RF: random search 10 iter x 4 plis ; LSTM: 5 configurations. Budgets de réglage non égaux. 15 moteurs de test."}, indent=2))

# --- figures ---
fig, ax = plt.subplots(2, 2, figsize=(13, 10))
for a, c, t, col in [(ax[0, 0], "rf_c", "Random Forest", "#22d3ee"), (ax[0, 1], "ls_c", "LSTM", "#a78bfa")]:
    a.scatter(d.RUL_capped, d[c], s=5, alpha=.3, color=col); a.plot([0, CAP], [0, CAP], "r--", lw=1); a.set(title=f"{t} : réelle plafonnée vs prédite", xlabel="réelle", ylabel="prédite")
for c, t, col in [("rf_c", "Random Forest", "#22d3ee"), ("ls_c", "LSTM", "#a78bfa")]:
    sns.kdeplot(d[c] - d.RUL_capped, ax=ax[1, 0], label=t, color=col, fill=True, alpha=.25)
ax[1, 0].axvline(0, color="r", lw=1); ax[1, 0].set(title="Distribution des erreurs (préd. − réel) ; >0 = prédiction tardive", xlabel="erreur (cycles)"); ax[1, 0].legend()
by.plot.bar(ax=ax[1, 1], color=["#22d3ee", "#a78bfa"]); ax[1, 1].set(title="MAE par tranche de RUL réelle plafonnée", ylabel="MAE")
fig.tight_layout(); fig.savefig(FIG / "model_comparison.png"); plt.close(fig)
fig, ax = plt.subplots(figsize=(8, 4.5)); mae_e.plot.bar(ax=ax, color=["#22d3ee", "#a78bfa"]); ax.set(title="MAE par moteur de test (vs RUL plafonnée)", xlabel="engine_id"); fig.savefig(FIG / "model_comparison_per_engine.png"); plt.close(fig)
