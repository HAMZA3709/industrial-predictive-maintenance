"""PHASE 7b : (1) étude complémentaire sur induction_OTG_motor (RF sur RUL_hours, avec lignes de base)
(2) Isolation Forest sur les deux datasets. Tout est évalué sur des groupes (moteurs/trajectoires) de TEST."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.data.loaders import load_fd001, load_induction, INDUCTION_TARGET as T
from src.data.preprocessing import load_splits
from src.features.rul import add_rul_columns
from src.evaluation.metrics import evaluate
from src.models import anomaly_detection as AD
GEN, FIG, PROC = ROOT / "reports/generated", ROOT / "reports/figures", ROOT / "data/processed"
sns.set_theme(style="darkgrid"); R = {}

# ===== (1) Induction : RF sur RUL_hours =====
ind = load_induction(ROOT / "data/raw/induction_OTG_motor.csv"); sp = load_splits(PROC / "induction_splits.json")
F = json.loads((PROC / "preprocessing_config.json").read_text())["induction"]["features"]
tr, va, te = (ind[ind.trajectory_id.isin(sp[k])] for k in ("train", "val", "test"))
rf_kw = dict(n_estimators=200, min_samples_leaf=5, max_features=0.5, random_state=42, n_jobs=1)
models = {"RF (capteurs)": (RandomForestRegressor(**rf_kw), F),
          "RF (step seul = position temporelle inférée)": (RandomForestRegressor(**rf_kw), ["step"]),
          "Baseline moyenne": (DummyRegressor(strategy="mean"), F)}
ires = {}
for name, (m, feats) in models.items():
    m.fit(tr[feats], tr[T]); ires[name] = {"val": evaluate(va[T], m.predict(va[feats])), "test": evaluate(te[T], m.predict(te[feats]))}
    print(f"{name:48s} test MAE={ires[name]['test']['MAE']:.0f} RMSE={ires[name]['test']['RMSE']:.0f} R2={ires[name]['test']['R2']:.3f}")
m_sens = models["RF (capteurs)"][0]; p = m_sens.predict(te[F])
# bruit de l'étiquette : écart de la RUL à sa tendance lissée intra-trajectoire (borne indicative de l'erreur irréductible)
sm = te.groupby("trajectory_id")[T].transform(lambda s: s.rolling(15, center=True, min_periods=1).mean())
ires["label_noise_rmse_vs_rolling15"] = float(np.sqrt(np.mean((te[T] - sm) ** 2)))
ires["feature_importance"] = dict(sorted(zip(F, m_sens.feature_importances_.round(3).tolist()), key=lambda x: -x[1]))
R["induction_rul"] = ires
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].scatter(te[T], p, s=4, alpha=.3, color="#22d3ee"); ax[0].plot([0, te[T].max()], [0, te[T].max()], "r--"); ax[0].set(title="Induction (test) : RUL_hours réelle vs prédite (RF)", xlabel="réelle", ylabel="prédite")
for k in te.trajectory_id.unique()[:3]:
    g = te[te.trajectory_id == k]; ax[1].plot(g.step, g[T], "--", lw=1); ax[1].plot(g.step, m_sens.predict(g[F]), lw=1.2, label=f"traj {k}")
ax[1].set(title="Trajectoires de test (tirets = étiquette)", xlabel="step inféré"); ax[1].legend(fontsize=7)
fig.savefig(FIG / "induction_rf_results.png"); plt.close(fig)

# ===== (2) Isolation Forest =====
def anomaly_study(df, group, time, rul, feats, ref_mask, splits, name):
    ref = df[df[group].isin(splits["train"]) & ref_mask(df)]
    det = AD.fit_detector(ref, feats, 0.01)
    t = df[df[group].isin(splits["test"])].copy(); t = t.join(AD.score(det, t))
    rho = spearmanr(t.anomaly_score, t[rul]).statistic
    t["bin"] = pd.cut(t[rul], [-1, 25, 50, 100, 150, 1e9] if name == "fd001" else [-1, 500, 2000, 6000, 12000, 1e9])
    share = t.groupby("bin", observed=True).is_anomaly.mean().round(3)
    # délai d'alerte : 1re alerte soutenue (3 pas consécutifs) avant la fin de vie
    lead = []
    for g, d in t.sort_values([group, time]).groupby(group):
        a = d.is_anomaly.rolling(3).sum().eq(3).to_numpy(); idx = np.where(a)[0]
        lead.append(int(len(d) - 1 - idx[0]) if len(idx) else None)
    detected = [x for x in lead if x is not None]
    out = {"n_reference_rows": int(len(ref)), "threshold": det["threshold"], "spearman_score_vs_RUL": float(rho),
           "anomaly_rate_test_overall": float(t.is_anomaly.mean()), "anomaly_share_by_RUL_bin": {str(k): float(v) for k, v in share.items()},
           "groups_with_sustained_alert": f"{len(detected)}/{len(lead)}", "lead_steps_before_end_median": float(np.median(detected)) if detected else None,
           "lead_steps_all": lead}
    AD.save(det, ROOT / f"models/isolation_forest_{name}.joblib")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for g in t[group].unique()[:4]:
        d = t[t[group] == g]; ax[0].plot(d[time], d.anomaly_score, lw=1, label=f"{g}")
    ax[0].axhline(det["threshold"], color="r", ls="--", lw=1); ax[0].set(title=f"{name} : score d'anomalie (test) ; sous la ligne rouge = alerte", xlabel=time); ax[0].legend(fontsize=7)
    share.plot.bar(ax=ax[1], color="#f97316"); ax[1].set(title="Part d'observations en alerte par tranche de RUL", ylabel="part")
    fig.tight_layout(); fig.savefig(FIG / f"anomaly_{name}.png"); plt.close(fig)
    return out

fd = add_rul_columns(load_fd001(ROOT / "data/raw/train_FD001.txt")); fsp = load_splits(PROC / "fd001_splits.json")
FS = json.loads((PROC / "preprocessing_config.json").read_text())["fd001"]["sensors"]
R["anomaly_fd001"] = anomaly_study(fd, "engine_id", "cycle", "RUL", FS, lambda d: d.RUL > 125, fsp, "fd001")
R["anomaly_induction"] = anomaly_study(ind, "trajectory_id", "step", T, F, lambda d: d.step < 90, sp, "induction")
R["assumptions"] = {"fd001_reference": "cycles avec RUL > 125 des moteurs d'entraînement (phase supposée saine)",
                    "induction_reference": "90 premiers pas (~40 %) des trajectoires d'entraînement (phase supposée saine)",
                    "no_ground_truth_anomaly_labels": True}
(GEN / "induction_anomaly_results.json").write_text(json.dumps(R, indent=2, default=float))
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "lead_steps_all"} for k, v in R.items() if k.startswith("anomaly")}, indent=2))
