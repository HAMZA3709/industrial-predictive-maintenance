"""PHASES 2-4 : EDA, outliers, tendance des capteurs, distribution de la RUL.
Sorties : reports/figures/*.png, reports/generated/eda_summary.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.data.loaders import load_fd001, load_induction, INDUCTION_TARGET
from src.features.rul import add_rul_columns

FIG = ROOT / "reports/figures"; FIG.mkdir(parents=True, exist_ok=True)
GEN = ROOT / "reports/generated"
sns.set_theme(style="darkgrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight"})

def iqr_outliers(s):
    q1, q3 = s.quantile([.25, .75]); i = q3 - q1
    return int(((s < q1 - 1.5 * i) | (s > q3 + 1.5 * i)).sum())

fd = add_rul_columns(load_fd001(ROOT / "data/raw/train_FD001.txt"))
sensors = [c for c in fd.columns if c.startswith("sensor_")]
const = [c for c in ["op_setting_1","op_setting_2","op_setting_3"] + sensors if fd[c].nunique() == 1]
inform = [s for s in sensors if s not in const]
S = {}

# ---------- FD001 : tendance de chaque capteur (Spearman intra-moteur vs cycle) ----------
trend = {s: float(np.mean([g[s].corr(g["cycle"], method="spearman") for _, g in fd.groupby("engine_id")]))
         for s in inform}
trend = pd.Series(trend).sort_values(key=abs, ascending=False)
sp_rul = fd[inform + ["RUL"]].corr(method="spearman")["RUL"].drop("RUL")
S["fd001_sensor_trend_spearman_vs_cycle"] = trend.round(3).to_dict()
S["fd001_sensor_spearman_vs_RUL"] = sp_rul.round(3).to_dict()
S["fd001_outliers_iqr"] = {s: iqr_outliers(fd[s]) for s in inform}
weak = [s for s in inform if abs(trend[s]) < 0.3]
S["fd001_weak_trend_sensors(|rho|<0.3)"] = weak
top = list(trend.index[:6])
S["fd001_top6_trend_sensors"] = top

# Fig 1 : durée de vie
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
life = fd.groupby("engine_id").cycle.max()
sns.histplot(life, bins=20, ax=ax[0], color="#22d3ee"); ax[0].set(title="FD001 : durée de vie par moteur", xlabel="cycles")
ax[1].boxplot(life, orientation="horizontal"); ax[1].set(title="Boîte à moustaches", xlabel="cycles")
fig.savefig(FIG / "fd001_life_distribution.png"); plt.close(fig)

# Fig 2 : tendance des capteurs vs RUL (5 moteurs)
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, s in zip(axes.ravel(), top):
    for eid in [1, 20, 40, 60, 80]:
        g = fd[fd.engine_id == eid]; ax.plot(g.RUL, g[s], lw=1, label=f"moteur {eid}")
    ax.invert_xaxis(); ax.set(title=f"{s} (ρ cycle = {trend[s]:+.2f})", xlabel="RUL (cycles)")
axes[0, 0].legend(fontsize=7)
fig.suptitle("FD001 : capteurs à plus forte tendance (5 moteurs, axe RUL inversé)"); fig.tight_layout()
fig.savefig(FIG / "fd001_sensor_trends.png"); plt.close(fig)

# Fig 3 : corrélation capteurs informatifs
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(fd[inform + ["RUL"]].corr(), cmap="vlag", center=0, ax=ax, annot=False, square=True)
ax.set_title("FD001 : corrélation (Pearson) capteurs informatifs et RUL")
fig.savefig(FIG / "fd001_correlation.png"); plt.close(fig)

# Fig 4 : distributions des capteurs informatifs
fig, axes = plt.subplots(3, 5, figsize=(16, 8))
for ax, s in zip(axes.ravel(), inform):
    sns.histplot(fd[s], bins=30, ax=ax, color="#38bdf8"); ax.set_title(s, fontsize=9); ax.set_xlabel("")
fig.suptitle("FD001 : distribution des capteurs informatifs"); fig.tight_layout()
fig.savefig(FIG / "fd001_sensor_distributions.png"); plt.close(fig)

# ---------- Phase 4 : RUL sans plafond vs plafond 125 ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
sns.histplot(fd.RUL, bins=40, ax=ax[0], color="#22d3ee"); ax[0].set(title="RUL sans plafond")
sns.histplot(fd.RUL_capped, bins=40, ax=ax[1], color="#f97316"); ax[1].set(title="RUL plafonnée à 125")
for eid in [1, 20, 40]:
    g = fd[fd.engine_id == eid]; ax[2].plot(g.cycle, g.RUL, "--", lw=1, alpha=.6); ax[2].plot(g.cycle, g.RUL_capped, lw=1.5, label=f"moteur {eid}")
ax[2].set(title="RUL réelle (pointillés) et plafonnée (trait)", xlabel="cycle"); ax[2].legend(fontsize=7)
fig.savefig(FIG / "fd001_rul_distribution.png"); plt.close(fig)
S["fd001_rul"] = {"mean_uncapped": round(float(fd.RUL.mean()), 2), "mean_capped": round(float(fd.RUL_capped.mean()), 2),
                  "share_rows_at_cap_125": round(float((fd.RUL >= 125).mean()), 3),
                  "max_uncapped": float(fd.RUL.max())}

# ---------- Induction ----------
ind = load_induction(ROOT / "data/raw/induction_OTG_motor.csv")
feats = [c for c in ind.columns if c not in (INDUCTION_TARGET, "trajectory_id", "step")]
S["induction_outliers_iqr"] = {c: iqr_outliers(ind[c]) for c in feats + [INDUCTION_TARGET]}
S["induction_rul"] = {"share_zero": round(float((ind[INDUCTION_TARGET] == 0).mean()), 3),
                      "share_monotone_steps": round(float((ind.groupby("trajectory_id")[INDUCTION_TARGET].diff().dropna() <= 0).mean()), 3)}
S["induction_corr_intra_traj_with_RUL"] = {f: round(float(np.mean([g[f].corr(g[INDUCTION_TARGET]) for _, g in ind.groupby("trajectory_id")])), 3) for f in feats}

fig, axes = plt.subplots(2, 3, figsize=(15, 7))
for ax, f in zip(axes.ravel(), [INDUCTION_TARGET, "Temperature", "Speed", "Frequency", "Output_Current", "Output_Voltage"]):
    for k in range(5):
        g = ind[ind.trajectory_id == k]; ax.plot(g.step, g[f], lw=.9)
    ax.set_title(f); ax.set_xlabel("pas (inféré)")
fig.suptitle("Induction : 5 trajectoires (identifiants INFÉRÉS)"); fig.tight_layout()
fig.savefig(FIG / "induction_trajectories.png"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(15, 6))
sns.heatmap(ind[feats + [INDUCTION_TARGET]].corr(), cmap="vlag", center=0, annot=True, fmt=".2f", annot_kws={"size": 6}, ax=ax[0], cbar=False)
ax[0].set_title("Corrélation globale (inclut l'effet inter-trajectoires)")
sns.histplot(ind[INDUCTION_TARGET], bins=50, ax=ax[1], color="#f97316"); ax[1].set(title="Distribution de RUL_hours (pic à 0 = troncature)")
fig.savefig(FIG / "induction_correlation_rul.png"); plt.close(fig)

(GEN / "eda_summary.json").write_text(json.dumps(S, indent=2))
print(json.dumps({k: S[k] for k in ["fd001_top6_trend_sensors", "fd001_weak_trend_sensors(|rho|<0.3)", "fd001_rul", "induction_rul"]}, indent=2))
print("trend:", trend.round(2).to_dict())
print("outliers FD001:", S["fd001_outliers_iqr"])
print("induction intra-traj corr:", S["induction_corr_intra_traj_with_RUL"])
