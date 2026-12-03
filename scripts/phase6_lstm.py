"""PHASE 6 : LSTM. Même protocole que le Random Forest :
 - sélection sur VALIDATION (RMSE vs RUL plafonnée à 125, préd. écrêtées à 125) ;
 - test (moteurs jamais vus) évalué UNE fois, sur les mêmes lignes que le Random Forest.
Expériences : fenêtres 30/40/50 (architecture de référence), puis variantes au meilleur window :
 architecture plus large (128,64) et cible non plafonnée.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.data.loaders import load_fd001
from src.data.preprocessing import load_splits, fit_scaler, apply_scaler, make_sequences
from src.features.rul import add_rul_columns, RUL_CAP_DEFAULT as CAP
from src.evaluation.metrics import evaluate, last_cycle_mask
from src.models import lstm as L

SEED = 42; EPOCHS = 40; BATCH = 128; PATIENCE = 8
GEN = ROOT / "reports/generated"; FIG = ROOT / "reports/figures"; CK = ROOT / "models/checkpoints"
sns.set_theme(style="darkgrid")
SENSORS = json.loads((ROOT / "data/processed/preprocessing_config.json").read_text())["fd001"]["sensors"]
fd = add_rul_columns(load_fd001(ROOT / "data/raw/train_FD001.txt"))
sp = load_splits(ROOT / "data/processed/fd001_splits.json")
sub = lambda k: fd[fd.engine_id.isin(sp[k])].sort_values(["engine_id", "cycle"])
tr, va, te = sub("train"), sub("val"), sub("test")
scaler = fit_scaler(tr, SENSORS)                                   # train uniquement
trs, vas, tes = (apply_scaler(x, scaler, SENSORS) for x in (tr, va, te))
MAX_UNCAPPED = float(tr.RUL.max())

def seqs(d, window, target): return make_sequences(d, SENSORS, target, window, pad=True)

def run(name, window, units, target, dropout=0.2):
    scale = CAP if target == "RUL_capped" else MAX_UNCAPPED
    Xtr, ytr, _ = seqs(trs, window, target); Xva, yva, _ = seqs(vas, window, target)
    L.set_seed(SEED)
    m = L.build_lstm(window, len(SENSORS), units=units, dropout=dropout)
    t0 = time.perf_counter()
    h = m.fit(Xtr, ytr / scale, validation_data=(Xva, yva / scale), epochs=EPOCHS, batch_size=BATCH, verbose=0,
              callbacks=L.get_callbacks(CK / f"{name}.keras", PATIENCE))
    tt = time.perf_counter() - t0
    Xv, _, _ = seqs(vas, window, "RUL"); pv = m.predict(Xv, verbose=0).ravel() * scale
    r_true = evaluate(va.RUL, pv); r_cap = evaluate(va.RUL_capped, np.clip(pv, 0, CAP))
    ep = len(h.history["loss"]); best_ep = int(np.argmin(h.history["val_loss"])) + 1
    out = {"window": window, "units": list(units), "target": target, "dropout": dropout, "target_scale": scale,
           "epochs_run": ep, "best_epoch": best_ep, "train_time_s": round(tt, 1),
           "val_vs_true_RUL": r_true, "val_vs_capped_RUL(clip)": r_cap,
           "final_train_loss": float(h.history["loss"][best_ep - 1]), "final_val_loss": float(h.history["val_loss"][best_ep - 1])}
    print(f"{name:22s} win={window} units={units} tgt={target:10s} | epochs {ep} (best {best_ep}) | {tt:.0f}s | val RMSE vs plafonnée={r_cap['RMSE']:.2f} MAE={r_cap['MAE']:.2f} | vs réelle={r_true['RMSE']:.2f}", flush=True)
    pd.DataFrame(h.history).to_csv(GEN / f"lstm_history_{name}.csv", index=False)
    return out, m

results, models = {}, {}
for w in (30, 40, 50):
    n = f"w{w}_ref"; results[n], models[n] = run(n, w, (64, 32), "RUL_capped")
best = min(results, key=lambda k: results[k]["val_vs_capped_RUL(clip)"]["RMSE"]); bw = results[best]["window"]
print("meilleur window (validation):", bw, flush=True)
n = f"w{bw}_wide"; results[n], models[n] = run(n, bw, (128, 64), "RUL_capped")
n = f"w{bw}_uncapped"; results[n], models[n] = run(n, bw, (64, 32), "RUL")
sel = min(results, key=lambda k: results[k]["val_vs_capped_RUL(clip)"]["RMSE"]); cfg = results[sel]
print("config LSTM retenue:", sel, flush=True)

# ---------- test final (une seule fois) ----------
w, scale, tgt = cfg["window"], cfg["target_scale"], cfg["target"]
model = models[sel]
Xte, _, ids_te = seqs(tes, w, "RUL")
t0 = time.perf_counter(); pte = model.predict(Xte, verbose=0).ravel() * scale; t_pred = time.perf_counter() - t0
rf = pd.read_csv(ROOT / "data/processed/rf_test_predictions.csv") if (ROOT / "data/processed/rf_test_predictions.csv").exists() else None
out = te[["engine_id", "cycle", "RUL", "RUL_capped"]].reset_index(drop=True); out["pred_lstm"] = pte
if rf is not None:
    assert (rf.engine_id.values == out.engine_id.values).all() and (rf.cycle.values == out.cycle.values).all(), "lignes de test non alignées avec RF"
mu = evaluate(out.RUL, pte); mc = evaluate(out.RUL_capped, np.clip(pte, 0, CAP))
mask = last_cycle_mask(out.engine_id, out.cycle)
mu_l = evaluate(out.RUL[mask], pte[mask]); mc_l = evaluate(out.RUL_capped[mask], np.clip(pte[mask], 0, CAP))
final = {"selected": sel, "config": cfg, "all_experiments": results, "seed": SEED,
         "predict_time_s_test": round(t_pred, 4), "predict_ms_per_row": round(1000 * t_pred / len(out), 4),
         "test_all_cycles": {"vs_true_RUL": mu, "vs_capped_RUL_clipped": mc},
         "test_last_cycle_per_engine": {"vs_true_RUL": mu_l, "vs_capped_RUL_clipped": mc_l},
         "n_test_engines": int(out.engine_id.nunique()), "n_test_rows": int(len(out)),
         "note_padding": "les cycles < window sont complétés par répétition de la 1re mesure"}
(GEN / "lstm_results.json").write_text(json.dumps(final, indent=2))
out.to_csv(ROOT / "data/processed/lstm_test_predictions.csv", index=False)
meta = {"window": w, "features": SENSORS, "target": tgt, "target_scale": scale, "cap": CAP if tgt == "RUL_capped" else None,
        "units": cfg["units"], "dropout": cfg["dropout"], "seed": SEED}
L.save_bundle(model, meta, scaler, ROOT / "models/lstm_best.keras")

# ---------- figures ----------
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
for k, r in results.items():
    h = pd.read_csv(GEN / f"lstm_history_{k}.csv"); ax[0].plot(h.loss, label=k); ax[1].plot(h.val_loss, label=k)
ax[0].set(title="Training loss (MSE, cible normalisée)", xlabel="epoch", yscale="log"); ax[1].set(title="Validation loss (MSE, cible normalisée)", xlabel="epoch", yscale="log")
ax[1].legend(fontsize=7); fig.savefig(FIG / "lstm_learning_curves.png"); plt.close(fig)
ref = out.RUL_capped if tgt == "RUL_capped" else out.RUL
fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
ax[0].scatter(ref, pte, s=5, alpha=.35, color="#a78bfa"); lim = [0, max(ref.max(), pte.max())]; ax[0].plot(lim, lim, "r--", lw=1)
ax[0].set(title="Test : RUL réelle (cible d'entraînement) vs prédite (LSTM)", xlabel="réelle", ylabel="prédite")
for eid in out.engine_id.unique()[:3]:
    g = out[out.engine_id == eid]; ax[1].plot(g.cycle, g.RUL_capped, "--", lw=1); ax[1].plot(g.cycle, g.pred_lstm, lw=1.2, label=f"moteur {eid}")
ax[1].set(title="Trajectoire : réelle plafonnée (tirets) vs LSTM", xlabel="cycle"); ax[1].legend(fontsize=7)
fig.savefig(FIG / "lstm_actual_vs_predicted.png"); plt.close(fig)
print(json.dumps({k: final[k] for k in ["selected", "test_all_cycles", "test_last_cycle_per_engine", "predict_ms_per_row"]}, indent=2))
