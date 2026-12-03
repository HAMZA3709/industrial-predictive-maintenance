import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components import charts, data, theme
from app.components.theme import COLORS, kpi
from src.database import db_manager as DB
from src.models import anomaly_detection as AD
from src.services import inference as I
from src.simulation import sensor_simulator as SIM

theme.setup("Sensor Simulation Lab", "🧪", "Simuler des scénarios de capteurs et observer la réaction des modèles")
DB.init_db()
theme.banner("<b>Simulation ≠ mesure.</b> Les valeurs simulées sont des perturbations (en écarts-types) appliquées à un historique réel ; elles ne sont jamais des mesures industrielles. "
             "Hors de la plage d'entraînement, les prédictions peuvent être peu fiables.", warn=True)
crit, warn = st.session_state.critical, st.session_state.warning
ds = st.radio("Jeu de données", ["FD001 (RF + LSTM, historique de cycles)", "Moteur à induction (RF + Isolation Forest, point unique)"], horizontal=True)
fd = ds.startswith("FD001")
try:
    if fd:
        ref = data.fd001(); S = I.fd001_sensors(); stats = data.fd001_stats(); temp = I.FD001_TEMPERATURE_SENSORS; gcol, tcol = "engine_id", "cycle"
        has_vib = False
    else:
        ref = data.induction(); S = I.preprocessing_config()["induction"]["features"]; stats = data.induction_stats(); temp = ["Temperature"]; gcol, tcol = "trajectory_id", "step"
        has_vib = False
        import joblib
        ib = joblib.load(I.MODELS / "induction_rf.joblib"); det = data.detector("induction")
    if fd:
        data.rf_bundle(); data.lstm_bundle()
except (FileNotFoundError, I.ModelNotAvailable) as e:
    st.error(f"Modèle indisponible : {e}"); st.stop()

c1, c2, c3 = st.columns(3)
test_ids = sorted(ref[ref.split == "test"][gcol].unique())
eid = c1.selectbox("Moteur / trajectoire de base (jeu de test)", test_ids)
g = ref[ref[gcol] == eid].sort_values(tcol)
tmin = 60 if fd else 0
t0 = c2.slider("Cycle / pas de départ", int(g[tcol].min()) + (tmin if fd else 0), int(g[tcol].max()), min(120, int(g[tcol].max())) if fd else 100)
scen = c3.selectbox("Scénario prédéfini", SIM.SCENARIOS, key="sim_scen")
c4, c5, c6 = st.columns(3)
sev = c4.slider("Sévérité (× direction de dégradation observée)", 0.0, 1.5, 0.5, 0.1)
tsig = c5.slider("High Temperature : décalage (σ)", 0.0, 6.0, 3.0, 0.5)
ramp = c6.slider("Montée progressive sur N derniers cycles", 1, 30, 10) if fd else 1

shifts = SIM.scenario_shifts(scen, stats, S, temp, sev, tsig, has_vib)
if shifts is None:
    reason = "aucune colonne de vibration dans ces jeux de données" if scen == "Abnormal Vibration" else "aucune colonne de température"
    st.warning(f"Scénario « {scen} » indisponible : {reason}. Les scénarios ne sont proposés que si les colonnes correspondantes existent.")
    shifts = {s: 0.0 for s in S}; scen_ok = False
else:
    scen_ok = True

sig = f"{ds}|{scen}|{sev}|{tsig}"
if st.session_state.get("sim_sig") != sig:           # le scénario/paramètres ont changé : on réinitialise les sliders
    for s in S:
        st.session_state[f"z_{s}"] = float(np.clip(shifts[s], -6, 6))
    st.session_state["sim_sig"] = sig
with st.expander("Ajuster manuellement les capteurs (décalage en écarts-types σ de la phase saine)", expanded=False):
    cols = st.columns(4)
    for i, s in enumerate(S):
        cols[i % 4].slider(s if not fd else f"{s} · {I.FD001_DOC_NAMES.get(s, '')[:22]}", -6.0, 6.0, key=f"z_{s}", step=0.1)
manual = {s: st.session_state[f"z_{s}"] for s in S}

if st.button("▶ Lancer la simulation", type="primary", disabled=not scen_ok):
    with st.spinner("Simulation…"):
        if fd:
            hist = g[g[tcol] <= t0].tail(90).copy()
            sim = SIM.apply_perturbation(hist, manual, stats["std"], ramp)
            b = data.predict_both(hist).iloc[-1]; p = data.predict_both(sim).iloc[-1]
            last = sim.iloc[-1]; rf0, ls0, rf1, ls1 = b.pred_rf, b.pred_lstm, p.pred_rf, p.pred_lstm
            anom = None
        else:
            row0 = g[g[tcol] == t0].iloc[0]; row1 = row0.copy()
            for s in S:
                row1[s] = row0[s] + manual[s] * float(stats["std"][s])
            rf0 = float(ib["model"].predict(pd.DataFrame([row0[S]]))[0]); rf1 = float(ib["model"].predict(pd.DataFrame([row1[S]]))[0]); ls0 = ls1 = None
            last = row1; hist = g[g[tcol] <= t0]; sim = None
            anom = (float(AD.score(det, pd.DataFrame([row0[S]])).anomaly_score.iloc[0]), float(AD.score(det, pd.DataFrame([row1[S]])).anomaly_score.iloc[0]), det["threshold"])
        ood = SIM.ood_report(last, stats, S)
    res = dict(scenario=scen, dataset="FD001" if fd else "induction", base=int(eid), t0=int(t0), rf_base=rf0, rf_sim=rf1, lstm_base=ls0, lstm_sim=ls1,
               ood=ood, params=json.dumps({k: round(v, 2) for k, v in manual.items() if v}), anom=anom)
    st.session_state.sim_last = (res, hist, sim)
    st.session_state.sim_scenarios.append({k: v for k, v in res.items() if k not in ("ood", "anom")} | {"n_ood": len(ood)})
    DB.log_simulation(res["dataset"], scen, eid, res["params"], rf1, ls1, bool(ood))

if "sim_last" in st.session_state:
    res, hist, sim = st.session_state.sim_last
    if res["dataset"] != ("FD001" if fd else "induction"):
        st.info("Relancez la simulation pour ce jeu de données.")
    else:
        k = st.columns(4 if fd else 3); unit = "cycles" if fd else "heures"
        with k[0]: kpi(f"RF · RUL de base", f"{res['rf_base']:.0f}", unit, COLORS["cyan"])
        with k[1]: kpi("RF · RUL simulée", f"{res['rf_sim']:.0f}", f"Δ {res['rf_sim'] - res['rf_base']:+.0f} {unit}", COLORS["orange"])
        if fd:
            with k[2]: kpi("LSTM · RUL de base", f"{res['lstm_base']:.0f}", unit, COLORS["violet"])
            with k[3]: kpi("LSTM · RUL simulée", f"{res['lstm_sim']:.0f}", f"Δ {res['lstm_sim'] - res['lstm_base']:+.0f} {unit}", COLORS["orange"])
            lv = I.risk_level(res["lstm_sim"], crit, warn); st.write(f"**Niveau de risque simulé (LSTM, seuils expérimentaux) :** {lv}")
        else:
            a = res["anom"]; k[2].metric("Score d'anomalie (base → simulé)", f"{a[0]:.3f} → {a[1]:.3f}", help=f"Alerte si < {a[2]:.3f}")
            st.caption("Étude complémentaire : RUL_hours issue d'un fichier aux trajectoires inférées ; interpréter avec prudence.")
        if res["ood"]:
            st.error("⚠️ Valeurs simulées HORS de la plage d'entraînement pour : " + ", ".join(f"{o['sensor']} ({o['value']:.2f} ∉ [{o['train_min']:.2f}, {o['train_max']:.2f}])" for o in res["ood"][:6]) +
                     " — la prédiction peut être peu fiable.")
        else:
            st.success("Valeurs simulées dans la plage observée à l'entraînement.")
        if fd and sim is not None:
            show = st.multiselect("Capteurs à visualiser", S, default=[s for s in S if abs(manual[s]) > 0][:3] or S[:2], key="sim_show")
            fig = go.Figure()
            for s in show:
                fig.add_trace(go.Scatter(x=hist.cycle, y=hist[s], name=f"{s} (réel)", mode="lines"))
                fig.add_trace(go.Scatter(x=sim.cycle, y=sim[s], name=f"{s} (simulé)", mode="lines", line=dict(dash="dot")))
            fig.update_layout(title="Historique réel vs simulé", xaxis_title="cycle"); st.plotly_chart(charts.style(fig, 380), width="stretch")

st.subheader("Comparaison des scénarios exécutés")
sc = pd.DataFrame(st.session_state.sim_scenarios)
if sc.empty:
    st.info("Aucune simulation lancée dans cette session. L'historique persistant est enregistré en base (page Reports).")
else:
    st.dataframe(sc.round(1), width="stretch", hide_index=True)
    val = "lstm_sim" if sc.lstm_sim.notna().any() else "rf_sim"
    fig = px.bar(sc.reset_index(), x="index", y=val, color="scenario", title=f"RUL simulée ({val}) par exécution"); st.plotly_chart(charts.style(fig, 300), width="stretch")
    ok = st.checkbox("Je confirme vouloir effacer les scénarios de cette session")
    if st.button("🗑 Effacer les scénarios de la session", disabled=not ok):
        st.session_state.sim_scenarios = []; st.session_state.pop("sim_last", None); st.rerun()
