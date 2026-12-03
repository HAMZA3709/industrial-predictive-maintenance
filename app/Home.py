import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components import charts, data, theme
from app.components.theme import COLORS, banner, kpi
from src.database import db_manager as DB
from src.services import inference as I

theme.setup("Executive Dashboard", "🏭", "Vue d'ensemble de la flotte de moteurs (NASA C-MAPSS FD001)")
DB.init_db()

try:
    preds = data.predictions()
except (I.ModelNotAvailable, FileNotFoundError) as e:
    st.error(f"Modèles ou données indisponibles : {e}")
    st.info("Entraînez d'abord les modèles : `python scripts/phase5_random_forest.py` puis `python scripts/phase6_lstm.py`.")
    st.stop()

banner("<b>Rejeu d'historiques run-to-failure</b> : la flotte est observée à un cycle choisi, ce n'est pas une surveillance temps réel. "
       "Les niveaux de risque utilisent des seuils expérimentaux (barre latérale).")
c1, c2, c3 = st.columns([2, 1, 1])
cutoff = c1.slider("Cycle d'observation de la flotte (rejeu)", 10, 340, key="replay_cycle")
model_name = c2.radio("Modèle de référence", ["LSTM", "Random Forest"], key="snap_model", horizontal=True)
split_f = c3.radio("Moteurs", ["Tous les moteurs", "Test uniquement (jamais vus)"], key="split_filter")

col = "pred_lstm" if model_name == "LSTM" else "pred_rf"
snap = I.fleet_snapshot(preds, cutoff, col, st.session_state.critical, st.session_state.warning)
if split_f.startswith("Test"):
    snap = snap[snap.split == "test"]
else:
    banner("Les prédictions sur les moteurs des jeux <i>train/val</i> sont <b>« en échantillon »</b> (le modèle les a vus à l'entraînement) : privilégiez « Test uniquement » pour juger la qualité.", warn=True)

alive = snap[snap.state != "Failed"]
an = data.fd001_anomaly_scores(); an_c = an[an.cycle == cutoff]
an_now = an_c[an_c.engine_id.isin(alive.engine_id) & an_c.sustained]
n_crit = int((snap.state == "Critical").sum()); open_i = DB.read_table("maintenance_interventions"); open_n = int((open_i.status != "Completed").sum()) if len(open_i) else 0

k = st.columns(7)
with k[0]: kpi("Total moteurs", len(snap), f"dont {int((snap.state == 'Failed').sum())} déjà en panne au cycle {cutoff}")
with k[1]: kpi("Healthy", int((snap.state == "Healthy").sum()), f"RUL prédite > {st.session_state.warning}", COLORS["green"])
with k[2]: kpi("Degraded", int((snap.state == "Degraded").sum()), f"{st.session_state.critical} < RUL ≤ {st.session_state.warning}", COLORS["orange"])
with k[3]: kpi("Critical", n_crit, f"RUL prédite ≤ {st.session_state.critical}", COLORS["red"])
with k[4]: kpi("RUL moyenne prédite", f"{alive.pred.mean():.0f}" if len(alive) else "–", "moteurs en service", COLORS["cyan"])
with k[5]: kpi("Anomalies détectées", len(an_now), "alerte soutenue (3 cycles)", COLORS["violet"])
with k[6]: kpi("Alertes maintenance", n_crit, f"{open_n} intervention(s) ouverte(s)", COLORS["red"])
st.write("")

a, b = st.columns(2)
with a:
    cnt = snap.state.value_counts().reindex(["Healthy", "Degraded", "Critical", "Failed"]).fillna(0).reset_index()
    cnt.columns = ["state", "n"]
    fig = px.pie(cnt, names="state", values="n", hole=.55, color="state", color_discrete_map={s: charts.state_color(s) for s in cnt.state})
    fig.update_layout(title="Distribution de l'état des moteurs"); st.plotly_chart(charts.style(fig), width="stretch")
with b:
    top = alive.sort_values("pred").head(25)
    fig = px.bar(top, x="engine_id", y="pred", color="state", color_discrete_map={s: charts.state_color(s) for s in top.state.unique()},
                 labels={"pred": "RUL prédite (cycles)", "engine_id": "Moteur"}, title="Comparaison des moteurs (25 RUL les plus basses)")
    fig.update_xaxes(type="category"); st.plotly_chart(charts.style(fig), width="stretch")

st.subheader("Évolution de la RUL")
default = [int(x) for x in alive.sort_values("pred").engine_id.head(3)] if len(alive) else []
sel = st.multiselect("Moteurs à tracer", sorted(snap.engine_id.tolist()), default=default)
fig = go.Figure()
for e in sel:
    g = preds[(preds.engine_id == e) & (preds.cycle <= cutoff)]
    fig.add_trace(go.Scatter(x=g.cycle, y=g[col], name=f"Moteur {e} (préd.)", mode="lines"))
    fig.add_trace(go.Scatter(x=g.cycle, y=g.RUL_capped, name=f"Moteur {e} (réelle plafonnée)", mode="lines", line=dict(dash="dot")))
fig.add_hline(y=st.session_state.critical, line_color=COLORS["red"], line_dash="dash"); fig.add_hline(y=st.session_state.warning, line_color=COLORS["orange"], line_dash="dash")
fig.update_layout(xaxis_title="cycle", yaxis_title="RUL (cycles)"); st.plotly_chart(charts.style(fig, 400), width="stretch")

d1, d2 = st.columns(2)
with d1:
    st.subheader("Historique des prédictions enregistrées")
    h = DB.read_table("predictions")
    if h.empty:
        st.info("Aucune prédiction enregistrée. Utilisez « RUL Prediction » puis « Enregistrer ».")
    else:
        st.dataframe(h[["created_at", "engine_id", "cycle", "rf_rul", "lstm_rul", "risk_level"]].head(10).round(1), width="stretch", hide_index=True)
with d2:
    st.subheader("Dernières alertes")
    al = snap[snap.state == "Critical"].sort_values("pred")[["engine_id", "cycle", "pred", "state", "split"]].head(10)
    if al.empty:
        st.success("Aucun moteur critique au cycle sélectionné.")
    else:
        st.dataframe(al.rename(columns={"pred": "RUL prédite"}).round(1), width="stretch", hide_index=True)
