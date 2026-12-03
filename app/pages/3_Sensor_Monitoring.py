import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components import charts, data, theme
from app.components.theme import COLORS
from src.services import inference as I

theme.setup("Sensor Monitoring Center", "📡", "Surveillance des capteurs, seuils configurables et mesures inhabituelles")
theme.banner("Les seuils ci-dessous sont des <b>écarts statistiques</b> par rapport à la phase saine d'entraînement, <b>pas</b> des seuils industriels. "
             "Aucune vibration ni donnée électrique dans FD001 ; le moteur à induction fournit courant, tension, vitesse et température (unités non documentées).")
ds = st.radio("Jeu de données", ["FD001", "Moteur à induction"], horizontal=True)
k = st.slider("Seuil d'alerte : |z| > k écarts-types de la phase saine", 2.0, 6.0, 3.0, 0.5)
if ds == "FD001":
    df = data.fd001(); stats = data.fd001_stats(); S = I.fd001_sensors(); gcol, tcol = "engine_id", "cycle"
    labels = {s: f"{s} · {I.FD001_DOC_NAMES.get(s, '')}" for s in S}
    default = [s for s in I.FD001_TEMPERATURE_SENSORS if s in S]
else:
    df = data.induction(); stats = data.induction_stats(); S = I.preprocessing_config()["induction"]["features"]; gcol, tcol = "trajectory_id", "step"
    labels = {s: s for s in S}; default = [s for s in ["Temperature", "Output_Current", "Speed"] if s in S]
ids = sorted(df[gcol].unique()); eid = st.selectbox("Moteur / trajectoire", ids)
sel = st.multiselect("Capteurs", S, default=default, format_func=lambda s: labels[s])
g = df[df[gcol] == eid].sort_values(tcol)
if not sel:
    st.info("Sélectionnez au moins un capteur."); st.stop()
z = (g[sel] - stats["healthy_mean"][sel]) / stats["std"][sel]
flag = z.abs() > k
st.metric("Mesures inhabituelles (tous capteurs sélectionnés)", int(flag.to_numpy().sum()), help="Nombre de points hors de ±k σ de la phase saine")
for s in sel:
    mu, sd = stats["healthy_mean"][s], stats["std"][s]
    fig = go.Figure()
    fig.add_hrect(y0=mu - k * sd, y1=mu + k * sd, fillcolor="rgba(16,185,129,.12)", line_width=0)
    fig.add_trace(go.Scatter(x=g[tcol], y=g[s], mode="lines", name=s, line=dict(color=COLORS["cyan"])))
    fig.add_trace(go.Scatter(x=g[tcol][flag[s]], y=g[s][flag[s]], mode="markers", name="inhabituelle", marker=dict(color=COLORS["red"], size=6)))
    fig.update_layout(title=f"{labels[s]} (bande verte = phase saine ± {k}σ)", xaxis_title=tcol); st.plotly_chart(charts.style(fig, 300), width="stretch")
with st.expander("Historique des mesures inhabituelles"):
    rows = g[[tcol] + sel][flag.any(axis=1)]
    st.dataframe(rows.round(3), width="stretch") if len(rows) else st.write("Aucune mesure hors seuil.")
st.caption("La « phase saine » est une hypothèse : cycles avec RUL > 125 (FD001) ou 90 premiers pas (induction), sur les moteurs d'entraînement.")
