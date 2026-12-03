import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components import charts, data, theme
from app.components.theme import COLORS, kpi
from src.services import inference as I
from src.simulation import sensor_simulator as SIM

theme.setup("Digital Twin", "🛰️", "Prototype de jumeau numérique d'un turboréacteur, piloté par les données")
theme.banner("<b>Prototype schématique</b> : la géométrie est illustrative. La couleur de chaque composant est un <b>indice d'écart statistique</b> (moyenne des |z| des capteurs associés, d'après la documentation C-MAPSS) par rapport à la phase saine ; ce n'est pas une mesure d'usure physique.", warn=True)
crit, warn = st.session_state.critical, st.session_state.warning
try:
    ref = data.fd001(); stats = data.fd001_stats(); data.rf_bundle(); data.lstm_bundle()
except (FileNotFoundError, I.ModelNotAvailable) as e:
    st.error(f"Modèle indisponible : {e}"); st.stop()
S = I.fd001_sensors()
COMPONENTS = {  # (nom, rayon, longueur, capteurs associés — association documentaire, schématique)
    "Fan": (1.0, 0.6, ["sensor_8", "sensor_13"]), "LPC": (0.85, 0.9, ["sensor_2"]), "HPC": (0.7, 1.1, ["sensor_3", "sensor_7", "sensor_11"]),
    "Combustor": (0.75, 0.9, ["sensor_12"]), "HPT": (0.65, 0.7, ["sensor_9", "sensor_20"]), "LPT": (0.75, 0.9, ["sensor_4", "sensor_21"])}

def indices(row: pd.Series) -> dict:
    z = ((row[S] - stats["healthy_mean"][S]) / stats["std"][S]).abs()
    return {n: float(z[[s for s in sens if s in S]].mean()) for n, (_, _, sens) in COMPONENTS.items()}

def engine_fig(idx: dict, title: str) -> go.Figure:
    fig = go.Figure(); x0 = 0.0; th = np.linspace(0, 2 * np.pi, 40)
    for n, (r, L, _) in COMPONENTS.items():
        xs = np.linspace(x0, x0 + L, 8); X_, T_ = np.meshgrid(xs, th); R_ = np.full_like(X_, r)
        v = idx[n]; fig.add_trace(go.Surface(x=X_, y=R_ * np.cos(T_), z=R_ * np.sin(T_), surfacecolor=np.full_like(X_, v), cmin=0, cmax=4,
                                             colorscale=[[0, COLORS["green"]], [.4, COLORS["orange"]], [1, COLORS["red"]]], showscale=False, name=n,
                                             hovertemplate=f"{n}<br>indice d'écart = {v:.2f} σ<extra></extra>"))
        fig.add_trace(go.Scatter3d(x=[x0 + L / 2], y=[0], z=[r + .25], mode="text", text=[n], showlegend=False, textfont=dict(color="white", size=11)))
        x0 += L
    fig.update_layout(title=title, scene=dict(aspectmode="data", xaxis_visible=False, yaxis_visible=False, zaxis_visible=False, bgcolor="#0f1a2c"), height=420, margin=dict(l=0, r=0, t=40, b=0), paper_bgcolor="rgba(0,0,0,0)", font=dict(color=COLORS["text"]))
    return fig

c1, c2 = st.columns(2)
eid = c1.selectbox("Moteur (jeu de test)", sorted(ref[ref.split == "test"].engine_id.unique()))
g = ref[ref.engine_id == eid].sort_values("cycle")
cyc = c2.slider("Cycle (évolution temporelle)", 1, int(g.cycle.max()), min(120, int(g.cycle.max())))
row = g[g.cycle == cyc].iloc[0]; idx_real = indices(row)

st.subheader("Comparaison de scénarios")
sc = st.selectbox("Scénario à comparer aux données réelles", [s for s in SIM.SCENARIOS if s != "Abnormal Vibration"])
sev = st.slider("Sévérité de la dégradation simulée", 0.0, 1.5, 0.5, 0.1)
shifts = SIM.scenario_shifts(sc, stats, S, I.FD001_TEMPERATURE_SENSORS, sev, 3.0, False)
hist = g[g.cycle <= cyc].tail(90); sim = SIM.apply_perturbation(hist, shifts, stats["std"], 10)
idx_sim = indices(sim.iloc[-1])
with st.spinner("Prédictions…"):
    p0 = data.predict_both(hist).iloc[-1]; p1 = data.predict_both(sim).iloc[-1]

a, b = st.columns(2)
with a:
    st.plotly_chart(engine_fig(idx_real, f"Réel · moteur {eid}, cycle {cyc}"), width="stretch")
    kpi("RUL (LSTM / RF)", f"{p0.pred_lstm:.0f} / {p0.pred_rf:.0f}", I.risk_level(p0.pred_lstm, crit, warn), charts.state_color(I.risk_level(p0.pred_lstm, crit, warn)))
with b:
    st.plotly_chart(engine_fig(idx_sim, f"SIMULÉ · {sc} (sévérité {sev})"), width="stretch")
    kpi("RUL simulée (LSTM / RF)", f"{p1.pred_lstm:.0f} / {p1.pred_rf:.0f}", I.risk_level(p1.pred_lstm, crit, warn), charts.state_color(I.risk_level(p1.pred_lstm, crit, warn)))
ood = SIM.ood_report(sim.iloc[-1], stats, S)
if ood:
    st.error("Valeurs simulées hors plage d'entraînement : prédiction potentiellement peu fiable.")

st.subheader("Paramètres et évolution temporelle")
t = pd.DataFrame({"indice d'écart (σ) réel": idx_real, "simulé": idx_sim}).round(2); st.dataframe(t, width="stretch")
evo = pd.DataFrame([indices(r) for _, r in g.iterrows()], index=g.cycle)
fig = go.Figure([go.Scatter(x=evo.index, y=evo[c], name=c, mode="lines") for c in evo.columns]); fig.add_vline(x=cyc, line_color="white", line_dash="dot")
fig.update_layout(title="Indice d'écart par composant au fil des cycles (données réelles)", xaxis_title="cycle", yaxis_title="|z| moyen"); st.plotly_chart(charts.style(fig, 360), width="stretch")
