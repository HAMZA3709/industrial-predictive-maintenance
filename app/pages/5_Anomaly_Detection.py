import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components import charts, data, theme
from app.components.theme import COLORS
from src.database import db_manager as DB
from src.models import anomaly_detection as AD
from src.services import inference as I

theme.setup("Anomaly Detection Center", "🚨", "Isolation Forest non supervisé")
DB.init_db()
theme.banner("<b>Une anomalie n'est pas une panne.</b> Le détecteur signale une observation atypique par rapport à une phase de référence supposée saine. "
             "Aucun jeu de données ne contient de labels d'anomalie : aucune précision/rappel ne peut être calculé.")
ds = st.radio("Jeu de données", ["FD001", "Moteur à induction"], horizontal=True)
if ds == "FD001":
    ref = data.fd001(); F = I.fd001_sensors(); gcol, tcol, rcol, name = "engine_id", "cycle", "RUL", "fd001"
else:
    ref = data.induction(); F = I.preprocessing_config()["induction"]["features"]; gcol, tcol, rcol, name = "trajectory_id", "step", "RUL_hours", "induction"

with st.expander("⚙️ Entraîner un nouveau détecteur (moteurs d'entraînement uniquement)"):
    a, b = st.columns(2)
    if name == "fd001":
        thr = a.slider("Référence saine : RUL >", 50, 200, 125); mask = lambda d: d.RUL > thr
    else:
        thr = a.slider("Référence saine : N premiers pas", 20, 150, 90); mask = lambda d: d.step < thr
    q = b.slider("Quantile bas du score pour le seuil d'alerte", 0.001, 0.1, 0.01, 0.001, format="%.3f")
    if st.button("Entraîner le détecteur"):
        try:
            r = ref[(ref.split == "train") & mask(ref)]
            st.session_state[f"det_{name}"] = AD.fit_detector(r, F, q); st.success(f"Détecteur entraîné sur {len(r)} observations de référence (session uniquement).")
        except ValueError as e:
            st.error(f"Entraînement impossible : {e}")
try:
    det = st.session_state.get(f"det_{name}") or data.detector(name)
except FileNotFoundError as e:
    st.error(str(e)); st.stop()
st.caption("Détecteur : " + ("entraîné dans cette session" if st.session_state.get(f"det_{name}") else "modèle sauvegardé (scripts/phase7b_induction_anomaly.py)") + f" · seuil d'alerte = {det['threshold']:.4f}")

ids = sorted(ref[gcol].unique()); eid = st.selectbox("Moteur / trajectoire", ids, index=ids.index(ref[ref.split == "test"][gcol].iloc[0]))
g = ref[ref[gcol] == eid].sort_values(tcol); sc = AD.score(det, g); g = g.join(sc)
if g.split.iloc[0] != "test":
    st.caption("Moteur hors jeu de test : une partie de sa phase saine a servi à ajuster le détecteur.")
fig = go.Figure()
fig.add_trace(go.Scatter(x=g[tcol], y=g.anomaly_score, mode="lines", name="score", line=dict(color=COLORS["cyan"])))
fig.add_trace(go.Scatter(x=g[tcol][g.is_anomaly], y=g.anomaly_score[g.is_anomaly], mode="markers", name="anomalie", marker=dict(color=COLORS["red"], size=6)))
fig.add_hline(y=det["threshold"], line_color=COLORS["orange"], line_dash="dash")
fig.update_layout(title="Score d'anomalie (plus bas = plus atypique)", xaxis_title=tcol); st.plotly_chart(charts.style(fig, 360), width="stretch")
n_an = int(g.is_anomaly.sum()); st.write(f"**{n_an} observations atypiques sur {len(g)}** ({n_an / len(g):.0%}).")
if n_an:
    st.write(f"Première observation atypique : {tcol} = {int(g[g.is_anomaly][tcol].min())} " + (f"(RUL réelle à ce moment : {g[g.is_anomaly][rcol].iloc[0]:.0f})" if rcol in g else ""))

contrib = AD.sensor_contributions(det, g[F]); anom = g[g.is_anomaly]
tab1, tab2, tab3 = st.tabs(["Capteurs impliqués", "Normal vs anormal", "Alertes expérimentales"])
with tab1:
    if anom.empty:
        st.info("Aucune anomalie pour ce moteur.")
    else:
        mean_c = contrib.loc[anom.index].mean().sort_values(ascending=False)
        st.plotly_chart(charts.style(px.bar(mean_c.head(10).iloc[::-1], orientation="h", labels={"value": "|z| moyen vs référence", "index": "capteur"}, title="Écart moyen à la référence (anomalies)"), 340), width="stretch")
        st.caption("Écart standardisé à la phase saine : indication heuristique, pas une causalité.")
with tab2:
    s = st.selectbox("Capteur", F); gg = g.assign(statut=np.where(g.is_anomaly, "anormal", "normal"))
    st.plotly_chart(charts.style(px.box(gg, x="statut", y=s, color="statut", color_discrete_map={"normal": COLORS["green"], "anormal": COLORS["red"]}), 340), width="stretch")
with tab3:
    st.write("Génère une alerte expérimentale par observation atypique et l'enregistre en base.")
    if st.button("Enregistrer les alertes de ce moteur", disabled=anom.empty):
        top = contrib.loc[anom.index].apply(lambda r: ", ".join(r.sort_values(ascending=False).index[:3]), axis=1)
        df = pd.DataFrame({"engine_id": eid, "cycle": anom[tcol].astype(int), "anomaly_score": anom.anomaly_score, "top_sensors": top})
        n = DB.log_anomalies(df, ds); st.success(f"{n} alertes expérimentales enregistrées.")
    h = DB.read_table("anomalies")
    if len(h): st.dataframe(h.head(15), width="stretch", hide_index=True)
