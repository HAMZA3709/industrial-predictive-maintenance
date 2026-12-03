import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st

from app.components import charts, data, theme
from app.components.theme import COLORS
from src.data.preprocessing import apply_scaler, make_sequences
from src.explainability import shap_analysis as X
from src.services import inference as I

theme.setup("Explainable AI", "🧠", "Pourquoi le modèle prédit-il cette RUL ?")
theme.banner("Ces méthodes expliquent le <b>comportement du modèle</b>, pas les causes physiques d'une dégradation. "
             "Une variable importante pour le modèle n'est pas démontrée comme cause de la panne.", warn=True)
try:
    rf_b = data.rf_bundle(); ls_b = data.lstm_bundle(); ref = data.fd001()
except (FileNotFoundError, I.ModelNotAvailable) as e:
    st.error(f"Modèle indisponible : {e}"); st.stop()
sh = data.rf_shap_global()
tab_rf, tab_one, tab_lstm = st.tabs(["Random Forest : vue globale (SHAP)", "Explication d'une prédiction", "LSTM : perturbation"])

with tab_rf:
    st.caption("SHAP (TreeExplainer) sur un échantillon de 600 lignes des moteurs de test. Somme des contributions + valeur de base = prédiction (vérifié).")
    if sh is None:
        st.warning("Valeurs SHAP non calculées : lancez `python scripts/phase12_xai_cache.py`.")
    else:
        sv, Xs = sh; feats = list(Xs.columns)
        imp = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False)
        st.plotly_chart(charts.style(px.bar(imp.head(15).iloc[::-1], orientation="h", labels={"value": "|SHAP| moyen (cycles)", "index": "variable"}, title="Feature importance (|SHAP| moyen)"), 440), width="stretch")
        c1, c2 = st.columns(2)
        with c1:
            st.write("**SHAP Summary Plot**")
            plt.figure(figsize=(6, 5)); shap.summary_plot(sv, Xs, max_display=12, show=False); st.pyplot(plt.gcf(), clear_figure=True)
        with c2:
            f = st.selectbox("Variable (dependence plot)", imp.index.tolist())
            plt.figure(figsize=(6, 5)); shap.dependence_plot(f, sv, Xs, show=False, interaction_index=None); st.pyplot(plt.gcf(), clear_figure=True)

with tab_one:
    eid = st.selectbox("Moteur (jeu de test)", sorted(ref[ref.split == "test"].engine_id.unique()))
    g = ref[ref.engine_id == eid]; cyc = st.slider("Cycle", int(g.cycle.min()), int(g.cycle.max()), min(120, int(g.cycle.max())))
    ex = data.rf_explain(eid, cyc); base = ex.attrs["base_value"]; pred = ex.attrs["prediction"]
    st.write(f"**Question : pourquoi le Random Forest prédit-il {pred:.1f} cycles pour le moteur {eid} au cycle {cyc} ?**")
    st.write(f"Valeur de base (moyenne des prédictions) = {base:.1f} ; chaque barre ci-dessous ajoute ou retire des cycles.")
    top = ex.head(10).iloc[::-1]
    fig = go.Figure(go.Bar(x=top.shap, y=top.feature, orientation="h", marker_color=[COLORS["red"] if v < 0 else COLORS["green"] for v in top.shap]))
    fig.update_layout(title="Contributions SHAP (rouge = réduit la RUL prédite, vert = l'augmente)", xaxis_title="cycles"); st.plotly_chart(charts.style(fig, 400), width="stretch")
    lo = ex[ex.shap < 0].head(3)
    if len(lo):
        st.write("Les variables qui **tirent la RUL vers le bas** : " + ", ".join(f"`{r.feature}` ({r.shap:+.1f})" for r in lo.itertuples()) + ".")
    with st.expander("Table complète"):
        st.dataframe(ex.round(3), width="stretch", hide_index=True)

with tab_lstm:
    st.caption("Le LSTM n'est pas un modèle à arbres : on mesure l'effet de **perturbations** (permutation d'un capteur sur tout le jeu de test ; occlusion d'un capteur sur une fenêtre).")
    imp_l = data.read_csv_safe(I.GEN / "lstm_permutation_importance.csv")
    if imp_l is None:
        st.warning("Importance par permutation non calculée : lancez `python scripts/phase12_xai_cache.py`.")
    else:
        st.plotly_chart(charts.style(px.bar(imp_l.iloc[::-1], x="rmse_increase", y="sensor", orientation="h", error_x="std", title="Hausse du RMSE (cycles) quand un capteur est permuté"), 440), width="stretch")
    st.write("**Occlusion sur une fenêtre**")
    e2 = st.selectbox("Moteur", sorted(ref[ref.split == "test"].engine_id.unique()), key="occ_e"); g2 = ref[ref.engine_id == e2].sort_values("cycle")
    c2 = st.slider("Cycle", int(g2.cycle.min()), int(g2.cycle.max()), min(120, int(g2.cycle.max())), key="occ_c")
    m = ls_b["meta"]; feats = m["features"]; dd = apply_scaler(g2.assign(_y=g2.RUL_capped), ls_b["scaler"], feats)
    Xw, _, _ = make_sequences(dd, feats, "_y", m["window"], pad=True); win = Xw[list(g2.cycle).index(c2)]
    stats = data.fd001_stats(); base_vec = ls_b["scaler"].transform(pd.DataFrame([stats["healthy_mean"][feats]]))[0]
    occ = X.lstm_occlusion_row(ls_b["model"], win, feats, base_vec, m["target_scale"])
    st.write(f"Prédiction LSTM : **{occ.attrs['prediction']:.1f} cycles**. Effet = prédiction − prédiction si le capteur était à sa valeur saine moyenne (négatif : le capteur observé réduit la RUL prédite).")
    o = occ.head(10).iloc[::-1]
    fig = go.Figure(go.Bar(x=o.effect_on_prediction, y=o.sensor, orientation="h", marker_color=[COLORS["red"] if v < 0 else COLORS["green"] for v in o.effect_on_prediction]))
    st.plotly_chart(charts.style(fig, 380), width="stretch")
