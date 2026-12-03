import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.express as px
import streamlit as st

from app.components import charts, data, theme
from src.data.loaders import DataValidationError

theme.setup("Data Explorer", "🔎", "Exploration interactive des jeux de données")

up = st.file_uploader("Importer un fichier NASA (.txt, 26 colonnes) ou un CSV", type=["txt", "csv"])
if up is not None:
    try:
        st.session_state.uploaded_df = data.parse_upload(up); st.session_state.uploaded_name = up.name
        st.success(f"« {up.name} » importé : {st.session_state.uploaded_df.shape[0]} lignes × {st.session_state.uploaded_df.shape[1]} colonnes.")
    except DataValidationError as e:
        st.error(f"Fichier invalide : {e}")

options = ["FD001 (NASA C-MAPSS)", "Moteur à induction (OTG)"]
if st.session_state.uploaded_df is not None:
    options.append(f"Fichier importé : {st.session_state.uploaded_name}")
choice = st.selectbox("Jeu de données", options)
if choice.startswith("FD001"):
    df = data.fd001(); group, time_col = "engine_id", "cycle"
elif choice.startswith("Moteur"):
    df = data.induction(); group, time_col = "trajectory_id", "step"
    theme.banner("Les colonnes <code>trajectory_id</code> et <code>step</code> sont <b>inférées</b> (absentes du fichier d'origine).", warn=True)
else:
    df = st.session_state.uploaded_df; group = "engine_id" if "engine_id" in df.columns else None; time_col = "cycle" if "cycle" in df.columns else None

tabs = st.tabs(["Aperçu", "Statistiques", "Séries temporelles", "Distributions", "Corrélations"])
num = df.select_dtypes("number").columns.tolist()
with tabs[0]:
    st.write(f"**{df.shape[0]} lignes × {df.shape[1]} colonnes** · valeurs manquantes : {int(df.isna().sum().sum())} · doublons : {int(df.duplicated().sum())}")
    st.dataframe(df.head(20), width="stretch")
    st.dataframe(pd.DataFrame({"type": df.dtypes.astype(str), "manquantes": df.isna().sum(), "uniques": df.nunique()}), width="stretch")
with tabs[1]:
    st.dataframe(df[num].describe().T.round(4), width="stretch")
sel = st.multiselect("Capteurs / variables", num, default=[c for c in num if c.startswith("sensor_")][:3] or num[:3])
sub = df
if group:
    ids = sorted(df[group].unique().tolist()); chosen = st.multiselect("Filtrer les moteurs / trajectoires", ids, default=ids[:3])
    sub = df[df[group].isin(chosen)]
if time_col:
    lo, hi = int(df[time_col].min()), int(df[time_col].max())
    r = st.slider("Plage de cycles / pas", lo, hi, (lo, hi)); sub = sub[sub[time_col].between(*r)]
with tabs[2]:
    if not sel or sub.empty:
        st.info("Sélectionnez au moins une variable et un moteur.")
    elif time_col and group:
        for s in sel:
            fig = px.line(sub, x=time_col, y=s, color=group, title=s); st.plotly_chart(charts.style(fig, 300), width="stretch")
    else:
        st.line_chart(sub[sel])
with tabs[3]:
    for s in sel:
        st.plotly_chart(charts.style(px.histogram(sub, x=s, nbins=40, title=f"Distribution : {s}"), 280), width="stretch")
with tabs[4]:
    cols = sel if len(sel) >= 2 else num[:12]
    st.plotly_chart(charts.style(px.imshow(sub[cols].corr(), color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto", title="Corrélation (Pearson) des variables"), 560), width="stretch")
    st.caption("Une corrélation globale peut refléter une dérive commune dans le temps, pas une relation causale.")
