import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from datetime import datetime

import pandas as pd
import streamlit as st

from app.components import data, theme
from src.database import db_manager as DB
from src.reports.pdf_report import build_engine_report
from src.services import inference as I
from src.services.recommendations import recommend

theme.setup("Reports & Export", "📄", "Exports CSV et rapport PDF par moteur")
DB.init_db()
crit, warn = st.session_state.critical, st.session_state.warning
try:
    preds = data.predictions()
except (FileNotFoundError, I.ModelNotAvailable) as e:
    st.error(f"Prédictions indisponibles : {e}"); st.stop()
stamp = datetime.now().strftime("%Y%m%d_%H%M")
t1, t2 = st.tabs(["Exports CSV", "Rapport PDF"])

with t1:
    items = {"Prédictions (tous moteurs, RF + LSTM)": ("predictions_all", preds),
             "Prédictions enregistrées (historique)": ("predictions_history", DB.read_table("predictions")),
             "Anomalies enregistrées": ("anomalies", DB.read_table("anomalies")),
             "Interventions de maintenance": ("interventions", DB.read_table("maintenance_interventions")),
             "Historique des simulations": ("simulations", DB.read_table("simulation_history"))}
    for label, (fn, df) in items.items():
        c1, c2 = st.columns([3, 1]); c1.write(f"**{label}** — {len(df)} lignes")
        c2.download_button("Télécharger CSV", df.to_csv(index=False).encode("utf-8"), f"{fn}_{stamp}.csv", "text/csv", key=f"dl_{fn}", disabled=df.empty)

with t2:
    ids = sorted(preds.engine_id.unique()); split_of = preds.groupby("engine_id").split.first()
    eid = st.selectbox("Moteur", ids, index=ids.index(int(preds[preds.split == "test"].engine_id.iloc[0])), format_func=lambda e: f"Moteur {e} ({split_of[e]})")
    g = preds[preds.engine_id == eid].sort_values("cycle")
    cyc = st.slider("Cycle analysé", int(g.cycle.min()), int(g.cycle.max()), min(120, int(g.cycle.max())))
    if st.button("Générer le rapport PDF", type="primary"):
        try:
            with st.spinner("Génération du rapport…"):
                r = g[g.cycle == cyc].iloc[0]
                order = {"Healthy": 0, "Degraded": 1, "Critical": 2}
                risk = max([I.risk_level(r.pred_rf, crit, warn), I.risk_level(r.pred_lstm, crit, warn)], key=lambda x: order[x])
                an = data.fd001_anomaly_scores(); a = an[(an.engine_id == eid) & (an.cycle <= cyc) & an.is_anomaly]
                share = float(an[(an.engine_id == eid) & (an.cycle.between(cyc - 9, cyc))].is_anomaly.mean())
                try:
                    ex = data.rf_explain(eid, cyc).head(3)
                    expl = ("Variables qui influencent le plus la prédiction du Random Forest (SHAP) : " + ", ".join(f"{x.feature} ({x.shap:+.1f} cycles)" for x in ex.itertuples()) +
                            ".\nCes attributions décrivent le comportement du modèle, pas une cause physique démontrée.")
                except Exception as e:
                    expl = f"Explication SHAP indisponible ({e})."
                cmp_ = data.read_csv_safe(I.GEN / "model_comparison.csv")
                pdf = build_engine_report(eid, g.assign(RUL_capped=g.RUL_capped), cyc, (crit, warn), risk, recommend(r.pred_rf, r.pred_lstm, risk, share, crit, warn),
                                          cmp_.set_index("Modèle") if cmp_ is not None else None, a, expl)
            st.session_state.pdf = (pdf, f"rapport_moteur_{eid}_cycle_{cyc}_{stamp}.pdf")
            st.success("Rapport généré.")
        except Exception as e:
            st.error(f"Échec de la génération du PDF : {e}")
    if "pdf" in st.session_state:
        st.download_button("⬇️ Télécharger le PDF", st.session_state.pdf[0], st.session_state.pdf[1], "application/pdf")
