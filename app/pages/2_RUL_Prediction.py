import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from app.components import charts, data, theme
from app.components.theme import COLORS, kpi
from src.database import db_manager as DB
from src.services import inference as I
from src.services.recommendations import recommend

theme.setup("RUL Prediction Center", "🎯", "Prédiction de la durée de vie restante : Random Forest vs LSTM")
DB.init_db()
crit, warn = st.session_state.critical, st.session_state.warning
S = I.fd001_sensors()
up = st.session_state.uploaded_df
can_upload = up is not None and {"engine_id", "cycle", *S}.issubset(up.columns)
src = st.radio("Source des données", ["FD001 (intégré)"] + ([f"Fichier importé : {st.session_state.uploaded_name}"] if can_upload else []), horizontal=True)
if up is not None and not can_upload:
    st.caption("Le fichier importé n'a pas le format FD001 (engine_id, cycle, capteurs) : prédiction impossible avec ces modèles.")

try:
    if src.startswith("FD001"):
        preds = data.predictions(); df = data.fd001()
    else:
        df = up.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
        with st.spinner("Calcul des prédictions…"):
            preds = data.predict_both(df)
        preds["split"] = "importé"; preds["RUL_capped"] = np.nan
except (I.ModelNotAvailable, FileNotFoundError) as e:
    st.error(f"Modèle indisponible : {e}"); st.stop()

split_of = preds.groupby("engine_id").split.first().to_dict()
eid = st.selectbox("Moteur", sorted(preds.engine_id.unique()), format_func=lambda e: f"Moteur {e} ({split_of[e]})")
g = preds[preds.engine_id == eid].sort_values("cycle")
cyc = st.slider("Cycle", int(g.cycle.min()), int(g.cycle.max()), min(150, int(g.cycle.max())))
r = g[g.cycle == cyc].iloc[0]
if split_of[eid] in ("train", "val"):
    theme.banner("Ce moteur appartient au jeu d'<b>entraînement/validation</b> : sa prédiction est « en échantillon » et flatte les performances.", warn=True)
if cyc < 50:
    st.caption("Cycle < 50 : la fenêtre du LSTM est complétée en répétant la première mesure (moins fiable).")

lv_rf, lv_ls = I.risk_level(r.pred_rf, crit, warn), I.risk_level(r.pred_lstm, crit, warn)
order = {"Healthy": 0, "Degraded": 1, "Critical": 2}; overall = max([lv_rf, lv_ls], key=lambda x: order[x])
k = st.columns(5)
with k[0]: kpi("Engine ID", eid, f"cycle {cyc} · {split_of[eid]}")
with k[1]: kpi("Random Forest RUL", f"{r.pred_rf:.1f}", lv_rf, COLORS["cyan"])
with k[2]: kpi("LSTM RUL", f"{r.pred_lstm:.1f}", lv_ls, COLORS["violet"])
with k[3]: kpi("Écart de prédiction", f"{abs(r.pred_rf - r.pred_lstm):.1f}", "cycles")
with k[4]: kpi("Niveau de risque", overall, "le plus sévère des deux modèles", charts.state_color(overall))
st.write("")

a, b = st.columns([1, 2])
with a:
    st.plotly_chart(charts.gauge(float(r.pred_lstm), crit, warn, title="LSTM : RUL prédite"), width="stretch")
    st.plotly_chart(charts.gauge(float(r.pred_rf), crit, warn, title="Random Forest : RUL prédite"), width="stretch")
with b:
    h = g[g.cycle <= cyc]; fig = go.Figure()
    fig.add_trace(go.Scatter(x=h.cycle, y=h.pred_rf, name="Random Forest", line=dict(color=COLORS["cyan"])))
    fig.add_trace(go.Scatter(x=h.cycle, y=h.pred_lstm, name="LSTM", line=dict(color=COLORS["violet"])))
    if src.startswith("FD001"):
        fig.add_trace(go.Scatter(x=h.cycle, y=h.RUL_capped, name="RUL réelle plafonnée (125)", line=dict(color="white", dash="dot")))
    fig.add_hline(y=crit, line_color=COLORS["red"], line_dash="dash"); fig.add_hline(y=warn, line_color=COLORS["orange"], line_dash="dash")
    fig.update_layout(title="RUL prédite au fil des cycles", xaxis_title="cycle", yaxis_title="RUL (cycles)"); st.plotly_chart(charts.style(fig, 540), width="stretch")

if src.startswith("FD001"):
    st.caption(f"RUL réelle (connue car run-to-failure) : {r.RUL:.0f} cycles (plafonnée : {r.RUL_capped:.0f}). Erreur RF = {r.pred_rf - r.RUL_capped:+.1f} ; LSTM = {r.pred_lstm - r.RUL_capped:+.1f}.")
with st.expander("Valeurs des capteurs à ce cycle"):
    row = df[(df.engine_id == eid) & (df.cycle == cyc)][S].iloc[0]
    t = row.rename("valeur").to_frame(); t["description (doc. C-MAPSS, absente du fichier)"] = [I.FD001_DOC_NAMES.get(s, "") for s in t.index]
    st.dataframe(t, width="stretch")
for line in recommend(float(r.pred_rf), float(r.pred_lstm), overall, None, crit, warn):
    st.write("• " + line)
if st.button("💾 Enregistrer cette prédiction dans l'historique", type="primary"):
    DB.log_prediction("FD001" if src.startswith("FD001") else "import", eid, cyc, r.pred_rf, r.pred_lstm, overall, f"{crit}/{warn}")
    st.success("Prédiction enregistrée (visible dans le tableau de bord et les exports).")
