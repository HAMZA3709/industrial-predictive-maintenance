import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from app.components import charts, data, theme
from src.database import db_manager as DB
from src.services import inference as I

theme.setup("Maintenance Planner", "🛠️", "Priorisation des inspections et suivi des interventions")
DB.init_db()
crit, warn, cut = st.session_state.critical, st.session_state.warning, st.session_state.replay_cycle
try:
    preds = data.predictions()
except (FileNotFoundError, I.ModelNotAvailable) as e:
    st.error(f"Prédictions indisponibles : {e}"); st.stop()

snap = I.fleet_snapshot(preds, cut, "pred_lstm", crit, warn)
an = data.fd001_anomaly_scores(); an_c = an[an.cycle == cut].set_index("engine_id").sustained
inter = DB.read_table("maintenance_interventions")
t1, t2, t3 = st.tabs(["Moteurs à inspecter", "Créer une intervention", "Interventions & historique"])

with t1:
    theme.banner(f"Flotte au cycle {cut} (rejeu, modifiable dans le tableau de bord). Règle de priorité <b>expérimentale</b> : tri par RUL prédite (LSTM), abaissée de 20 cycles si une anomalie soutenue est détectée.")
    s = snap[snap.state != "Failed"].copy()
    s["anomalie"] = s.engine_id.map(an_c).fillna(False).astype(bool)
    s["rf_rul"] = s.engine_id.map(preds[preds.cycle == cut].set_index("engine_id").pred_rf)
    s["score"] = s.pred - 20 * s.anomalie.astype(int)
    open_ids = set(inter[inter.status != "Completed"].engine_id) if len(inter) else set()
    s["intervention_ouverte"] = s.engine_id.isin(open_ids)
    need = s[(s.state.isin(["Critical", "Degraded"])) | s.anomalie].sort_values("score")
    st.write(f"**{len(need)} moteur(s) à inspecter** sur {len(s)} en service.")
    st.dataframe(need[["engine_id", "pred", "rf_rul", "state", "anomalie", "intervention_ouverte", "split"]].rename(columns={"pred": "RUL LSTM", "rf_rul": "RUL RF"}).round(1), width="stretch", hide_index=True)

with t2:
    default_e = int(need.engine_id.iloc[0]) if len(need) else 1
    with st.form("new_intervention", clear_on_submit=True):
        c1, c2, c3 = st.columns(3)
        engine = c1.selectbox("Moteur", sorted(preds.engine_id.unique()), index=sorted(preds.engine_id.unique()).index(default_e))
        prio = c2.selectbox("Priorité", list(DB.PRIORITIES), index=2)
        when = c3.date_input("Date prévue", date.today() + timedelta(days=7))
        desc = st.text_area("Description du problème", placeholder="Ex. RUL prédite faible et anomalie soutenue sur les capteurs de température.")
        sub = st.form_submit_button("Créer l'intervention", type="primary")
    if sub:
        try:
            i = DB.add_intervention(engine, "FD001", prio, desc, when); st.success(f"Intervention #{i} créée (statut Pending)."); st.rerun()
        except ValueError as e:
            st.error(str(e))

with t3:
    inter = DB.read_table("maintenance_interventions")
    if inter.empty:
        st.info("Aucune intervention enregistrée.")
    else:
        flt = st.multiselect("Statut", list(DB.STATUSES), default=list(DB.STATUSES))
        st.dataframe(inter[inter.status.isin(flt)][["id", "engine_id", "priority", "status", "planned_date", "description", "created_at", "updated_at"]], width="stretch", hide_index=True)
        a, b = st.columns(2)
        with a:
            st.write("**Changer le statut**")
            iid = st.selectbox("Intervention", inter.id.tolist(), key="st_id"); ns = st.selectbox("Nouveau statut", list(DB.STATUSES), key="st_new")
            if st.button("Mettre à jour"):
                DB.update_intervention_status(iid, ns); st.success("Statut mis à jour."); st.rerun()
        with b:
            st.write("**Supprimer (action destructive)**")
            did = st.selectbox("Intervention", inter.id.tolist(), key="del_id"); ok = st.checkbox("Je confirme la suppression définitive")
            if st.button("Supprimer", disabled=not ok):
                DB.delete_intervention(did); st.success("Intervention supprimée."); st.rerun()
