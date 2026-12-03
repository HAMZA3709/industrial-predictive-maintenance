import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import streamlit as st

from app.components import data, theme
from src.assistant import copilot as C
from src.database import db_manager as DB
from src.services import inference as I

for _k in ("OLLAMA_MODEL", "OLLAMA_HOST", "LLM_API_URL", "LLM_API_KEY", "LLM_MODEL"):   # secrets Streamlit -> environnement (jamais en dur)
    try:
        if _k in st.secrets and not os.environ.get(_k):
            os.environ[_k] = str(st.secrets[_k])
    except Exception:
        pass
theme.setup("Industrial Maintenance Copilot", "🤖", "Assistant conversationnel fondé sur les résultats réellement calculés")
DB.init_db()
cfg = C.llm_config()
theme.banner("Mode actuel : <b>" + (f"LLM ({cfg['kind']})" if cfg else "sans LLM") + "</b>. L'assistant répond à partir des résultats calculés dans l'application et n'invente ni prédictions ni mesures. "
             + ("" if cfg else "Pour activer un LLM : définissez <code>OLLAMA_MODEL</code> (Ollama local) ou <code>LLM_API_URL</code> + <code>LLM_API_KEY</code> (+ <code>LLM_MODEL</code>) dans l'environnement ou les secrets."))

try:
    preds = data.predictions()
except (FileNotFoundError, I.ModelNotAvailable) as e:
    st.error(f"Prédictions indisponibles : {e}"); st.stop()
crit, warn, cut = st.session_state.critical, st.session_state.warning, st.session_state.replay_cycle
sh = data.rf_shap_global()
rf_imp = pd.Series(np.abs(sh[0]).mean(0), index=list(sh[1].columns)).sort_values(ascending=False) if sh else None
cmp_ = data.read_csv_safe(I.GEN / "model_comparison.csv")
ctx = C.Context(snapshot=I.fleet_snapshot(preds, cut, "pred_lstm", crit, warn), preds=preds,
                comparison=cmp_.set_index("Modèle") if cmp_ is not None else None, comparison_stats=data.read_json("comparison_stats.json"),
                rf_importance=rf_imp, lstm_importance=data.read_csv_safe(I.GEN / "lstm_permutation_importance.csv"),
                interventions=DB.read_table("maintenance_interventions"), anomaly_summary=data.read_json("induction_anomaly_results.json"),
                cutoff_cycle=cut, critical=crit, warning=warn, explain_row_fn=data.rf_explain)

st.write("**Questions suggérées**")
cols = st.columns(5); sugg = ["Quel moteur nécessite une intervention en priorité ?", "Pourquoi le moteur 15 présente-t-il une RUL faible ?",
                              "Compare les résultats Random Forest et LSTM.", "Quels sont les capteurs les plus importants ?", "Explique les résultats de mon modèle."]
clicked = None
for c, q in zip(cols, sugg):
    if c.button(q, key=f"sg_{q[:12]}"): clicked = q
for m in st.session_state.chat:
    with st.chat_message(m["role"]): st.write(m["content"])
q = st.chat_input("Posez une question sur les moteurs, les prédictions, les capteurs, les anomalies, les interventions…") or clicked
if q:
    st.session_state.chat.append({"role": "user", "content": q})
    with st.chat_message("user"): st.write(q)
    with st.chat_message("assistant"):
        with st.spinner("Analyse des résultats…"):
            ans, mode = C.answer(q, ctx)
        st.write(ans); st.caption(f"Mode : {mode}")
    st.session_state.chat.append({"role": "assistant", "content": ans})
if st.session_state.chat and st.button("🗑 Effacer la conversation"):
    st.session_state.chat = []; st.rerun()
