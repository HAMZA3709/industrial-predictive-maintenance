"""Industrial Maintenance Copilot.
Mode 1 (par défaut, sans LLM) : réponses déterministes construites UNIQUEMENT à partir des résultats calculés.
Mode 2 (optionnel) : LLM via Ollama local ou API compatible OpenAI ; il reçoit les mêmes faits et la consigne
de ne rien inventer. Les clés d'API viennent de l'environnement / des secrets Streamlit, jamais du code."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Context:
    snapshot: pd.DataFrame | None = None          # état de la flotte (rejeu) : engine_id, cycle, pred, state, ...
    preds: pd.DataFrame | None = None             # prédictions RF/LSTM par cycle
    comparison: pd.DataFrame | None = None        # tableau RF vs LSTM
    comparison_stats: dict = field(default_factory=dict)
    rf_importance: pd.Series | None = None        # mean |SHAP|
    lstm_importance: pd.DataFrame | None = None   # importance par permutation
    interventions: pd.DataFrame | None = None
    anomaly_summary: dict = field(default_factory=dict)
    cutoff_cycle: int | None = None
    critical: float = 30
    warning: float = 80
    explain_row_fn: object = None                 # callable(engine_id, cycle) -> DataFrame SHAP trié


def _need(x, what: str):
    if x is None or (hasattr(x, "empty") and x.empty):
        return f"Je n'ai pas de données calculées pour « {what} » : lancez d'abord l'étape correspondante dans l'application."
    return None


def _priority(ctx: Context, n: int = 5) -> str:
    if (e := _need(ctx.snapshot, "l'état de la flotte")):
        return e
    s = ctx.snapshot[ctx.snapshot.state != "Failed"].sort_values("pred").head(n)
    lines = [f"Moteurs à inspecter en priorité au cycle {ctx.cutoff_cycle} (RUL prédite par le LSTM, seuils expérimentaux {ctx.critical}/{ctx.warning}) :"]
    for r in s.itertuples():
        open_i = ""
        if ctx.interventions is not None and not ctx.interventions.empty:
            m = ctx.interventions[(ctx.interventions.engine_id == r.engine_id) & (ctx.interventions.status != "Completed")]
            open_i = f" — intervention déjà ouverte ({len(m)})" if len(m) else ""
        lines.append(f"- Moteur {r.engine_id} : RUL ≈ {r.pred:.0f} cycles ({r.state}){open_i}")
    return "\n".join(lines)


def _why_engine(ctx: Context, eid: int) -> str:
    if (e := _need(ctx.preds, "les prédictions")):
        return e
    g = ctx.preds[ctx.preds.engine_id == eid]
    if g.empty:
        return f"Le moteur {eid} n'existe pas dans les données chargées."
    cyc = ctx.cutoff_cycle if ctx.cutoff_cycle in set(g.cycle) else int(g.cycle.max())
    r = g[g.cycle == cyc].iloc[0]
    txt = (f"Moteur {eid}, cycle {cyc} : RF = {r.pred_rf:.0f}, LSTM = {r.pred_lstm:.0f} cycles "
           f"(écart {abs(r.pred_rf - r.pred_lstm):.0f}).")
    if ctx.explain_row_fn is not None:
        try:
            ex = ctx.explain_row_fn(eid, cyc).head(3)
            txt += "\nVariables qui influencent le plus la prédiction du Random Forest (SHAP) : " + ", ".join(
                f"{r_.feature} ({r_.shap:+.1f} cycles)" for r_ in ex.itertuples()) + "."
        except Exception as exc:  # ne jamais masquer : on l'indique
            txt += f"\n(Explication SHAP indisponible : {exc})"
    txt += "\nCes attributions décrivent le comportement du modèle, pas une cause physique démontrée."
    return txt


def _compare(ctx: Context) -> str:
    if (e := _need(ctx.comparison, "la comparaison des modèles")):
        return e
    c = ctx.comparison
    t = c.to_string(float_format=lambda v: f"{v:.2f}")
    st = ctx.comparison_stats.get("bootstrap_wilcoxon", {})
    extra = ""
    if st:
        extra = (f"\nSur {st['n_engines']} moteurs de test, le LSTM a un MAE plus faible sur {st['engines_where_lstm_better_MAE']} moteurs ; "
                 f"IC95 % bootstrap de l'écart de RMSE (RF − LSTM) : [{st['CI95'][0]:.1f} ; {st['CI95'][1]:.1f}].")
    return "Comparaison Random Forest / LSTM sur les mêmes moteurs de test :\n" + t + extra + \
           "\nLimites : budgets de réglage inégaux, 15 moteurs de test, pas de jeu de test officiel NASA."


def _sensors(ctx: Context) -> str:
    out = []
    if ctx.rf_importance is not None and len(ctx.rf_importance):
        out.append("Random Forest (|SHAP| moyen) : " + ", ".join(f"{k} ({v:.1f})" for k, v in ctx.rf_importance.head(5).items()))
    if ctx.lstm_importance is not None and not ctx.lstm_importance.empty:
        out.append("LSTM (hausse de RMSE par permutation) : " + ", ".join(f"{r.sensor} (+{r.rmse_increase:.1f})" for r in ctx.lstm_importance.head(5).itertuples()))
    if not out:
        return "Aucune importance de variables calculée : lancez scripts/phase12_xai_cache.py."
    return "\n".join(out) + "\nLes deux modèles ne classent pas les capteurs de la même façon ; ce n'est pas une preuve de causalité."


def _anomalies(ctx: Context) -> str:
    a = ctx.anomaly_summary.get("anomaly_fd001")
    if not a:
        return "Aucun résumé d'anomalies disponible : lancez scripts/phase7b_induction_anomaly.py."
    sh = a["anomaly_share_by_RUL_bin"]
    return ("Détection d'anomalies (Isolation Forest, non supervisée, FD001, moteurs de test) : "
            f"alerte soutenue sur {a['groups_with_sustained_alert']} moteurs, délai médian ≈ {a['lead_steps_before_end_median']:.0f} cycles avant la fin de vie. "
            f"Part d'observations en alerte : {', '.join(f'{k}: {v:.0%}' for k, v in sh.items())}. "
            "Une anomalie n'est pas une prédiction de panne ; il n'existe pas de labels d'anomalie pour la valider.")


def _interventions(ctx: Context) -> str:
    if ctx.interventions is None or ctx.interventions.empty:
        return "Aucune intervention enregistrée."
    c = ctx.interventions.status.value_counts().to_dict()
    return "Interventions : " + ", ".join(f"{k} = {v}" for k, v in c.items())


def _explain(ctx: Context) -> str:
    parts = [_compare(ctx)] if ctx.comparison is not None else []
    parts.append(_sensors(ctx))
    return "\n\n".join(parts)


def rule_based_answer(question: str, ctx: Context) -> str:
    q = question.lower()
    m = re.search(r"(?:moteur|engine)\s*(?:n°|no|#)?\s*(\d+)", q)
    if m and any(k in q for k in ("pourquoi", "why", "faible", "rul", "explique")):
        return _why_engine(ctx, int(m.group(1)))
    if any(k in q for k in ("priorit", "priority", "urgent", "inspecter")):
        return _priority(ctx)
    if any(k in q for k in ("compare", "comparaison", "random forest", "lstm", " rf")):
        return _compare(ctx)
    if any(k in q for k in ("capteur", "sensor", "importan", "variable")):
        return _sensors(ctx)
    if "anomal" in q:
        return _anomalies(ctx)
    if any(k in q for k in ("interven", "maintenance")):
        return _interventions(ctx)
    if any(k in q for k in ("explique", "résultat", "resultat", "modèle", "modele")):
        return _explain(ctx)
    return ("Je peux répondre à partir des résultats calculés sur : le moteur à traiter en priorité, le « pourquoi » d'une RUL faible "
            "(ex. « Pourquoi le moteur 15 présente-t-il une RUL faible ? »), la comparaison RF/LSTM, les capteurs importants, "
            "les anomalies et les interventions.")


def facts_json(ctx: Context) -> str:
    f = {"cutoff_cycle": ctx.cutoff_cycle, "thresholds": {"critical": ctx.critical, "warning": ctx.warning}}
    if ctx.snapshot is not None:
        f["fleet_snapshot_lowest_rul"] = ctx.snapshot[ctx.snapshot.state != "Failed"].sort_values("pred").head(10).round(1).to_dict("records")
        f["state_counts"] = ctx.snapshot.state.value_counts().to_dict()
    if ctx.comparison is not None:
        f["model_comparison"] = ctx.comparison.round(3).to_dict("index")
    f["comparison_stats"] = ctx.comparison_stats
    if ctx.rf_importance is not None:
        f["rf_shap_top"] = ctx.rf_importance.head(8).round(2).to_dict()
    if ctx.lstm_importance is not None:
        f["lstm_perm_top"] = ctx.lstm_importance.head(8).round(2).to_dict("records")
    f["anomaly_summary"] = ctx.anomaly_summary.get("anomaly_fd001")
    if ctx.interventions is not None:
        f["interventions"] = ctx.interventions.head(20).to_dict("records")
    return json.dumps(f, default=str)


SYSTEM_PROMPT = ("Tu es l'Industrial Maintenance Copilot. Réponds en français UNIQUEMENT à partir des FAITS JSON fournis. "
                 "N'invente aucune prédiction, mesure, seuil ou unité. Si l'information manque, dis-le. "
                 "Précise que les seuils sont expérimentaux et que les importances de variables ne prouvent pas une causalité.")


def llm_config() -> dict | None:
    """Priorité : API compatible OpenAI (LLM_API_URL + LLM_API_KEY) puis Ollama (OLLAMA_MODEL). None si rien n'est configuré."""
    if os.environ.get("LLM_API_URL") and os.environ.get("LLM_API_KEY"):
        return {"kind": "openai", "url": os.environ["LLM_API_URL"], "key": os.environ["LLM_API_KEY"], "model": os.environ.get("LLM_MODEL", "")}
    if os.environ.get("OLLAMA_MODEL"):
        return {"kind": "ollama", "url": os.environ.get("OLLAMA_HOST", "http://localhost:11434"), "model": os.environ["OLLAMA_MODEL"]}
    return None


def llm_answer(question: str, ctx: Context, cfg: dict, timeout: float = 60.0) -> str:
    import requests
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"FAITS:\n{facts_json(ctx)}\n\nQUESTION: {question}"}]
    if cfg["kind"] == "ollama":
        r = requests.post(cfg["url"].rstrip("/") + "/api/chat", json={"model": cfg["model"], "messages": msgs, "stream": False}, timeout=timeout)
        r.raise_for_status()
        return r.json()["message"]["content"]
    r = requests.post(cfg["url"], headers={"Authorization": f"Bearer {cfg['key']}"}, json={"model": cfg["model"], "messages": msgs}, timeout=timeout)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def answer(question: str, ctx: Context) -> tuple[str, str]:
    """Retourne (réponse, mode). En cas d'échec du LLM, bascule sur le mode sans LLM en le SIGNALANT."""
    cfg = llm_config()
    if cfg:
        try:
            return llm_answer(question, ctx, cfg), f"LLM ({cfg['kind']})"
        except Exception as exc:
            return rule_based_answer(question, ctx) + f"\n\n(Le LLM configuré est injoignable ou a échoué : {exc}. Réponse générée en mode sans LLM.)", "sans LLM (repli)"
    return rule_based_answer(question, ctx), "sans LLM"
