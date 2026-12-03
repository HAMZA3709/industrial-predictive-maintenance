"""Rapport PDF (ReportLab) pour un moteur : données, RUL, comparaison RF/LSTM, anomalies, graphiques, explication, recommandations."""
from __future__ import annotations

import io
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _fig_bytes(fig) -> io.BytesIO:
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=130, bbox_inches="tight"); plt.close(fig); b.seek(0); return b


def _table(rows, col_widths=None):
    t = Table(rows, colWidths=col_widths, hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f2b46")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                           ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("GRID", (0, 0), (-1, -1), .4, colors.grey),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white])]))
    return t


def build_engine_report(engine_id: int, history: pd.DataFrame, current_cycle: int, thresholds: tuple[float, float],
                        risk: str, recommendations: list[str], comparison: pd.DataFrame | None,
                        anomalies: pd.DataFrame | None, explanation: str, dataset_label: str = "NASA C-MAPSS FD001") -> bytes:
    """history : colonnes cycle, RUL (réelle, si connue), pred_rf, pred_lstm pour CE moteur."""
    st = getSampleStyleSheet(); small = ParagraphStyle("s", parent=st["BodyText"], fontSize=8.5, leading=11)
    buf = io.BytesIO(); doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                                                title=f"Rapport moteur {engine_id}")
    cur = history[history.cycle == current_cycle]
    if cur.empty:
        raise ValueError(f"Cycle {current_cycle} absent de l'historique du moteur {engine_id}.")
    cur = cur.iloc[0]
    S = [Paragraph("Industrial Intelligence — Rapport de maintenance prédictive", st["Title"]),
         Paragraph(f"Généré le {datetime.now():%Y-%m-%d %H:%M}", small), Spacer(1, 8),
         Paragraph("1. Informations du moteur et données utilisées", st["Heading2"]),
         _table([["Moteur", str(engine_id)], ["Jeu de données", dataset_label], ["Cycles disponibles", str(int(history.cycle.max()))],
                 ["Cycle analysé", str(current_cycle)], ["Seuils (expérimentaux)", f"critique ≤ {thresholds[0]:.0f} ; avertissement ≤ {thresholds[1]:.0f} cycles"]], [5 * cm, 11 * cm]),
         Spacer(1, 8), Paragraph("2. RUL prédite et comparaison RF / LSTM", st["Heading2"]),
         _table([["Random Forest", "LSTM", "Écart", "Niveau de risque"],
                 [f"{cur.pred_rf:.1f}", f"{cur.pred_lstm:.1f}", f"{abs(cur.pred_rf - cur.pred_lstm):.1f}", risk]])]
    if comparison is not None and not comparison.empty:
        c = comparison[["MAE (vs plafonnée)", "RMSE (vs plafonnée)", "R² (vs plafonnée)"]].round(2).rename(columns=lambda x: x.replace("²", "2"))
        S += [Spacer(1, 6), Paragraph("Performances globales (moteurs de test, RUL plafonnée à 125) :", small),
              _table([["Modèle"] + list(c.columns)] + [[i] + [str(v) for v in r] for i, r in zip(c.index, c.values)])]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    if "RUL_capped" in history.columns: ax.plot(history.cycle, history.RUL_capped, "k--", lw=1, label="RUL réelle plafonnée (si connue)")
    ax.plot(history.cycle, history.pred_rf, color="#0891b2", lw=1.2, label="Random Forest"); ax.plot(history.cycle, history.pred_lstm, color="#7c3aed", lw=1.2, label="LSTM")
    ax.axvline(current_cycle, color="orange", lw=1); ax.axhline(thresholds[0], color="r", ls=":", lw=.8); ax.axhline(thresholds[1], color="orange", ls=":", lw=.8)
    ax.set(xlabel="cycle", ylabel="RUL (cycles)", title=f"Moteur {engine_id} : RUL prédite"); ax.legend(fontsize=7)
    S += [Spacer(1, 6), Image(_fig_bytes(fig), width=15.5 * cm, height=7 * cm)]
    S += [Paragraph("3. Anomalies", st["Heading2"])]
    if anomalies is not None and len(anomalies):
        S += [Paragraph(f"{len(anomalies)} observations atypiques jusqu'au cycle analysé (Isolation Forest non supervisé ; une anomalie n'est pas une prédiction de panne). "
                        f"Premier cycle atypique : {int(anomalies.cycle.min())}.", small)]
    else:
        S += [Paragraph("Aucune observation atypique détectée sur la période analysée, ou détecteur non exécuté.", small)]
    S += [Paragraph("4. Explication des résultats", st["Heading2"]), Paragraph(explanation.replace("\n", "<br/>"), small),
          Paragraph("5. Recommandations de maintenance (prudentes)", st["Heading2"])]
    S += [Paragraph("• " + r, small) for r in recommendations]
    S += [Spacer(1, 10), Paragraph("Document d'aide à la décision issu de modèles entraînés sur des données de référence ; il ne remplace pas l'expertise d'un ingénieur.", small)]
    doc.build(S)
    return buf.getvalue()
