"""Recommandations de maintenance PRUDENTES, fondées sur les résultats disponibles."""
from __future__ import annotations


def recommend(rf_rul, lstm_rul, risk: str, anomaly_share: float | None = None, critical=30, warning=80) -> list[str]:
    r = []
    vals = [v for v in (rf_rul, lstm_rul) if v is not None]
    if not vals:
        return ["Aucune prédiction disponible : entraînez les modèles avant toute recommandation."]
    gap = abs(rf_rul - lstm_rul) if len(vals) == 2 else None
    if risk == "Critical":
        r.append(f"RUL prédite ≤ {critical} cycles (seuil expérimental) : planifier une inspection rapprochée par un ingénieur qualifié.")
    elif risk == "Degraded":
        r.append(f"RUL prédite entre {critical} et {warning} cycles (seuils expérimentaux) : programmer une inspection et renforcer la surveillance.")
    else:
        r.append(f"RUL prédite > {warning} cycles (seuil expérimental) : poursuite de la surveillance habituelle.")
    if gap is not None and gap > 20:
        r.append(f"Les deux modèles divergent de {gap:.0f} cycles : l'incertitude est élevée, ne pas se fier à un seul modèle.")
    if anomaly_share is not None and anomaly_share > 0.3:
        r.append(f"{anomaly_share:.0%} des observations récentes sont atypiques (détecteur non supervisé) : à vérifier, sans que cela prouve une panne imminente.")
    r.append("Ces estimations proviennent de modèles entraînés sur un jeu de données de référence (NASA C-MAPSS FD001) : elles aident la décision mais ne la remplacent pas.")
    return r
