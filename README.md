# Industrial Predictive Maintenance — RUL Estimation with Random Forest and LSTM

**Maintenance prédictive industrielle : estimation de la durée de vie restante (RUL) des moteurs à partir des données de capteurs, avec comparaison entre Random Forest et LSTM.**

Projet académique d'IA : un pipeline Data Science / Machine Learning / Deep Learning reproductible, prolongé par une plateforme Streamlit (**INDUSTRIAL INTELLIGENCE — Predictive Maintenance System**) de 11 pages.

> Tous les chiffres de ce document proviennent d'exécutions réelles (fichiers `reports/generated/*.json`). Rien n'est simulé ni inventé.

## 1. Objectifs et problématique
Estimer combien de cycles de fonctionnement il reste à un moteur avant la panne (RUL), comparer un modèle à arbres (Random Forest) à un réseau récurrent (LSTM), et fournir aux ingénieurs un outil de surveillance, de simulation, d'explication et de planification.
**Problématique :** un modèle séquentiel apporte-t-il un gain mesurable sur la RUL par rapport à un modèle à arbres, sans fuite de données et avec une évaluation honnête de l'incertitude ?

## 2. Datasets (analysés séparément, jamais fusionnés)
| | `train_FD001.txt` (NASA C-MAPSS) | `induction_OTG_motor.csv` |
|---|---|---|
| Taille | 20 631 × 26, 100 moteurs, 128–362 cycles | 11 500 × 11 |
| Identifiant / temps | `engine_id`, `cycle` | **aucun** : 50 trajectoires de 230 pas **inférées** (sauts de `RUL_hours`) |
| Label RUL | absent → calculé (`max(cycle) − cycle`) | présent (`RUL_hours`), bruité, tronqué à 0 (15 % des lignes) |
| Capteurs | 21 anonymisés dont 6 constants + `sensor_6` écartés → **14 utilisés** | tension DC, fréquence, courants, tension, vitesse, température, indices dérivés |
| Rôle | **étude principale** (RF vs LSTM) | étude **complémentaire** (RF, Isolation Forest) |

Les noms physiques des capteurs FD001 (T24, T30…) viennent de la documentation C-MAPSS, **pas du fichier**. Pas de jeu de test officiel NASA fourni : le test se fait sur 15 moteurs mis de côté.

## 3. Méthodologie
- **Anti-fuite** : séparation **par moteur** (70/15/15, graine 42) ; scalers ajustés sur le train uniquement ; `GroupKFold` par moteur ; fenêtres LSTM causales (jamais à cheval sur deux moteurs) ; features glissantes causales. Tests automatiques associés.
- **RUL** : sans plafond vs plafonnée à 125 (39 % des lignes au plafond).
- **Random Forest** : ablation sur la validation, `RandomizedSearchCV` + `GroupKFold`, modèle sauvegardé (`models/random_forest_best.joblib`).
- **LSTM** : LSTM(64)→Dropout→LSTM(32)→Dropout→Dense(16)→Dense(1), Adam, MSE, EarlyStopping, ReduceLROnPlateau, ModelCheckpoint ; fenêtres 30/40/50 + variantes (`models/lstm_best.keras`).
- **Règle de sélection fixée avant les résultats** : RMSE de validation contre la RUL plafonnée. Le test n'est évalué qu'une fois.
- **Anomalies** : Isolation Forest non supervisé (aucun label d'anomalie n'existe). **XAI** : SHAP (RF), permutation/occlusion (LSTM).

## 4. Résultats (15 moteurs de test, 2 834 lignes, RUL plafonnée à 125)
| Modèle | MAE | RMSE | R² | Fit final (s) | Prédiction (ms/ligne) |
|---|---|---|---|---|---|
| Random Forest | 12,78 | 18,64 | 0,801 | 12,4 (+1030 s de réglage) | 0,023 |
| LSTM (fenêtre 50, 128/64) | **7,36** | **11,22** | **0,928** | 288,8 | 0,461 |

- Écart de RMSE (RF − LSTM) : IC95 % bootstrap par moteur **[3,6 ; 10,9]** ; LSTM meilleur (MAE) sur **13/15** moteurs ; Wilcoxon p = 0,002.
- **Contrôle exploratoire post hoc** : le RF avec une fenêtre glissante de 50 cycles passe à RMSE 14,90 (vs 18,64) : **une partie de l'avantage du LSTM vient du contexte temporel plus long**, mais l'écart ne disparaît pas.
- **Plafonnement** : réduit le RMSE (validation 17,5 vs 20,4) mais pas le MAE du RF (13,1 vs 12,3). Contre la RUL réelle non plafonnée, un modèle plafonné ne peut pas dépasser 125.
- **Induction** : un RF recevant seulement `step` (R² 0,972) fait **mieux** que celui recevant les capteurs (R² 0,947) : les capteurs n'apportent rien de démontrable au-delà de la position temporelle inférée.
- **Anomalies** : FD001, alerte soutenue sur 15/15 moteurs de test, délai médian ≈ 48 cycles avant la fin de vie ; 0,9 % d'alertes quand RUL > 150.

Figures : `reports/figures/` (comparaison, erreurs, apprentissage LSTM, importances, anomalies).

## 5. Limites (à lire)
1. Un seul découpage, **15 moteurs de test** : incertitude réelle même si l'écart est significatif ; pas de benchmark NASA officiel (métriques non comparables à la littérature ; le score NASA agrégé sur toutes les lignes n'est pas le score PHM08).
2. **Budgets de réglage inégaux** (RF : 10 itérations × 4 plis ; LSTM : 5 configurations).
3. À fenêtre de test égale, **les erreurs sont asymétriques** : le RF surestime la RUL (prédiction tardive, plus risquée) dans 15,7 % des cas de plus de 20 cycles, le LSTM dans 7,8 %.
4. Induction : trajectoires **inférées**, étiquette d'origine non documentée, données probablement synthétiques (hypothèse).
5. Le détecteur d'anomalies suppose saine la phase de début de vie ; l'alerte n'est pas une prédiction de panne.
6. Seuils de risque (30/80 cycles) **expérimentaux**, configurables. Le « tableau de bord » rejoue des historiques : ce n'est pas du temps réel.
7. Mode LLM (Ollama / API) testé avec des appels **simulés** uniquement (pas de réseau dans l'environnement de développement) ; le mode sans LLM est le mode vérifié.
8. L'interface a été testée par exécution automatisée (Streamlit `AppTest`) et lancement du serveur ; **pas de test visuel dans un navigateur** ni de captures d'écran de l'application.

## 6. Installation et exécution
```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.11+ (développé sous 3.12.3, CPU uniquement)
pip install -r requirements.txt
python main.py check          # vérifie données et modèles
python main.py train          # rejoue toute la chaîne (long : le LSTM et le réglage RF prennent plusieurs minutes sur 1 CPU)
streamlit run app/Home.py     # ou : python main.py app
python main.py test           # 49 tests
```
Entraînements séparés : `scripts/phase5_random_forest.py`, `scripts/phase6_lstm.py`, puis `phase7_comparison.py`, `phase7b_induction_anomaly.py`, `train_induction_rf.py`, `phase12_xai_cache.py`. Rapport académique : `reports/rapport_academique.docx` (Word, 17 figures) généré depuis `reports/rapport_academique.md` par `scripts/build_report.py`. Notebooks : `python scripts/build_notebooks.py` (régénère et exécute les 7 notebooks).

**Assistant LLM (optionnel)** : copier `.env.example` ou `.streamlit/secrets.toml.example` ; sans configuration, l'assistant répond en mode sans LLM à partir des résultats calculés. Ne jamais committer de clé.

## 7. Architecture
```
src/data (loaders, preprocessing) · src/features (rul, engineering) · src/models (random_forest, lstm, anomaly_detection)
src/evaluation · src/explainability · src/simulation · src/database (SQLite) · src/services · src/assistant · src/reports
app/Home.py (Executive Dashboard) + app/pages/1..10 · app/components · scripts/ · notebooks/ · tests/ · models/ · reports/
```
Pages : Executive Dashboard, Data Explorer, RUL Prediction, Sensor Monitoring, Sensor Simulation, Anomaly Detection, Explainable AI, Digital Twin (prototype schématique), Maintenance Planner (SQLite), AI Assistant, Reports (CSV + PDF).
SQLite (`data/app.db`) : engines, predictions, anomalies, sensor_history, maintenance_interventions, simulation_history ; accès centralisé dans `db_manager.py` pour migrer vers PostgreSQL.

## 8. Perspectives
Validation croisée par moteurs répétée ; évaluation sur le protocole officiel (`test_FD001`/`RUL_FD001`) ; autres sous-ensembles C-MAPSS (FD002–FD004) ; réglage à budget égal ; incertitude des prédictions (quantiles, ensembles) ; sensibilité de l'alerte précoce ; données réelles étiquetées du moteur à induction ; migration PostgreSQL.
