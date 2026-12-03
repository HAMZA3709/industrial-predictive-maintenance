# Maintenance prédictive industrielle : estimation de la durée de vie restante (RUL) par Random Forest et LSTM

*Rapport académique du projet Industrial Predictive Maintenance. Tous les résultats chiffrés proviennent d'exécutions réelles (fichiers reports/generated/*.json du dépôt). Aucune référence bibliographique n'est citée : elles restent à ajouter par l'auteur.*

## 1. Introduction

Ce projet estime la durée de vie restante (RUL, Remaining Useful Life) de moteurs à partir de mesures de capteurs, compare un modèle à arbres (Random Forest) à un réseau récurrent (LSTM), et intègre ces modèles dans une plateforme interactive de surveillance, de simulation, d'explication et de planification de la maintenance.

**Problématique.** Un modèle séquentiel apporte-t-il un gain mesurable sur l'estimation de la RUL par rapport à un modèle à arbres, lorsque l'évaluation est menée sans fuite de données et avec une quantification honnête de l'incertitude ?

**Contributions.** (i) un pipeline reproductible sans fuite de données ; (ii) une comparaison Random Forest / LSTM avec intervalles de confiance par moteur ; (iii) un contrôle exploratoire sur le rôle du contexte temporel ; (iv) une étude complémentaire sur un second jeu de données aux propriétés très différentes ; (v) une plateforme Streamlit de 11 pages testée automatiquement.

## 2. Contexte industriel

Un arrêt non planifié d'un équipement tournant coûte de l'indisponibilité, de la sécurité et des réparations. La maintenance corrective (réparer après la panne) et préventive à intervalle fixe (remplacer selon le calendrier) sont soit coûteuses en arrêts, soit sources de remplacements prématurés. L'enjeu est de décider **quand** intervenir à partir de l'état réel de l'équipement. Dans ce projet, cet état est observé par des capteurs (températures, pressions, vitesses pour les turboréacteurs ; courants, tensions, vitesse et température pour le moteur à induction).

## 3. Maintenance prédictive

La maintenance prédictive estime l'évolution de l'état de santé d'un équipement pour planifier l'intervention avant la panne. Deux tâches sont distinguées dans ce travail :

- **le pronostic** : estimer la RUL (régression), traité par Random Forest et LSTM ;
- **la détection d'anomalies** : signaler des observations atypiques, traitée par Isolation Forest. Une anomalie n'est **pas** une prédiction de panne ; elle indique un écart par rapport à une phase de référence.

Une difficulté connue est la RUL non observable en exploitation : on ne dispose de sa valeur que sur des moteurs menés jusqu'à la panne (run-to-failure).

## 4. Présentation des datasets

Les deux fichiers ont été analysés séparément, sans supposer de colonnes, d'unités ni de labels communs. Ils ne sont **jamais fusionnés**.

| | train_FD001.txt (NASA C-MAPSS) | induction_OTG_motor.csv |
|---|---|---|
| Dimensions | 20 631 lignes × 26 colonnes | 11 500 lignes × 11 colonnes |
| Valeurs manquantes / doublons | 0 / 0 | 0 / 0 |
| Structure | 100 moteurs, cycles contigus de 1 à N | aucun identifiant ni temps ; 50 trajectoires de 230 pas **inférées** |
| Durée de vie | min 128, médiane 199, moyenne 206,3, max 362 cycles | 230 pas par trajectoire (inféré) |
| Label RUL | absent, calculé : max(cycle) − cycle | présent (RUL_hours), bruité, tronqué à 0 |
| Variables | 3 paramètres opérationnels, 21 capteurs anonymisés | tension du bus DC, fréquence, courants, tension de sortie, vitesse, température, charge, puissance, charge thermique |

**Point critique sur le moteur à induction.** Les trajectoires sont reconstruites à partir des 49 sauts positifs de RUL_hours (supérieurs à 1000), tous situés aux multiples de 230 lignes. C'est une inférence cohérente mais non confirmée par le fichier ; elle sert à séparer apprentissage et test par trajectoire afin d'éviter la fuite de données. La colonne Power est exactement égale à Output_Voltage × Output_Current (erreur relative maximale nulle) : elle est exclue des variables du modèle. La régularité des données (230 pas exacts, relation exacte) suggère des données générées par un modèle ; il s'agit d'une hypothèse, non d'un fait établi.

**Point critique sur FD001.** Seul le fichier d'entraînement est fourni, sans test_FD001 ni RUL_FD001. Le test est donc réalisé sur 15 moteurs mis de côté. Les métriques ne sont **pas comparables** aux chiffres du benchmark NASA officiel.

## 5. Analyse exploratoire

**FD001.** Six capteurs (sensor_1, 5, 10, 16, 18, 19) et op_setting_3 sont constants. sensor_6 ne prend que deux valeurs et n'a pas de tendance exploitable : il est écarté. Il reste **14 capteurs** informatifs. Les plus liés au cycle (corrélation de Spearman moyenne par moteur) sont sensor_11 (+0,81), sensor_12 (−0,78), sensor_4 (+0,77), sensor_7 (−0,75), sensor_15 (+0,71) et sensor_20 (−0,70). Graphiquement, la dégradation n'est nettement visible que sur les ~100 derniers cycles, ce qui motive l'étude du plafonnement de la RUL. Les noms physiques des capteurs (par exemple T24, T30, T50) proviennent de la documentation C-MAPSS et non du fichier.

![Figure 1 : FD001 : distribution de la durée de vie des 100 moteurs (histogramme et boîte à moustaches).](figures/fd001_life_distribution.png)

![Figure 2 : FD001 : les six capteurs à plus forte tendance, pour 5 moteurs, tracés en fonction de la RUL (axe inversé).](figures/fd001_sensor_trends.png)

![Figure 3 : FD001 : matrice de corrélation (Pearson) des capteurs non constants et de la RUL.](figures/fd001_correlation.png)

![Figure 4 : FD001 : distribution des 15 capteurs non constants (sensor_6, écarté ensuite, y figure).](figures/fd001_sensor_distributions.png)


**Moteur à induction.** Les corrélations globales avec RUL_hours sont fortes (Speed 0,925 ; Temperature −0,890 ; Frequency 0,890), mais elles sont dominées par la dérive commune au sein de chaque trajectoire, et Speed et Frequency sont elles-mêmes corrélées à 0,89 : ces corrélations ne doivent pas être lues comme des causes. La RUL est tronquée à 0 pour 15,1 % des lignes et n'est décroissante que pour environ 74 % des pas : l'étiquette est bruitée (écart-type résiduel autour d'une moyenne glissante ≈ 101 heures).

![Figure 5 : Moteur à induction : cinq trajectoires (identifiants inférés) pour RUL_hours et cinq variables.](figures/induction_trajectories.png)

![Figure 6 : Moteur à induction : corrélation globale (incluant l'effet entre trajectoires) et distribution de RUL_hours (le pic à 0 correspond à la troncature).](figures/induction_correlation_rul.png)


## 6. Prétraitement

- **Séparation par groupe** : FD001, 70/15/15 moteurs (graine 42) ; induction, 34/8/8 trajectoires. Aucun chevauchement (vérifié automatiquement).
- **Normalisation** : MinMaxScaler ajusté **uniquement sur le train** ; les jeux de validation et de test peuvent donc sortir de [0, 1], ce qui est attendu.
- **Séquences** : fenêtres glissantes causales par moteur (30, 40 ou 50 cycles) ; une fenêtre ne contient que le passé et ne chevauche jamais deux moteurs. Les premiers cycles (inférieurs à la taille de fenêtre) sont complétés en répétant la première mesure.
- **Features pour le Random Forest** : moyenne et écart-type glissants sur 10 cycles par capteur, calculés de manière causale (modifier le futur ne change pas le passé : test automatique).
- **RUL** : RUL = max(cycle du moteur) − cycle courant. Exemple vérifié : moteur de 192 cycles, cycle 100, RUL = 92.

Le plafonnement à 125 cycles place 39,4 % des lignes de FD001 au plafond ; la RUL moyenne passe de 107,8 (sans plafond) à 86,8 (plafonnée).

![Figure 7 : FD001 : distribution de la RUL sans plafond et plafonnée à 125, et exemples de trajectoires.](figures/fd001_rul_distribution.png)


## 7. Modèle Random Forest

**Protocole fixé avant les résultats** : (1) ablation sur la validation ; (2) règle de décision : plus faible RMSE de validation contre la RUL plafonnée à 125 (prédictions écrêtées à 125 pour toutes les configurations afin de comparer sur la même cible) ; (3) réglage par RandomizedSearchCV avec GroupKFold par moteur (10 itérations, 4 plis) sur le train seul ; (4) évaluation unique sur le test.

Configuration retenue : cible plafonnée à 125, 42 variables (14 capteurs bruts + 28 variables glissantes). Hyperparamètres : n_estimators = 300, max_depth = 12, min_samples_split = 20, min_samples_leaf = 2, max_features = sqrt. RMSE en validation croisée sur le train : 19,0. Temps de réglage : 1030 s ; ajustement final : 12,4 s ; prédiction : 0,023 ms par ligne. Le modèle est sauvegardé au format Joblib.

![Figure 8 : Random Forest : importance des variables par impureté (20 premières). À distinguer des valeurs SHAP du paragraphe 13.2.](figures/rf_feature_importance.png)

![Figure 9 : Random Forest (test) : RUL réelle contre prédite, et trajectoires de trois moteurs.](figures/rf_actual_vs_predicted.png)

![Figure 10 : Random Forest (test) : distribution des erreurs, résidus selon la RUL réelle et MAE par tranche de RUL.](figures/rf_error_analysis.png)


## 8. Modèle LSTM

Architecture de référence du cahier des charges : LSTM(64, séquence) → Dropout(0,2) → LSTM(32) → Dropout(0,2) → Dense(16, ReLU) → Dense(1, linéaire). Optimiseur Adam, perte MSE, métrique MAE, EarlyStopping (patience 8, restauration des meilleurs poids), ReduceLROnPlateau, ModelCheckpoint. La cible est normalisée (division par 125 pour la RUL plafonnée). L'entraînement est déterministe (graine 42) : deux exécutions ont donné les mêmes valeurs. Le meilleur modèle est sauvegardé au format Keras.

## 9. Expérimentations

### 9.1 Random Forest : ablation (validation)

| Configuration | RMSE vs RUL plafonnée | MAE vs RUL plafonnée | RMSE vs RUL réelle |
|---|---|---|---|
| A. Cible non plafonnée, capteurs bruts | 20,36 | 12,33 | 35,31 |
| B. Cible plafonnée, capteurs bruts | 17,53 | 13,11 | 42,64 |
| C. Cible plafonnée, + variables glissantes | **17,10** | 12,57 | 42,09 |

Le plafonnement réduit le RMSE (les grosses erreurs) mais pas le MAE ; contre la RUL réelle non plafonnée, un modèle plafonné est logiquement moins bon puisqu'il ne peut pas prédire au-delà de 125.

### 9.2 LSTM : configurations (validation)

| Configuration | RMSE val. (vs plafonnée) | MAE val. | Époques | Temps (s) |
|---|---|---|---|---|
| Fenêtre 30 (64/32) | 13,72 | 10,75 | 24 | 123 |
| Fenêtre 40 (64/32) | 12,52 | 10,01 | 19 | 105 |
| Fenêtre 50 (64/32) | 12,10 | 9,57 | 19 | 184 |
| Fenêtre 50, plus large (128/64) | **11,20** | **7,93** | 14 | 289 |
| Fenêtre 50, cible non plafonnée (64/32) | 13,71 | 8,53 | 12 | 115 |

Plus la fenêtre est longue, meilleure est la validation. La variante non plafonnée est meilleure contre la RUL réelle (RMSE 26,96 contre 38,72 pour la variante large plafonnée) mais moins bonne contre la RUL plafonnée : l'arbitrage dépend de l'usage.

![Figure 11 : LSTM : courbes d'apprentissage (perte d'entraînement et de validation, échelle logarithmique) des cinq configurations.](figures/lstm_learning_curves.png)

![Figure 12 : LSTM (test) : RUL réelle contre prédite, et trajectoires de trois moteurs.](figures/lstm_actual_vs_predicted.png)


## 10. Comparaison des performances

Évaluation sur les **mêmes** 2 834 lignes de test (15 moteurs jamais vus), contre la RUL plafonnée à 125 :

| Modèle | MAE | RMSE | R² | Ajustement final (s) | Prédiction (ms/ligne) |
|---|---|---|---|---|---|
| Random Forest | 12,78 | 18,64 | 0,801 | 12,4 (+1030 de réglage) | 0,023 |
| LSTM (fenêtre 50, 128/64) | **7,36** | **11,22** | **0,928** | 288,8 | 0,461 |

Contre la RUL réelle non plafonnée : Random Forest MAE 25,17 / RMSE 34,59 / R² 0,636 ; LSTM MAE 19,69 / RMSE 29,52 / R² 0,735. La validation (RMSE 11,20) et le test (11,22) du LSTM sont cohérents, ce qui ne suggère pas de surapprentissage de la sélection.

**Incertitude.** Bootstrap par moteur (2 000 rééchantillonnages) : l'écart de RMSE (RF − LSTM) vaut en moyenne 7,3 cycles, IC à 95 % [3,6 ; 10,9], qui exclut 0. Le LSTM a un MAE plus faible sur **13 moteurs sur 15** ; test de Wilcoxon apparié sur le MAE par moteur : p = 0,002.

**Erreur par tranche de RUL réelle plafonnée (MAE, RF / LSTM).**

| Tranche | RF | LSTM |
|---|---|---|
| 0–25 | 6,03 | 1,82 |
| 25–50 | 17,14 | 4,80 |
| 50–75 | 24,13 | 12,28 |
| 75–100 | 17,23 | 16,13 |
| 100–125 | 9,04 | 5,83 |

L'avantage du LSTM est marqué près de la panne et presque nul entre 75 et 100 cycles. Les erreurs sont asymétriques : les surestimations de plus de 20 cycles (prédiction trop tardive, la plus risquée en maintenance) représentent 15,7 % des prédictions du Random Forest et 7,8 % de celles du LSTM.

![Figure 13 : Comparaison Random Forest et LSTM sur le jeu de test : RUL réelle contre prédite, distribution des erreurs et MAE par tranche de RUL.](figures/model_comparison.png)

![Figure 14 : MAE de chaque modèle pour chacun des 15 moteurs de test.](figures/model_comparison_per_engine.png)


**Contrôle exploratoire post hoc.** Pour tester si l'avantage vient du contexte temporel, le Random Forest a été réévalué avec des moyennes et écarts-types glissants sur 10, 30 et 50 cycles, à hyperparamètres identiques et sans nouveau réglage. RMSE test : 18,64 (10 cycles), 17,85 (30 cycles), **14,90 (50 cycles)**. Une partie de l'avantage du LSTM s'explique donc par la longueur du contexte, mais l'écart ne disparaît pas (11,22). Ce contrôle a été évalué sur le test après coup : il éclaire l'interprétation sans modifier le modèle officiel.

**Interprétation prudente.** Le LSTM exploite l'ensemble de la fenêtre de 50 cycles et produit des trajectoires de RUL lisses ; le Random Forest ne voit que des statistiques sur 10 cycles et réagit au bruit de mesure. Ces explications sont des hypothèses cohérentes avec les résultats et le contrôle, non des preuves.

## 11. Architecture de la plateforme

Architecture modulaire : src/data (chargeurs validés, prétraitement), src/features (RUL, features causales), src/models (Random Forest, LSTM, Isolation Forest), src/evaluation, src/explainability, src/simulation, src/database (SQLite), src/services (inférence, recommandations), src/assistant, src/reports (PDF), app (Home.py, 10 pages, composants), scripts (entraînement et diagnostics), notebooks (7) et tests.

La base SQLite contient six tables (engines, predictions, anomalies, sensor_history, maintenance_interventions, simulation_history) ; tous les accès passent par un module unique pour permettre une migration vers PostgreSQL. Les historiques sont conservés après redémarrage (test automatique). **Limite : les tables engines et sensor_history sont créées mais ne sont pas alimentées par l'application.**

## 12. Développement Streamlit

La plateforme INDUSTRIAL INTELLIGENCE comprend 11 pages : Executive Dashboard, Data Explorer, RUL Prediction Center, Sensor Monitoring Center, Sensor Simulation Lab, Anomaly Detection Center, Explainable AI, Digital Twin, Maintenance Planner, Industrial Maintenance Copilot et Reports & Export. Thème sombre industriel, état de session partagé, graphiques Plotly interactifs.

Principes de rigueur appliqués : les indicateurs sont calculés à partir des prédictions réelles ; le tableau de bord est présenté comme un **rejeu** d'historiques run-to-failure (pas du temps réel) ; les moteurs d'entraînement et de validation sont signalés comme prédictions « en échantillon » ; les seuils de risque (30 et 80 cycles par défaut) sont **expérimentaux** et configurables ; les scénarios inapplicables (vibrations anormales, absentes des deux jeux de données) sont désactivés avec explication ; les valeurs simulées hors de la plage d'entraînement déclenchent un avertissement.

**Vérification.** La suite comprend 49 tests automatiques : chargement, RUL, séparation, absence de fuite, séquences, métriques, simulateur, détection d'anomalies, base de données, assistant, génération de PDF, exécution réelle de chacune des 11 pages et flux utilisateur (création, mise à jour et suppression confirmée d'une intervention ; génération d'un PDF ; fichier importé invalide). Les 7 notebooks ont été exécutés et recalculent les métriques depuis les prédictions sauvegardées en retrouvant les valeurs enregistrées. Le serveur Streamlit a été lancé et répond. Le chemin de prédiction de l'application reproduit exactement les métriques de test des expériences (RMSE 18,64 et 11,22).

**Incidents rencontrés et corrigés** : un processus d'entraînement arrière-plan interrompu silencieusement (relancé et reproduit à l'identique) ; un R² affiché à 0,0 au dernier cycle alors qu'il est indéfini (la variance de la RUL réelle y est nulle) ; un symbole manquant dans l'en-tête du PDF ; une erreur d'import dans un notebook.

## 13. Résultats

### 13.1 Simulation de capteurs

Sur le moteur 3 du jeu de test au cycle 120 (RUL de base prédite : RF 82, LSTM 78), le scénario normal donne un écart nul. La dégradation progressive (sévérité 0,5) ramène les prédictions à 44 (RF) et 34 (LSTM) ; la condition critique à 22 (RF) et 15 (LSTM) ; une hausse de température de 3 écarts-types à 67 (RF) et 59 (LSTM). Les deux modèles réagissent dans le même sens et de façon monotone à la sévérité. Ce sont des perturbations d'un historique réel, pas des mesures.

### 13.2 Explicabilité

Pour le Random Forest, SHAP (TreeExplainer ; l'additivité base + somme des contributions = prédiction est vérifiée à 4×10⁻¹³ près) classe en tête sensor_4 (|SHAP| moyen 4,4 cycles), sensor_11 (3,8), sensor_9 (3,1), sensor_15 (3,0) et sensor_3 (2,8), sous forme de moyennes glissantes. Pour le LSTM, la permutation d'un capteur sur le jeu de test augmente le RMSE de base (11,24) de 3,3 (sensor_12), 3,1 (sensor_9), 3,1 (sensor_14), 2,3 (sensor_7) et 1,9 (sensor_4). **Les deux modèles ne classent pas les capteurs de la même façon.** Ces attributions décrivent le comportement des modèles et ne prouvent aucune causalité physique.

### 13.3 Détection d'anomalies

L'Isolation Forest est ajusté sur une phase supposée saine des moteurs d'entraînement (RUL supérieure à 125 pour FD001 ; 90 premiers pas pour l'induction). Aucun label d'anomalie n'existe : aucune précision ni rappel n'est calculable. Sur les moteurs de test de FD001, le score d'anomalie est corrélé à la RUL (Spearman 0,69) ; une alerte soutenue (3 observations consécutives) apparaît sur 15 moteurs sur 15, avec un délai médian d'environ 48 cycles avant la fin de vie ; la part d'observations en alerte est de 99,7 % pour une RUL inférieure à 25, mais de 0,9 % pour une RUL supérieure à 150. Sur l'induction : corrélation 0,86, alerte sur 8 trajectoires sur 8, délai médian de 102 pas. Ce résultat est en partie attendu par construction, puisque la référence est le début de vie : il montre que le détecteur capte une dérive, pas qu'il prévient une panne.

![Figure 15 : FD001 : score d'anomalie de moteurs de test (sous la ligne orange = alerte) et part d'observations en alerte par tranche de RUL.](figures/anomaly_fd001.png)

![Figure 16 : Moteur à induction : score d'anomalie de trajectoires de test et part d'observations en alerte par tranche de RUL.](figures/anomaly_induction.png)


### 13.4 Étude complémentaire : moteur à induction

| Modèle (test, 8 trajectoires) | MAE (h) | RMSE (h) | R² |
|---|---|---|---|
| Random Forest (capteurs) | 1050 | 1505 | 0,947 |
| Random Forest (position temporelle step seule) | **758** | **1094** | **0,972** |
| Baseline moyenne | 5823 | 6523 | 0,000 |

Un modèle qui ne connaît que la position temporelle inférée fait **mieux** que celui qui reçoit les capteurs : sur ces données, les capteurs n'apportent rien de démontrable au-delà de l'avancement dans la trajectoire. Par ailleurs, la position n'est pas connue en exploitation. Ces résultats ne valident donc pas une prédiction de RUL à partir des capteurs pour ce moteur ; avec des trajectoires inférées et une étiquette d'origine non documentée, ils doivent rester un résultat exploratoire. Aucun LSTM n'a été entraîné sur ce jeu de données.

![Figure 17 : Moteur à induction (test) : RUL_hours réelle contre prédite par le Random Forest, et trajectoires de test.](figures/induction_rf_results.png)


## 14. Limites et perspectives

**Limites.**

1. Un seul découpage et 15 moteurs de test : l'incertitude est réelle, même si l'écart est statistiquement net. Pas de benchmark officiel NASA ; le score NASA agrégé sur toutes les lignes n'est pas le score PHM08.
2. Budgets de réglage inégaux (10 itérations × 4 plis pour le Random Forest ; 5 configurations pour le LSTM).
3. L'évaluation « au dernier cycle » est dégénérée dans un protocole run-to-failure (RUL réelle toujours égale à 0) ; elle n'informe que sur l'erreur au moment de la panne.
4. Moteur à induction : trajectoires inférées, étiquette non documentée, données probablement synthétiques (hypothèse) ; pas de LSTM entraîné sur ce jeu.
5. L'Isolation Forest suppose saine la phase de début de vie ; une alerte n'est pas une prédiction de panne.
6. Seuils de risque expérimentaux ; recommandations de maintenance volontairement prudentes.
7. Le mode LLM de l'assistant (Ollama ou API, optionnel) n'a été testé qu'avec des appels simulés, faute d'accès réseau ; le mode sans LLM, qui répond uniquement à partir des résultats calculés, est le mode vérifié.
8. L'interface a été validée par exécution automatisée et lancement du serveur ; aucun test visuel en navigateur ni capture d'écran n'a pu être réalisé dans l'environnement de développement.
9. Les tables engines et sensor_history de la base ne sont pas alimentées par l'application.

**Perspectives.** Validation croisée répétée par moteurs ; protocole officiel (test_FD001 et RUL_FD001) et sous-ensembles FD002 à FD004 ; réglage à budget égal ; quantification de l'incertitude des prédictions (quantiles, ensembles) ; étude de la sensibilité de l'alerte précoce ; LSTM sur le moteur à induction ; données réelles étiquetées de moteurs à induction ; migration vers PostgreSQL.

## 15. Conclusion

Sur le jeu FD001, avec une séparation par moteur et sans fuite de données, le LSTM estime la RUL plus précisément que le Random Forest (RMSE 11,2 contre 18,6 sur la RUL plafonnée ; meilleur sur 13 moteurs sur 15 ; IC à 95 % de l'écart [3,6 ; 10,9]). Le contrôle post hoc montre qu'une partie de cet avantage tient à la longueur du contexte temporel, puisque le Random Forest passe à 14,9 avec une fenêtre de 50 cycles. Le LSTM coûte davantage en ajustement (289 s contre 12 s) et en prédiction (0,46 contre 0,023 ms par ligne), ce qui reste négligeable à l'échelle d'une flotte. Les modèles sont intégrés dans une plateforme testée qui expose prédictions, surveillance, simulation, anomalies, explications, planification, assistant et rapports, en séparant explicitement données réelles, simulations et hypothèses. Les résultats doivent être lus avec leurs limites : peu de moteurs de test, protocole non officiel, et un second jeu de données dont la structure inférée et l'étiquette non documentée n'autorisent qu'une conclusion exploratoire.
