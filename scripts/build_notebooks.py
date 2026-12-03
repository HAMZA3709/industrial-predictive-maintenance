"""Génère et EXÉCUTE les 7 notebooks. L'entraînement lourd reste dans scripts/ ; les notebooks chargent les
artefacts réels, recalculent les métriques depuis les prédictions sauvegardées et affichent les figures."""
import sys
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
HEAD = """import sys, json, warnings; from pathlib import Path
warnings.filterwarnings('ignore')
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd(); sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from src.services import inference as I
from IPython.display import Image, display
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 40)
FIG, GEN, PROC = ROOT/'reports/figures', ROOT/'reports/generated', ROOT/'data/processed'
show = lambda name: display(Image(filename=str(FIG/name)))
J = lambda n: json.loads((GEN/n).read_text())"""

NB = {}
NB["01_data_understanding"] = [
("md", "# 01 — Data Understanding\nInspection réelle des deux fichiers, sans hypothèse sur leurs colonnes."),
("code", """from src.data.loaders import load_fd001, load_induction
fd = load_fd001(ROOT/'data/raw/train_FD001.txt'); ind = load_induction(ROOT/'data/raw/induction_OTG_motor.csv')
print('FD001     :', fd.shape, '| NaN', int(fd.isna().sum().sum()), '| doublons', int(fd.duplicated().sum()), '| moteurs', fd.engine_id.nunique())
print('Induction :', ind.shape, '| NaN', int(ind.isna().sum().sum()))
life = fd.groupby('engine_id').cycle.max(); display(life.describe().round(1).to_frame('durée de vie (cycles)').T)"""),
("md", "## FD001 : colonnes constantes et capteurs informatifs"),
("code", """const = [c for c in fd.columns[2:] if fd[c].nunique()==1]; print('constantes :', const)
display(fd.describe().T[['mean','std','min','max']].assign(n_unique=fd.nunique()).round(4))"""),
("md", "## Induction : structure en trajectoires (identifiants INFÉRÉS)\nLe fichier n'a ni identifiant ni temps ; les trajectoires sont reconstruites à partir des sauts positifs de `RUL_hours`."),
("code", """g = ind.groupby('trajectory_id').size(); print('trajectoires inférées :', g.size, '| longueurs :', sorted(g.unique()))
assert g.size == 50 and set(g) == {230}
d = ind.RUL_hours.diff().dropna(); print('RUL : pas décroissants %.1f%% | valeurs à 0 : %.1f%%' % (100*(d<=0).mean(), 100*(ind.RUL_hours==0).mean()))
print('Power == Voltage x Current ? max err relative =', float(((ind.Power-ind.Output_Voltage*ind.Output_Current).abs()/ind.Power).max()))
display(ind.drop(columns=['trajectory_id','step']).describe().T[['mean','std','min','max']].round(3))"""),
]
NB["02_eda"] = [
("md", "# 02 — Analyse exploratoire\nLes figures sont produites par `scripts/phase2_4_eda_rul.py` ; les chiffres ci-dessous sont recalculés."),
("code", """ref = I.load_fd001_ref(); S = [c for c in ref.columns if c.startswith('sensor_') and ref[c].nunique()>2]
trend = pd.Series({s: np.mean([g[s].corr(g.cycle, method='spearman') for _,g in ref.groupby('engine_id')]) for s in S}).sort_values(key=abs, ascending=False)
print('Tendance (Spearman vs cycle, moyenne par moteur) :'); display(trend.round(3).to_frame('rho').T)"""),
("code", "show('fd001_life_distribution.png'); show('fd001_sensor_trends.png')"),
("code", "show('fd001_correlation.png'); show('fd001_sensor_distributions.png')"),
("md", "## Induction\nCorrélations globales **trompeuses** : dominées par la dérive commune au sein de chaque trajectoire."),
("code", "show('induction_trajectories.png'); show('induction_correlation_rul.png'); display(pd.Series(J('eda_summary.json')['induction_corr_intra_traj_with_RUL']).to_frame('corr intra-trajectoire avec RUL').T)"),
]
NB["03_preprocessing"] = [
("md", "# 03 — Prétraitement sans fuite de données"),
("code", """from src.data.preprocessing import load_splits, make_sequences, apply_scaler, fit_scaler
import joblib
cfg = json.loads((PROC/'preprocessing_config.json').read_text()); sp = load_splits(PROC/'fd001_splits.json')
print({k: len(v) for k,v in sp.items()}); a,b,c = map(set,(sp['train'],sp['val'],sp['test'])); assert not(a&b or a&c or b&c); print('séparation par moteur : aucun chevauchement')
print('capteurs retenus :', cfg['fd001']['sensors']); print('écartés :', cfg['fd001']['dropped_constant'])"""),
("code", """ref = I.load_fd001_ref(); S = cfg['fd001']['sensors']; sc = joblib.load(PROC/'fd001_scaler.joblib')
tr = ref[ref.split=='train']; te = ref[ref.split=='test']
sc14 = fit_scaler(tr, S)
print('train normalisé : min %.3f max %.3f' % (apply_scaler(tr, sc14, S)[S].min().min(), apply_scaler(tr, sc14, S)[S].max().max()))
print('test  normalisé : min %.3f max %.3f  (peut sortir de [0,1] : le scaler n\\'a PAS vu le test)' % (apply_scaler(te, sc14, S)[S].min().min(), apply_scaler(te, sc14, S)[S].max().max()))"""),
("code", """for w in (30, 40, 50):
    X, y, ids = make_sequences(apply_scaler(tr.assign(_y=tr.RUL_capped), sc14, S), S, '_y', w)
    print(f'fenêtre {w}: X{X.shape}  y{y.shape}  moteurs distincts {len(set(ids))}')"""),
]
NB["04_rul_calculation"] = [
("md", "# 04 — Calcul de la RUL et plafonnement\n`RUL = max(cycle du moteur) − cycle courant`."),
("code", """from src.features.rul import compute_rul, add_rul_columns
d = add_rul_columns(I.load_fd001_ref().drop(columns=['RUL','RUL_capped']))
e1 = d[d.engine_id==1]; print('moteur 1 : max cycle =', e1.cycle.max(), '| cycle 100 -> RUL =', e1[e1.cycle==100].RUL.iloc[0])
display(pd.DataFrame({'sans plafond': d.RUL.describe(), 'plafonnée 125': d.RUL_capped.describe()}).round(2))
print('part des lignes au plafond : %.1f%%' % (100*(d.RUL>=125).mean()))"""),
("code", "show('fd001_rul_distribution.png')"),
]
NB["05_random_forest"] = [
("md", "# 05 — Random Forest\nProtocole : ablation sur la **validation**, réglage par `GroupKFold` (par moteur) sur le train, test évalué une fois."),
("code", """r = J('rf_results.json'); print('config retenue :', r['selected_config']); print('hyperparamètres :', r['best_params'])
display(pd.DataFrame({k: {'val RMSE vs plafonnée': v['val_vs_capped_RUL(clip)']['RMSE'], 'val MAE vs plafonnée': v['val_vs_capped_RUL(clip)']['MAE'], 'val RMSE vs réelle': v['val_vs_true_RUL']['RMSE'], 'features': v['n_features']} for k,v in r['ablation_validation'].items()}).T.round(2))"""),
("code", """from src.evaluation.metrics import evaluate
p = pd.read_csv(PROC/'rf_test_predictions.csv'); m = evaluate(p.RUL_capped, p.pred_rf.clip(0,125)); print('RECALCUL test (vs plafonnée):', {k: round(v,3) for k,v in m.items()})
assert abs(m['RMSE'] - r['test_all_cycles']['vs_capped_RUL_clipped']['RMSE']) < 1e-6; print('= valeur enregistrée dans rf_results.json')
print('temps de fit final : %.1fs | réglage : %.0fs | prédiction : %.3f ms/ligne' % (r['final_fit_time_s'], r['tuning_time_s'], r['predict_ms_per_row']))"""),
("code", "show('rf_feature_importance.png'); show('rf_actual_vs_predicted.png'); show('rf_error_analysis.png')"),
]
NB["06_lstm"] = [
("md", "# 06 — LSTM (TensorFlow/Keras)\nArchitecture de référence : LSTM(64, seq) → Dropout → LSTM(32) → Dropout → Dense(16) → Dense(1)."),
("code", """l = J('lstm_results.json'); print('config retenue (validation) :', l['selected'])
display(pd.DataFrame({k: {'fenêtre': v['window'], 'unités': str(v['units']), 'cible': v['target'], 'époques': v['epochs_run'], 'meilleure époque': v['best_epoch'], 'temps (s)': v['train_time_s'], 'val RMSE vs plafonnée': v['val_vs_capped_RUL(clip)']['RMSE'], 'val MAE': v['val_vs_capped_RUL(clip)']['MAE']} for k,v in l['all_experiments'].items()}).T)"""),
("code", """from src.evaluation.metrics import evaluate
p = pd.read_csv(PROC/'lstm_test_predictions.csv'); m = evaluate(p.RUL_capped, p.pred_lstm.clip(0,125)); print('RECALCUL test (vs plafonnée):', {k: round(v,3) for k,v in m.items()})
assert abs(m['RMSE'] - l['test_all_cycles']['vs_capped_RUL_clipped']['RMSE']) < 1e-6; print('= valeur enregistrée dans lstm_results.json')"""),
("code", """from src.models import lstm as L
b = L.load_bundle(ROOT/'models/lstm_best.keras'); b['model'].summary(); print(b['meta'])"""),
("code", "show('lstm_learning_curves.png'); show('lstm_actual_vs_predicted.png')"),
]
NB["07_model_comparison"] = [
("md", "# 07 — Comparaison Random Forest / LSTM\nMêmes lignes de test (15 moteurs jamais vus). **Limites** : budgets de réglage inégaux, pas de jeu de test officiel NASA."),
("code", "display(pd.read_csv(GEN/'model_comparison.csv').set_index('Modèle').round(3).T)"),
("code", """c = J('comparison_stats.json'); b = c['bootstrap_wilcoxon']
print('LSTM meilleur (MAE) sur %d/%d moteurs | IC95%% bootstrap de RMSE_RF - RMSE_LSTM = [%.2f ; %.2f] | Wilcoxon p = %.4f' % (b['engines_where_lstm_better_MAE'], b['n_engines'], *b['CI95'], b['wilcoxon_p']))
print('biais :', {k: round(v,3) for k,v in c['bias'].items()}); display(pd.DataFrame(c['mae_by_rul_bin']).T.round(2))"""),
("md", "## Contrôle exploratoire post hoc : le RF avec un contexte plus long\nÀ hyperparamètres identiques ; n'a **pas** servi à modifier le RF officiel."),
("code", "k = J('rf_context_control.json'); display(pd.DataFrame({n: {'test RMSE': v['test']['RMSE'], 'test MAE': v['test']['MAE'], 'val RMSE': v['val']['RMSE']} for n,v in k.items()}).T.round(2))"),
("code", "show('model_comparison.png'); show('model_comparison_per_engine.png')"),
("md", "## Étude complémentaire : moteur à induction\nUn RF qui ne reçoit que `step` fait mieux que celui qui reçoit les capteurs : les capteurs n'apportent rien de démontrable au-delà de la position temporelle inférée."),
("code", "i = J('induction_anomaly_results.json')['induction_rul']; display(pd.DataFrame({n: v['test'] for n,v in i.items() if isinstance(v, dict) and 'test' in v}).T[['MAE','RMSE','R2']].round(3)); print('bruit d\\'étiquette (RMSE vs lissage) ≈', round(i['label_noise_rmse_vs_rolling15']))"),
]

def build():
    for name, cells in NB.items():
        nb = nbf.v4.new_notebook(); nb.cells = [nbf.v4.new_code_cell(HEAD)] + [nbf.v4.new_markdown_cell(c) if k == "md" else nbf.v4.new_code_cell(c) for k, c in cells]
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
        nbf.write(nb, ROOT / "notebooks" / f"{name}.ipynb"); print("OK", name, f"({len(nb.cells)} cellules)")

if __name__ == "__main__":
    build()
