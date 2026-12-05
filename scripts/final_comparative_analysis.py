"""Stage 20: consolidate existing evidence, without training or report writing."""
import argparse, json, hashlib, shutil, itertools
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

KEYS=['run','num_clients','alpha','mu','seed']
METRICS=['average_precision','roc_auc','f1','recall','precision','mcc','false_positive_rate']

def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path('.')); p.add_argument('--output-dir',type=Path,default=Path('results/evaluation/final_comparison')); a=p.parse_args()
 root=a.root.resolve(); src=root/'results/evaluation'; out=root/a.output_dir
 if out.exists(): raise FileExistsError(out)
 inventory=[]
 def record(path):
  inventory.append(dict(source=str(path.relative_to(root)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size))
 def read(rel):
  path=src/rel; record(path); return pd.read_csv(path)
 def js(rel):
  path=src/rel; record(path); return json.loads(path.read_text())
 test=read('ablation/appfl_test_metrics.csv'); conv=read('convergence/run_summary.csv'); priv=read('privacy/experiment_privacy_summary.csv'); rounds=read('convergence/round_metrics.csv'); base=read('ablation/baseline_test_metrics.csv'); stats=read('statistics/overall_seed_tests.csv'); unc=read('statistics/configuration_uncertainty.csv'); effects=read('statistics/configuration_tests.csv'); desc=read('ablation/descriptive_component_comparisons.csv'); ps=js('privacy/privacy_summary.json'); ss=js('statistics/statistics_summary.json')
 expected=set(itertools.product([5,10,20],[.1,.5,1.],[0.,.01],[42,123,2026]))
 for d in [test,conv]:
  if len(d)!=54 or set(map(tuple,d[KEYS[1:]].to_numpy()))!=expected or d.run.duplicated().any(): raise ValueError('Invalid matrix')
 if ps['verified_runs']!=57 or ps['failed_runs']!=0: raise ValueError('Privacy verification incomplete')
 master=test.merge(conv,on=KEYS,validate='one_to_one'); assert len(master)==54
 pp=priv[priv.run.isin(master.run)].copy(); assert len(pp)==54 and pp.status.eq('verified').all()
 master=master.merge(pp[['run','common_delta','max_epsilon','min_epsilon','mean_epsilon','epsilon_gap','worst_client']],on='run',validate='one_to_one'); assert len(master)==54 and np.allclose(master.final_epsilon,master.max_epsilon)
 assert len(rounds)==540 and not rounds.duplicated(['run','round']).any()
 best=master[['run','best_round']].merge(rounds,left_on=['run','best_round'],right_on=['run','round'],validate='one_to_one'); assert len(best)==54
 master=master.merge(best[['run','max_epsilon','cumulative_mib']].rename(columns={'max_epsilon':'epsilon_at_best_round','cumulative_mib':'mib_at_best_round'}),on='run',validate='one_to_one')
 assert len(base)==11 and len(stats)==13 and len(effects)==117 and len(unc)==126
 # Join fairness by checkpoint basename, never by model display name alone.
 fairness=[]; issues=[]
 for path in sorted((src/'client_level').glob('*/fairness_summary.json')):
  record(path); reports=json.loads(path.read_text())
  if not isinstance(reports,list): issues.append(f'Unsupported fairness format: {path.name} in {path.parent.name}'); continue
  for r in reports:
   md=r.get('metadata',{}); summaries=r.get('client_summary',{}); pooled=r.get('pooled_test_metrics',{})
   if not isinstance(summaries,dict): continue
   for metric,s in summaries.items():
    if isinstance(s,dict): fairness.append(dict(source=path.parent.name,checkpoint=Path(str(md.get('checkpoint',''))).name,model=md.get('model'),num_clients=md.get('clients',md.get('num_clients')),alpha=md.get('alpha'),partition_hash=md.get('partition_source_sha256'),test_partition_seed=md.get('test_partition_seed'),threshold=md.get('threshold'),metric=metric,**{k:s.get(k) for k in ['macro_mean','weighted_mean','worst_value','fairness_gap','jain_index','num_valid_clients']},pooled_average_precision=pooled.get('average_precision')))
 fair=pd.DataFrame(fairness)
 # Retain source rows; use only unique, threshold-matched matrix fairness records.
 if not fair.empty:
  f=fair[(fair.source=='appfl_matrix') & (fair.metric.isin(['average_precision','f1','recall']))].copy()
  if not f.empty:
   f=f.merge(test[['run','checkpoint','threshold']],on='checkpoint',suffixes=('','_stage18'),validate='many_to_one'); f=f[np.isclose(pd.to_numeric(f.threshold,errors='coerce'),f.threshold_stage18,atol=1e-7,rtol=0)]
   if not f.duplicated(['run','metric']).any():
    for metric,g in f.groupby('metric'):
     cols=['macro_mean','worst_value','fairness_gap','jain_index']; master=master.merge(g[['run']+cols].rename(columns={c:f'client_{metric}_{c}' for c in cols}),on='run',how='left',validate='one_to_one')
   else: issues.append('Duplicate matrix fairness records; not joined')
 if not any(c.startswith('client_') for c in master): issues.append('No uniquely matched matrix fairness records; see standalone fairness evidence')
 attacks=[]
 for name in ['centralized_cnn_lstm','fedavg','fedprox_cb_focal','dp_fedavg','appfl_reference']:
  d=read(f'privacy/membership_inference/{name}/attack_summary.csv'); d.insert(0,'experiment',name); attacks.append(d)
 attack=pd.concat(attacks,ignore_index=True)
 # Separate reference checkpoints from matrix aggregates. No test-driven selection.
 ref=master[(master.num_clients==5)&(master.alpha==.5)&(master.seed==42)].copy()
 comparison=base.merge(ref[['checkpoint','run','total_mib','training_seconds','final_epsilon','epsilon_at_best_round','common_delta','best_round']],on='checkpoint',how='left',validate='one_to_one')
 dp=priv[priv.algorithm.eq('DP-FedAvg')]
 if len(dp)==1:
  mask=comparison.model.eq('dp_fedavg'); comparison.loc[mask,'final_epsilon']=dp.max_epsilon.iloc[0]; comparison.loc[mask,'common_delta']=dp.common_delta.iloc[0]
 # No epsilon=0 for non-private models; missing efficiency values remain missing.
 metrics=METRICS+['total_mib','training_seconds','final_epsilon','epsilon_at_best_round','round_to_95pct_peak','best_pr_auc']+[c for c in master if c.startswith('client_')]
 config=master.groupby(['num_clients','alpha','mu'])[metrics].agg(['mean','std','count']); config.columns=['_'.join(c) for c in config.columns]; config=config.reset_index()
 # Exploratory validation-based Pareto analysis, using actual full-run resource cost.
 pareto=config.copy(); vals=pareto[['best_pr_auc_mean','final_epsilon_mean','total_mib_mean']].to_numpy(); flags=[]
 for v in vals:
  weak=(vals[:,0]>=v[0])&(vals[:,1]<=v[1])&(vals[:,2]<=v[2]); strict=(vals[:,0]>v[0])|(vals[:,1]<v[1])|(vals[:,2]<v[2]); flags.append(not np.any(weak&strict))
 pareto['validation_pareto']=flags
 out.mkdir(parents=True); figs=out/'figures'; figs.mkdir(); evidence=out/'evidence'; evidence.mkdir()
 tables={'master_experiments':master,'configuration_comparison':config,'reference_model_comparison':comparison,'client_fairness_evidence':fair,'membership_attack_comparison':attack,'validation_pareto':pareto,'statistical_effects':stats,'configuration_statistical_effects':effects,'detection_uncertainty':unc,'descriptive_ablation':desc}
 for name,d in tables.items(): d.to_csv(out/f'{name}.csv',index=False)
 def save(name): plt.tight_layout(); plt.savefig(figs/f'{name}.png',dpi=300); plt.close()
 for m in ['average_precision','f1','recall','false_positive_rate']:
  g=base.sort_values(m); plt.figure(figsize=(9,5)); plt.barh(g.model,g[m]); plt.xlabel(m); plt.title('Reference checkpoint comparison (descriptive)'); save('reference_'+m)
 for x,label in [('final_epsilon_mean','Maximum client epsilon at end of training'),('total_mib_mean','Estimated full-run communication (MiB)'),('training_seconds_mean','Recorded simulation training time (s)')]:
  plt.figure(figsize=(8,5))
  for mu,g in config.groupby('mu'): plt.scatter(g[x],g.average_precision_mean,label=f'mu={mu:g}');
  plt.xlabel(label); plt.ylabel('Mean held-out average precision'); plt.legend(); save('utility_vs_'+x)
 plt.figure(figsize=(8,5)); plt.scatter(pareto.final_epsilon_mean,pareto.best_pr_auc_mean,c=pareto.validation_pareto.astype(int)); plt.xlabel('Full-run maximum epsilon'); plt.ylabel('Mean best validation PR-AUC'); plt.title('Validation Pareto status includes communication cost'); save('validation_pareto')
 # Preserve existing figures and source CSV/JSON evidence without copying checkpoints or raw records.
 for stage in ['client_level','privacy','convergence','ablation','statistics']:
  for path in (src/stage).rglob('*'):
   if path.is_file() and path.suffix.lower() in {'.png','.csv','.json'}:
    dest=evidence/path.relative_to(src); dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(path,dest); record(path)
 for path in src.glob('*/report.json'):
  dest=evidence/path.relative_to(src); dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(path,dest); record(path)
 pd.DataFrame(inventory).drop_duplicates('source').to_csv(out/'source_manifest.csv',index=False)
 summary=dict(runs=len(master),configurations=len(config),reference_models=len(comparison),privacy_verified_runs=ps['verified_runs'],fairness_evidence_rows=len(fair),fairness_joined_runs=int(master[[c for c in master if c.startswith('client_')]].notna().any(axis=1).sum()),membership_experiments=len(attacks),membership_summary_rows=len(attack),validation_pareto_configurations=int(pareto.validation_pareto.sum()),primary_ap_effect=ss['primary_ap_seed_block'],issues=issues,scope='Descriptive fixed-partition comparisons; conditional DP; estimated communication; no test-based model selection; full-run privacy retained even when best checkpoint is earlier.',reporting='On hold')
 (out/'final_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)); print(json.dumps(summary,indent=2)); print('Outputs:',out)
if __name__=='__main__': main()
