"""Stage 18: controlled FedProx ablation and descriptive checkpoint comparisons."""
import argparse, json, itertools
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS = ['average_precision','roc_auc','f1','recall','precision','mcc','false_positive_rate']
BASELINES = [
 ('centralized_bce','centralized_cnn_lstm.pt',False),
 ('centralized_cb_focal','centralized_cnn_lstm_cb_focal.pt',False),
 ('fedavg_bce','fedavg_bce_global.pt',False),
 ('fedavg_weighted_bce','fedavg_weighted_bce_global.pt',False),
 ('fedavg_focal','fedavg_focal_global.pt',False),
 ('fedavg_cb_focal','fedavg_cb_focal_global.pt',False),
 ('fedprox_bce','fedprox_clients_5_alpha_0.5_mu_0.01_bce_seed_42_best.pt',False),
 ('fedprox_cb_focal','fedprox_clients_5_alpha_0.5_mu_0.01_cb_focal_seed_42_best.pt',False),
 ('dp_fedavg','dp_fedavg_global.pt',True),
]

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--root',type=Path,default=Path('.'))
 p.add_argument('--output-dir',type=Path,default=Path('results/evaluation/ablation'))
 p.add_argument('--batch-size',type=int,default=32)
 args=p.parse_args(); root=args.root.resolve(); out=root/args.output_dir
 if out.exists(): raise FileExistsError(f'Choose a new output directory: {out}')
 conv=pd.read_csv(root/'results/evaluation/convergence/run_summary.csv')
 keys=['num_clients','alpha','mu','seed']; expected=set(itertools.product([5,10,20],[.1,.5,1.],[0.,.01],[42,123,2026]))
 if len(conv)!=54 or set(map(tuple,conv[keys].to_numpy()))!=expected: raise ValueError('Incomplete convergence matrix')
 # Check all recorded training settings other than mu, seed and partition configuration.
 settings=['architecture','classification_loss','optimizer','aggregation','privacy_mechanism','privacy_accountant','secure_mode','rounds','local_epochs','batch_size','learning_rate','sigma','max_grad_norm','beta','gamma','public_class_counts','delta']
 configs={}
 for r in conv.itertuples():
  d=json.loads((root/'results/metrics'/f'{r.run}.json').read_text())
  if (d['num_clients'],d['partition_alpha'],d['mu'],d['seed'])!=(r.num_clients,r.alpha,r.mu,r.seed): raise ValueError(f'Metadata mismatch: {r.run}')
  configs[r.run]=json.dumps({k:d[k] for k in settings},sort_keys=True)
  configs[r.run+'partition']=d['partition']
 for _,g in conv.groupby(['num_clients','alpha','seed']):
  if len({configs[x] for x in g.run})!=1 or len({configs[x+'partition'] for x in g.run})!=1: raise ValueError('Unmatched FedProx training settings')
 # Use the same validation-selected checkpoint rule for all 54 APP-FL models.
 from scripts.evaluate_detection import load_dataset, make_model, predict_probabilities
 from evaluation.detection_metrics import evaluate_detection
 from sklearn.metrics import precision_recall_curve
 import torch
 Xv,yv=load_dataset(root/'data/processed/validation.npz'); Xt,yt=load_dataset(root/'data/processed/test.npz')
 def score(name,filename,dp):
  path=root/'results/models'/filename
  model=make_model(dp); model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
  pv=predict_probabilities(model,Xv,args.batch_size); pt=predict_probabilities(model,Xt,args.batch_size)
  precision,recall,thresholds=precision_recall_curve(yv,pv)
  f=np.divide(2*precision[:-1]*recall[:-1],precision[:-1]+recall[:-1],out=np.zeros(len(thresholds)),where=(precision[:-1]+recall[:-1])>0)
  threshold=float(thresholds[np.flatnonzero(f==f.max())[-1]])
  result=evaluate_detection(yt,pt,threshold)
  print('Evaluated',name,flush=True)
  return dict(model=name,checkpoint=filename,threshold=threshold,**{m:result[m] for m in METRICS})
 rows=[]
 for r in conv.itertuples():
  rows.append(dict(run=r.run,num_clients=r.num_clients,alpha=r.alpha,mu=r.mu,seed=r.seed,**score(r.run,r.run+'_best.pt',True)))
 test=pd.DataFrame(rows); combined=conv.merge(test.drop(columns=['model','checkpoint','threshold']),on=['run']+keys,validate='one_to_one')
 measures=METRICS+['best_pr_auc','final_pr_auc','mean_absolute_round_change','training_seconds','total_mib','final_epsilon']
 pairs=[]
 for key,g in combined.groupby(['num_clients','alpha','seed']):
  a=g[g.mu==0].iloc[0]; b=g[g.mu==.01].iloc[0]
  for m in measures: pairs.append(dict(num_clients=key[0],alpha=key[1],seed=key[2],metric=m,without_fedprox=a[m],with_fedprox=b[m],difference=b[m]-a[m]))
 pair=pd.DataFrame(pairs); agg=pair.groupby(['num_clients','alpha','metric']).difference.agg(['mean','std','count']).reset_index()
 baselines=pd.DataFrame([score(*b) for b in BASELINES]); ref=test[(test.num_clients==5)&(test.alpha==.5)&(test.seed==42)].copy(); ref['model']=ref.mu.map({0.:'appfl_no_fedprox',.01:'appfl_full'})
 baseline=pd.concat([baselines,ref[baselines.columns]],ignore_index=True)
 comparisons=[('centralized_loss','centralized_bce','centralized_cb_focal'),('federated_loss_weighted','fedavg_bce','fedavg_weighted_bce'),('federated_loss_focal','fedavg_bce','fedavg_focal'),('federated_loss_cb_focal','fedavg_bce','fedavg_cb_focal'),('fedprox_loss','fedprox_bce','fedprox_cb_focal'),('centralized_vs_federated','centralized_cb_focal','fedavg_cb_focal'),('dp_baseline','fedavg_bce','dp_fedavg'),('privacy_bundle','fedprox_cb_focal','appfl_full'),('full_vs_fedavg','fedavg_bce','appfl_full')]
 desc=[]; lookup=baseline.set_index('model')
 for name,a,b in comparisons:
  for m in METRICS: desc.append(dict(comparison=name,reference=a,alternative=b,metric=m,reference_value=lookup.loc[a,m],alternative_value=lookup.loc[b,m],difference=lookup.loc[b,m]-lookup.loc[a,m],scope='descriptive; training controls not verified'))
 out.mkdir(parents=True); figs=out/'figures'; figs.mkdir()
 for name,df in [('appfl_test_metrics',test),('fedprox_paired_differences',pair),('fedprox_configuration_summary',agg),('baseline_test_metrics',baseline),('descriptive_component_comparisons',pd.DataFrame(desc))]: df.to_csv(out/f'{name}.csv',index=False)
 def save(name): plt.tight_layout(); plt.savefig(figs/f'{name}.png',dpi=300); plt.close()
 for m in ['average_precision','f1','mean_absolute_round_change']:
  g=agg[agg.metric==m]; plt.figure(figsize=(9,4)); x=np.arange(len(g)); plt.bar(x,g['mean'],yerr=g['std'],capsize=3); plt.axhline(0,color='black',linewidth=.8); plt.xticks(x,[f'{k}/{a:g}' for k,a in zip(g.num_clients,g.alpha)],rotation=45); plt.xlabel('Clients / alpha'); plt.ylabel(f'With minus without FedProx: {m}'); save('fedprox_'+m)
 for m in ['average_precision','f1','recall']:
  plt.figure(figsize=(9,5)); plt.barh(baseline.model,baseline[m]); plt.xlabel(m); plt.title('Descriptive checkpoint comparison'); save('baseline_'+m)
 report=dict(appfl_runs=len(test),matched_pairs=27,paired_metric_records=len(pair),configuration_metric_records=len(agg),baseline_models=len(baseline),controlled_scope='FedProx mu only; matched recorded settings, fixed partitions, three seeds',baseline_scope='Descriptive comparisons only; training settings and checkpoint selection not all matched',privacy_ablation='No matched non-DP APP-FL run; isolated DP effect not estimated',loss_ablation='Existing loss variants compared descriptively; training controls not verified',threshold_policy='Maximum validation F1, highest threshold on ties',test_scope='Same held-out test set; no test-based checkpoint or threshold selection')
 (out/'ablation_summary.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2)); print('Outputs:',out)
if __name__=='__main__': main()
