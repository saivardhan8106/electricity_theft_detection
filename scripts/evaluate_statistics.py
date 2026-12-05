"""Stage 19: seed-blocked exploratory inference and descriptive uncertainty."""
import argparse, itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t, ttest_1samp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS=['average_precision','roc_auc','f1','recall','precision','mcc','false_positive_rate','best_pr_auc','final_pr_auc','mean_absolute_round_change','training_seconds','total_mib','final_epsilon']
SEEDS=[42,123,2026]
LOWER={'false_positive_rate','mean_absolute_round_change','training_seconds','total_mib','final_epsilon'}

def describe(x):
    x=np.asarray(x,dtype=float); n=len(x); mean=float(x.mean()); sd=float(x.std(ddof=1))
    half=float(t.ppf(.975,n-1)*sd/np.sqrt(n))
    return dict(n=n,mean=mean,std=sd,ci_low=mean-half,ci_high=mean+half)

def paired(x,metric):
    x=np.asarray(x,dtype=float); d=describe(x); mean=d['mean']; sd=d['std']
    # Exact two-sided sign-flip test, conditional on independent symmetric seed differences.
    null=[abs(np.mean(x*np.asarray(s))) for s in itertools.product([-1,1],repeat=len(x))]
    p=float(np.mean(np.asarray(null)>=abs(mean)-1e-14))
    return dict(**d,median=float(np.median(x)),positive=int((x>0).sum()),negative=int((x<0).sum()),ties=int((x==0).sum()),favorable=int((x<0).sum() if metric in LOWER else (x>0).sum()),cohen_dz=mean/sd if sd>0 else np.nan,exact_p=p,paired_t_p=float(ttest_1samp(x,0).pvalue) if sd>0 else np.nan,constant_difference=bool(sd==0))

def holm(p):
    p=np.asarray(p,float); order=np.argsort(p); result=np.empty(len(p)); result[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p))))); return result

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--root',type=Path,default=Path('.')); parser.add_argument('--output-dir',type=Path,default=Path('results/evaluation/statistics')); args=parser.parse_args()
    root=args.root.resolve(); src=root/'results/evaluation/ablation'; out=root/args.output_dir
    if out.exists(): raise FileExistsError(f'Choose a new output directory: {out}')
    pairs=pd.read_csv(src/'fedprox_paired_differences.csv'); test=pd.read_csv(src/'appfl_test_metrics.csv'); base=pd.read_csv(src/'baseline_test_metrics.csv')
    keys=['num_clients','alpha','seed','metric']; expected=set(itertools.product([5,10,20],[.1,.5,1.],SEEDS,METRICS))
    if len(pairs)!=351 or set(map(tuple,pairs[keys].to_numpy()))!=expected: raise ValueError('Invalid paired matrix')
    if not np.isfinite(pairs[['without_fedprox','with_fedprox','difference']].to_numpy()).all(): raise ValueError('Nonfinite paired values')
    if not np.allclose(pairs.difference,pairs.with_fedprox-pairs.without_fedprox,rtol=1e-9,atol=1e-12): raise ValueError('Difference mismatch')
    testkeys=['num_clients','alpha','mu','seed']; expected_test=set(itertools.product([5,10,20],[.1,.5,1.],[0.,.01],SEEDS))
    if len(test)!=54 or set(map(tuple,test[testkeys].to_numpy()))!=expected_test: raise ValueError('Invalid test matrix')
    if not np.isfinite(test[METRICS[:7]].to_numpy()).all(): raise ValueError('Nonfinite test metrics')
    config=[]
    for (k,a,m),g in pairs.groupby(['num_clients','alpha','metric']):
        config.append(dict(num_clients=k,alpha=a,metric=m,**paired(g.difference,m)))
    config=pd.DataFrame(config); config['holm_p']=holm(config.exact_p); config['significant_005']=config.holm_p<.05
    blocks=pairs.groupby(['seed','metric'],as_index=False).difference.mean().rename(columns={'difference':'mean_difference'})
    overall=[]; matrix=[]
    for m,g in pairs.groupby('metric'):
        x=blocks[blocks.metric==m].mean_difference
        overall.append(dict(metric=m,**paired(x,m)))
        matrix.append(dict(metric=m,n_pairs=len(g),mean_difference=g.difference.mean(),median_difference=g.difference.median(),min_difference=g.difference.min(),max_difference=g.difference.max(),positive=int((g.difference>0).sum()),negative=int((g.difference<0).sum()),ties=int((g.difference==0).sum()),favorable=int((g.difference<0).sum() if m in LOWER else (g.difference>0).sum())))
    overall=pd.DataFrame(overall); overall['holm_p']=holm(overall.exact_p); overall['significant_005']=overall.holm_p<.05
    summary=[]
    for (k,a,mu),g in test.groupby(['num_clients','alpha','mu']):
        for m in METRICS[:7]: summary.append(dict(num_clients=k,alpha=a,mu=mu,metric=m,**describe(g[m])))
    summary=pd.DataFrame(summary); matrix=pd.DataFrame(matrix)
    out.mkdir(parents=True); figs=out/'figures'; figs.mkdir()
    for name,df in [('configuration_tests',config),('seed_block_differences',blocks),('overall_seed_tests',overall),('matrix_descriptive',matrix),('configuration_uncertainty',summary),('baseline_descriptive',base)]: df.to_csv(out/f'{name}.csv',index=False)
    def save(name):
        plt.tight_layout(); plt.savefig(figs/f'{name}.png',dpi=300); plt.close()
    for m in ['average_precision','f1','recall']:
        g=config[config.metric==m]; y=np.arange(len(g)); plt.figure(figsize=(8,5)); plt.errorbar(g['mean'],y,xerr=[g['mean']-g.ci_low,g.ci_high-g['mean']],fmt='o',capsize=3); plt.axvline(0,color='black',linewidth=.8); plt.yticks(y,[f'{k} clients / alpha {a:g}' for k,a in zip(g.num_clients,g.alpha)]); plt.xlabel('With minus without FedProx (95% t interval)'); plt.title(m+' — exploratory, 3 seeds per configuration'); save('paired_'+m)
    g=summary[summary.metric=='average_precision']; plt.figure(figsize=(10,5));
    for mu,h in g.groupby('mu'):
        x=np.arange(len(h))+(-.12 if mu==0 else .12); plt.errorbar(x,h['mean'],yerr=h['std'],fmt='o',capsize=3,label=f'mu={mu:g}')
    h=g[g.mu==0]; plt.xticks(np.arange(len(h)),[f'{k}/{a:g}' for k,a in zip(h.num_clients,h.alpha)],rotation=45); plt.ylabel('Test AP (mean ± SD)'); plt.xlabel('Clients / alpha'); plt.legend(); save('ap_seed_variability')
    report=dict(appfl_runs=len(test),matched_pairs=27,configuration_tests=len(config),seed_block_tests=len(overall),seed_block_records=len(blocks),configuration_uncertainty_records=len(summary),baseline_models=len(base),primary_metric='average_precision',significant_configuration_tests=int(config.significant_005.sum()),significant_seed_block_tests=int(overall.significant_005.sum()),minimum_possible_two_sided_sign_flip_p=.25,primary_ap_seed_block=overall[overall.metric=='average_precision'].replace({np.nan:None}).to_dict('records')[0],scope='Exploratory fixed-partition, fixed-test-set inference across three training seeds; no independent partition or population inference.',correction='Holm separately over 117 configuration tests and 13 seed-block tests; exact sign-flip p values only.',intervals='Unadjusted 95% Student t intervals; normality not verifiable with n=3; degenerate intervals descriptive only.',baseline_scope='Single checkpoint per variant; descriptive only; no baseline significance tests.',deterministic_metrics='Communication and epsilon differences are descriptive schedule quantities; constant differences have undefined dz and t p.')
    (out/'statistics_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)); print(json.dumps(report,indent=2,allow_nan=False)); print('Outputs:',out)
if __name__=='__main__': main()
