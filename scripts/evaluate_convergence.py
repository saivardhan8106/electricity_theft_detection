import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--output-dir', type=Path, default=Path('results/evaluation/convergence'))
    p.add_argument('--target', type=float, default=0.19)
    args = p.parse_args()
    if not 0 < args.target <= 1:
        p.error('Target must be in (0,1].')
    root = args.root.resolve()
    out = root / args.output_dir
    if out.exists():
        raise FileExistsError(f'Choose a new output directory: {out}')
    privacy = pd.read_csv(root/'results/evaluation/privacy/round_privacy_metrics.csv')
    if privacy.duplicated(['run','round']).any():
        raise ValueError('Duplicate privacy records')
    privacy = privacy.set_index(['run','round'])
    expected = set(itertools.product([5,10,20],[.1,.5,1.],[0.,.01],[42,123,2026]))
    seen = set(); rows = []; summaries = []; payloads = []
    for path in sorted((root/'results/metrics').glob('appfl_*.json')):
        d = json.loads(path.read_text())
        if not (d['algorithm']=='APP-FL' and d['rounds']==10 and d['local_epochs']==1 and d['sigma']==1.2 and d['max_grad_norm']==1 and d['batch_size']==16 and d['beta']==.9999 and d['gamma']==2):
            continue
        k,a,mu,seed = int(d['num_clients']),float(d['partition_alpha']),float(d['mu']),int(d['seed'])
        key = (k,a,mu,seed)
        if key not in expected or key in seen:
            raise ValueError(f'Unexpected or duplicate configuration: {path.name}')
        seen.add(key)
        h = d['history']
        if [r['round'] for r in h] != list(range(1,11)):
            raise ValueError(f'Invalid history: {path.name}')
        checkpoint = root/'results/models'/f'{path.stem}_final.pt'
        state = torch.load(checkpoint,map_location='cpu',weights_only=True)
        if not state or not all(isinstance(v,torch.Tensor) for v in state.values()):
            raise ValueError(f'Expected plain tensor state_dict: {checkpoint}')
        size = sum(v.numel()*v.element_size() for v in state.values())
        elements = sum(v.numel() for v in state.values())
        payloads.append(dict(run=path.stem,state_elements=elements,payload_bytes=size,checkpoint_file_bytes=checkpoint.stat().st_size))
        meta = dict(run=path.stem,num_clients=k,alpha=a,mu=mu,seed=seed)
        ap = np.array([r['validation']['pr_auc'] for r in h],dtype=float)
        if not np.isfinite(ap).all() or ((ap<0)|(ap>1)).any():
            raise ValueError(f'Invalid validation PR-AUC: {path.name}')
        best = int(np.argmax(ap))+1
        if best != d['best_round'] or not math.isclose(float(ap.max()),d['best_validation_pr_auc'],abs_tol=1e-9):
            raise ValueError(f'Best checkpoint metadata mismatch: {path.name}')
        def first_hit(target):
            hits = np.flatnonzero(ap>=target)
            return int(hits[0]+1) if len(hits) else None
        r95 = first_hit(.95*ap.max()); rt = first_hit(args.target)
        seconds = float(d['training_seconds'])
        if not math.isfinite(seconds) or seconds<=0: raise ValueError('Invalid training time')
        for r in h:
            t=r['round']; v=r['validation']
            if len(r['clients'])!=k: raise ValueError('Unexpected client participation')
            pr=privacy.loc[(path.stem,t)]
            if not math.isclose(float(pr['logged_max_epsilon']),r['maximum_client_epsilon'],abs_tol=1e-8): raise ValueError('Privacy history mismatch')
            rows.append(dict(**meta,round=t,pr_auc=v['pr_auc'],f1=v['f1'],recall=v['recall'],precision=v['precision'],mcc=v['mcc'],fpr=v['fpr'],threshold=v['threshold'],max_epsilon=float(pr['max_epsilon']),common_delta=float(pr['common_delta']),upload_bytes=k*size,download_bytes=k*size,round_bytes=2*k*size,cumulative_bytes=t*2*k*size,cumulative_mib=t*2*k*size/2**20,best_so_far_pr_auc=float(ap[:t].max())))
        ref=rows[-10 + (r95-1)]
        summaries.append(dict(**meta,best_round=best,best_pr_auc=float(ap.max()),final_pr_auc=float(ap[-1]),initial_pr_auc=float(ap[0]),mean_round_pr_auc=float(ap.mean()),pr_auc_gain=float(ap[-1]-ap[0]),mean_absolute_round_change=float(np.abs(np.diff(ap)).mean()),downward_rounds=int((np.diff(ap)<0).sum()),final_to_peak_drop=float(ap.max()-ap[-1]),round_to_95pct_peak=r95,absolute_target=args.target,round_to_target=rt,target_reached=rt is not None,training_seconds=seconds,mean_seconds_per_round=seconds/10,payload_bytes=size,total_bytes=20*k*size,total_mib=20*k*size/2**20,mib_to_95pct_peak=r95*2*k*size/2**20,mib_to_target=rt*2*k*size/2**20 if rt else None,epsilon_at_95pct_peak=ref['max_epsilon'],final_epsilon=rows[-1]['max_epsilon'],retrospective_round_savings_pct=100*(10-r95)/10))
    if seen!=expected: raise ValueError(f'Missing configurations: {sorted(expected-seen)}')
    rd=pd.DataFrame(rows); runs=pd.DataFrame(summaries); payload=pd.DataFrame(payloads)
    group=['num_clients','alpha','mu']; metrics=['best_pr_auc','final_pr_auc','mean_round_pr_auc','mean_absolute_round_change','final_to_peak_drop','round_to_95pct_peak','round_to_target','training_seconds','mean_seconds_per_round','total_mib','mib_to_95pct_peak','mib_to_target','final_epsilon','epsilon_at_95pct_peak','retrospective_round_savings_pct']
    agg=runs.groupby(group)[metrics].agg(['mean','std','count']); agg.columns=['_'.join(c) for c in agg.columns]; agg=agg.reset_index(); agg=agg.merge(runs.groupby(group).target_reached.agg(target_hits='sum',target_hit_rate='mean').reset_index(),on=group)
    curves=rd.groupby(group+['round'])[['pr_auc','f1','recall','max_epsilon','cumulative_mib']].agg(['mean','std','count']); curves.columns=['_'.join(c) for c in curves.columns]; curves=curves.reset_index()
    pair=runs.pivot(index=['num_clients','alpha','seed'],columns='mu',values=['best_pr_auc','final_pr_auc','mean_absolute_round_change','round_to_95pct_peak','training_seconds','total_mib']); diffs=pd.DataFrame({m:pair[m][.01]-pair[m][0.] for m in pair.columns.levels[0]}).reset_index()
    out.mkdir(parents=True); figures=out/'figures'; figures.mkdir()
    for name,df in [('round_metrics',rd),('run_summary',runs),('configuration_summary',agg),('convergence_curves',curves),('model_payloads',payload),('fedprox_paired_differences',diffs)]: df.to_csv(out/f'{name}.csv',index=False)
    def save(name):
        plt.tight_layout(); plt.savefig(figures/f'{name}.png',dpi=300,bbox_inches='tight'); plt.close()
    for k in [5,10,20]:
        plt.figure(figsize=(9,5))
        for (a,mu),g in curves[curves.num_clients==k].groupby(['alpha','mu']):
            g=g.sort_values('round'); x=g['round'].to_numpy(); y=g.pr_auc_mean.to_numpy(); sd=g.pr_auc_std.to_numpy(); plt.plot(x,y,marker='o',label=f'alpha={a:g}, mu={mu:g}'); plt.fill_between(x,y-sd,y+sd,alpha=.09)
        plt.xlabel('Communication round'); plt.ylabel('Validation PR-AUC'); plt.title(f'Convergence: {k} clients (mean ± SD, 3 seeds)'); plt.legend(fontsize=8); save(f'convergence_k{k}')
    for metric,label,name in [('training_seconds','Training time (seconds)','training_time'),('round_to_95pct_peak','First round reaching 95% of own peak','rounds_to_peak'),('mean_absolute_round_change','Mean absolute PR-AUC change','stability'),('total_mib','Estimated total communication (MiB)','communication_cost')]:
        plt.figure(figsize=(9,5)); labels=[]; vals=[]
        for key,g in runs.groupby(group): labels.append(f'{key[0]}/{key[1]:g}/{key[2]:g}'); vals.append(g[metric].to_numpy())
        plt.boxplot(vals); plt.xticks(range(1,len(labels)+1),labels); plt.xticks(rotation=60); plt.xlabel('Clients / alpha / mu'); plt.ylabel(label); save(name)
    for x,label,name in [('cumulative_mib','Estimated cumulative communication (MiB)','communication_utility'),('max_epsilon','Maximum client epsilon (common delta)','privacy_convergence')]:
        plt.figure(figsize=(8,5))
        for k,g in rd.groupby('num_clients'): plt.scatter(g[x],g.pr_auc,s=12,alpha=.4,label=f'{k} clients')
        plt.xlabel(label); plt.ylabel('Validation PR-AUC'); plt.legend(); save(name)
    report=dict(runs=len(runs),round_records=len(rd),configurations=len(agg),matched_fedprox_pairs=len(diffs),absolute_target=args.target,target_hits=int(runs.target_reached.sum()),payload_bytes_values=sorted(map(int,payload.payload_bytes.unique())),communication_scope='Estimated full-state tensor unicast, all clients, upload plus download; no protocol overhead or measured network traffic.',timing_scope='Recorded total training wall time; average per round only.',relative_target_scope='Retrospective first hit of 95% of own observed peak; not a prospective stopping rule.',privacy_scope='Conditional training-update accounting.',seed_scope='Three training seeds on fixed partitions.')
    (out/'convergence_summary.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2)); print('Outputs:',out)

if __name__=='__main__': main()
