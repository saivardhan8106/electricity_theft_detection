from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def main():
    src=Path('results/evaluation/privacy'); out=Path('results/plots/privacy'); out.mkdir(parents=True,exist_ok=True)
    rounds=pd.read_csv(src/'round_privacy_metrics.csv'); clients=pd.read_csv(src/'client_privacy_metrics.csv')
    ref=rounds[(rounds.algorithm=='APP-FL')&(rounds.num_clients==5)&(rounds.alpha==0.5)&(rounds.mu==0.01)&(rounds.seed==42)&(rounds.planned_rounds==10)&(rounds.sigma==1.2)]
    if ref.run.nunique()!=1: raise ValueError('Expected one verified reference run')
    ref=ref.sort_values('round'); c=clients[(clients.run==ref.run.iloc[0])&(clients['round']==10)]
    def save(name,x,y,title):
        plt.xlabel(x);plt.ylabel(y);plt.title(title);plt.tight_layout();plt.savefig(out/f'{name}.png',dpi=300);plt.close()
    plt.figure();plt.plot(ref['round'],ref.max_epsilon,marker='o');save('epsilon_vs_rounds','Round','Maximum epsilon','APP-FL cumulative privacy')
    plt.figure();plt.scatter(c.num_samples,c.common_epsilon);plt.xscale('log');save('epsilon_vs_client_size','Training consumers (log scale)','Epsilon','Client size and privacy')
    plt.figure();plt.bar(c.client_id,c.common_epsilon);plt.xticks(rotation=30);save('epsilon_by_client','Client','Epsilon','Final client privacy budgets')
    final=rounds[(rounds.algorithm=='APP-FL')&(rounds.planned_rounds==10)&(rounds['round']==10)&(rounds.sigma==1.2)&(rounds.mu==0.01)&(rounds.seed==42)]
    for key,other,name in [('alpha','num_clients','epsilon_vs_alpha'),('num_clients','alpha','epsilon_vs_num_clients')]:
        plt.figure()
        for v,g in final.groupby(other):
            g=g.sort_values(key);plt.plot(g[key],g.max_epsilon,marker='o',label=f'{other}={v}')
        plt.legend();save(name,key,'Maximum epsilon','Privacy sensitivity')
    plt.figure();plt.scatter(ref.max_epsilon,ref.validation_pr_auc);save('privacy_utility_tradeoff','Maximum epsilon','Validation PR-AUC','Reference run privacy–utility')
    noise=src/'noise_sensitivity.csv'
    if noise.exists():
        d=pd.read_csv(noise);plt.figure();plt.plot(d.sigma,d.max_epsilon,marker='o');save('epsilon_vs_noise_multiplier','Noise multiplier','Maximum epsilon','Accounting-only noise sensitivity')
    dp=rounds[rounds.algorithm=='DP-FedAvg']
    if not dp.empty:
        plt.figure();plt.plot(ref[ref['round']<=5]['round'],ref[ref['round']<=5].max_epsilon,marker='o',label='APP-FL (B=16)');plt.plot(dp['round'],dp.max_epsilon,marker='o',label='DP-FedAvg (B=32)');plt.legend();save('privacy_budget_comparison','Round','Maximum epsilon at common delta','Configuration-level comparison')
    print('Plots:',out)
if __name__=='__main__':
    main()
