from pathlib import Path
import pandas as pd

def main():
    folder=Path('results/evaluation/privacy')
    df=pd.read_csv(folder/'round_privacy_metrics.csv')
    df=df[df.algorithm.eq('APP-FL')].dropna(subset=['validation_pr_auc']).copy()
    df['pareto_efficient']=False
    for _, group in df.groupby('run'):
        for idx,row in group.iterrows():
            dominated=(group.max_epsilon.le(row.max_epsilon)&group.validation_pr_auc.ge(row.validation_pr_auc)&(group.max_epsilon.lt(row.max_epsilon)|group.validation_pr_auc.gt(row.validation_pr_auc))).any()
            df.loc[idx,'pareto_efficient']=not dominated
    df.to_csv(folder/'privacy_utility.csv',index=False)
    print('Validation privacy-utility points:',len(df))
if __name__=='__main__':
    main()
