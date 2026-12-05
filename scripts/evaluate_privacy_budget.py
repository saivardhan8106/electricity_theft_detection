import argparse
import csv
import json
import math
from functools import lru_cache
from pathlib import Path
from statistics import mean
from opacus.accountants import RDPAccountant
from evaluation.privacy_schedule import derive_privacy_schedule

@lru_cache(maxsize=None)
def epsilon(sigma, q, steps, delta):
    accountant = RDPAccountant()
    accountant.history = [(sigma, q, steps)]
    return float(accountant.get_epsilon(delta=delta))


def write_csv(path, rows):
    if not rows:
        # Avoid leaving a stale CSV from an earlier evaluation.
        path.unlink(missing_ok=True)
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_sizes(path, n_train):
    data = json.loads(path.read_text())
    sizes, seen = {}, set()
    for client in data['clients']:
        cid = client['client_id']
        indices = client['train_indices']
        if cid in sizes or not indices or len(set(indices)) != len(indices):
            raise ValueError(f'Invalid client {cid}: {path}')
        if any(i < 0 or i >= n_train for i in indices) or seen.intersection(indices):
            raise ValueError(f'Invalid or overlapping indices: {path}')
        seen.update(indices)
        sizes[cid] = len(indices)
    if len(seen) != n_train:
        raise ValueError(f'Incomplete training partition: {path}')
    return sizes, data.get('alpha')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--n-train', type=int, default=29656)
    parser.add_argument('--tolerance', type=float, default=1e-5)
    parser.add_argument('--output-dir', type=Path, default=Path('results/evaluation/privacy'))
    args = parser.parse_args()
    root = args.root
    delta = args.n_train ** -1.1
    out = root / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    audit, clients, rounds, summaries, sensitivity = [], [], [], [], []
    paths = sorted((root/'results/metrics').glob('appfl_*.json'))
    paths += [root/'results/metrics/dp_fedavg.json']
    for path in paths:
        try:
            d = json.loads(path.read_text())
            app = d['algorithm'] == 'APP-FL'
            if not app and d['algorithm'] != 'DP-FedAvg':
                raise ValueError('Unsupported algorithm')
            partition = root / (d['partition'] if app else 'data/client_partitions/clients_5_alpha_0.5.json')
            sizes, alpha = load_sizes(partition, args.n_train)
            batch = int(d['batch_size']) if app else 32
            sigma = float(d['sigma'] if app else d['noise_multiplier'])
            epochs = int(d['local_epochs'])
            old_delta = float(d['delta'])
            meta = dict(run=path.stem, algorithm=d['algorithm'], num_clients=len(sizes), alpha=alpha, seed=d.get('seed',42), mu=d.get('mu'), sigma=sigma, batch_size=batch, local_epochs=epochs, planned_rounds=d['rounds'], original_delta=old_delta, common_delta=delta)
            history = d['history']
            if [r['round'] for r in history] != list(range(1,d['rounds']+1)):
                raise ValueError('Incomplete round history')
            local = []
            previous = {}
            for r in history:
                t = r['round']
                values = {k:v['epsilon'] for k,v in r['clients'].items()} if app else r['client_epsilons']
                if set(values) != set(sizes):
                    raise ValueError('Client ID mismatch')
                if not math.isclose(max(values.values()),r['maximum_client_epsilon'],abs_tol=args.tolerance):
                    raise ValueError('Recorded maximum mismatch')
                for cid, n in sizes.items():
                    if app and r['clients'][cid]['num_samples'] != n:
                        raise ValueError('Client size mismatch')
                    schedule = derive_privacy_schedule(n, batch)
                    q = schedule['accountant_rate']
                    steps = t * epochs * schedule['private_batches']
                    logged = float(values[cid])
                    reconstructed = epsilon(sigma,q,steps,old_delta)
                    ok = math.isclose(logged,reconstructed,rel_tol=args.tolerance,abs_tol=args.tolerance) and logged >= previous.get(cid,0)-args.tolerance
                    previous[cid] = logged
                    local.append(dict(**meta,round=t,client_id=cid,num_samples=n,sample_rate=q,steps=steps,logged_epsilon=logged,reconstructed_epsilon=reconstructed,absolute_error=abs(logged-reconstructed),verified=ok,common_epsilon=epsilon(sigma,q,steps,delta) if ok else None, original_batches=schedule['original_batches'], private_batches=schedule['private_batches'], sampler_rate=schedule['sampler_rate'], accountant_rate=q, steps_per_round=epochs*schedule['private_batches'], cumulative_steps=steps, batch_count_difference=schedule['batch_count_difference'], opacus_version=schedule['opacus_version']))
            audit.extend(local)
            if not all(x['verified'] for x in local):
                raise ValueError('Reconstruction mismatch; inspect accounting_audit.csv')
            clients.extend(local)
            run_rounds = []
            for r in history:
                rows = [x for x in local if x['round']==r['round']]
                vals = [x['common_epsilon'] for x in rows]
                worst = max(rows,key=lambda x:x['common_epsilon'])
                record = dict(**meta,round=r['round'],max_epsilon=max(vals),min_epsilon=min(vals),mean_epsilon=mean(vals),weighted_mean_epsilon=sum(x['common_epsilon']*x['num_samples'] for x in rows)/sum(sizes.values()),epsilon_gap=max(vals)-min(vals),worst_client=worst['client_id'],logged_max_epsilon=r['maximum_client_epsilon'])
                record.update({f'validation_{k}':v for k,v in r.get('validation',{}).items() if isinstance(v,(int,float))})
                run_rounds.append(record)
            rounds.extend(run_rounds)
            summaries.append(dict(**run_rounds[-1],best_round=d.get('best_round'),status='verified'))
            if app and len(sizes)==5 and alpha==0.5 and d.get('seed')==42 and d.get('mu')==0.01 and d['rounds']==10 and sigma==1.2:
                for noise in [0.6,0.8,1.0,1.2,1.5,2.0,3.0]:
                    schedules = [derive_privacy_schedule(n, batch) for n in sizes.values()]
                    vals = [epsilon(noise, s['accountant_rate'], d['rounds'] * epochs * s['private_batches'], delta) for s in schedules]
                    sensitivity.append(dict(run=path.stem,sigma=noise,max_epsilon=max(vals),mean_epsilon=mean(vals),common_delta=delta,accounting_only=True))
            print('VERIFIED',path.name)
        except Exception as exc:
            summaries.append(dict(run=path.stem,status='failed',error=str(exc)))
            print('FAILED',path.name,exc)
    for name, rows in [('accounting_audit',audit),('client_privacy_metrics',clients),('round_privacy_metrics',rounds),('experiment_privacy_summary',summaries),('noise_sensitivity',sensitivity)]:
        write_csv(out/f'{name}.csv',rows)
    (out/'privacy_summary.json').write_text(json.dumps(dict(common_delta=delta,verified_runs=sum(x['status']=='verified' for x in summaries),failed_runs=sum(x['status']=='failed' for x in summaries),scope='conditional training-update accounting; not full pipeline DP'),indent=2))
    print('Outputs:',out)
    if any(x['status'] == 'failed' for x in summaries):
        raise SystemExit(1)

if __name__=='__main__':
    main()