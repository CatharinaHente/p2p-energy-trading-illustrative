"""Lean f-GNE batch over a sample of days (SW, MMloss, NBS per day; run_fgne.py --lean).

The full pipeline (Hall MM, a_1 scaling, frontier, samples) stays a per-day case study
(run_fgne.py). For PoF / PoO across the study a sampled panel is enough. Plans:

    monthly_all all 84 structures x the middle analysis day of every month (12 days)
    base_all  cyclic, 2016 prices, all networks, N = 4..32, all 36 days
    everything all 84 structures x 36 days
    core      cyclic, 2016 prices, all networks, N = 4, 8, 16, one day per month   (12 days)
    n32       cyclic, 2016 prices, all networks, N = 32, one day per season       (4 days)
    factors   ieee33 + lv5, N = 8, 16, knn and 2020/2024 prices, one day per season
    custom    from the command-line filters

    python batch_fgne.py --plan core --dry-run          # list jobs + time estimate
    python batch_fgne.py --plan core                    # run (skips finished days)
    python batch_fgne.py --plan custom --networks lv3 --n 8 --days 1 19 --res 1h

Each job is a separate process (python run_fgne.py --lean ...), log in
strategic_GNE_selection/_logs/batch_fgne/. Finished results are skipped, so the batch can be
stopped and resumed, or spread over several nights (--max-hours).
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
LOGS = HERE / '_logs' / 'batch_fgne'
NETWORK_ERRORS = ('token.gurobi.com', 'Could not resolve host', 'license', 'License')

NETWORKS = ['ieee33', 'lv3', 'lv5', 'lv6']
KNN_K = {8: 2, 16: 4, 32: 8}                       # same as batch_sweep.py
MONTHLY = [3 * m + 1 for m in range(12)]           # 2nd base day of every month
SEASONAL = [1, 10, 19, 28]                         # Jan, Apr, Jul, Oct (2nd base day)
# lean seconds per day, from the 2016-06-14 ieee33 cyclic trials (build + SW + MMloss + NBS)
EST_S = {'1h': {4: 15, 8: 45, 16: 75, 32: 300}, '0p5h': {4: 35, 8: 70, 16: 220, 32: 1100}}

ALL_DAYS = list(range(36))
PLANS = {
    'monthly_all': dict(networks=NETWORKS, n=[4, 8, 16, 32], trading=['cyclic', 'knn'],
                        price=[2016, 2020, 2024], days=MONTHLY),
    'base_all': dict(networks=NETWORKS, n=[4, 8, 16, 32], trading=['cyclic'], price=[2016],
                     days=ALL_DAYS),
    'everything': dict(networks=NETWORKS, n=[4, 8, 16, 32], trading=['cyclic', 'knn'],
                       price=[2016, 2020, 2024], days=ALL_DAYS),
    'core': dict(networks=NETWORKS, n=[4, 8, 16], trading=['cyclic'], price=[2016], days=MONTHLY),
    'n32': dict(networks=NETWORKS, n=[32], trading=['cyclic'], price=[2016], days=SEASONAL),
    'factors': dict(networks=['ieee33', 'lv5'], n=[8, 16], trading=['cyclic', 'knn'],
                    price=[2016, 2020, 2024], days=SEASONAL),
}


def jobs(plan, res):
    import config
    out = []
    for net in plan['networks']:
        dates = config.analysis_dates(net)
        for n in plan['n']:
            for tr in plan['trading']:
                if tr == 'knn' and n not in KNN_K:
                    continue
                k = KNN_K.get(n, 3)
                for py in plan['price']:
                    for d in plan['days']:
                        s = config.structure_name(net, n, tr, py) if tr == 'cyclic' else \
                            f"{net}_{n}_knn{k}{config.price_label(py)}"
                        path = (ROOT / config.RESULTS / s / 'results' / dates[d] / 'fair_gne'
                                / res / 'fgne_lean' / 'result.json')
                        out.append(dict(network=net, n=n, trading=tr, k=k, price=py, didx=d,
                                        date=dates[d], structure=s, path=path,
                                        est=EST_S[res][n]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', choices=[*PLANS, 'custom'], default='core')
    ap.add_argument('--networks', nargs='+', default=NETWORKS)
    ap.add_argument('--n', nargs='+', type=int, default=[4, 8, 16])
    ap.add_argument('--trading', nargs='+', default=['cyclic'])
    ap.add_argument('--price', nargs='+', type=int, default=[2016])
    ap.add_argument('--days', nargs='+', type=int, default=MONTHLY, help='indices 0..35')
    ap.add_argument('--res', choices=['1h', '0p5h'], default='1h')
    ap.add_argument('--max-hours', type=float, default=None, help='stop starting new jobs after')
    ap.add_argument('--workers', type=int, default=1, help='parallel jobs')
    ap.add_argument('--threads', type=int, default=None, help='Gurobi threads per job')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    plan = PLANS.get(a.plan) or dict(networks=a.networks, n=a.n, trading=a.trading,
                                     price=a.price, days=a.days)
    J = jobs(plan, a.res)
    todo = [j for j in J if not j['path'].exists()]
    est = sum(j['est'] for j in todo) / 3600
    print(f'plan {a.plan} res {a.res}: {len(J)} jobs, {len(J) - len(todo)} done, '
          f'{len(todo)} to run, estimate {est:.1f} h')
    if a.dry_run:
        for j in todo:
            print(f"  {j['structure']:24s} {j['date']}  ~{j['est']} s")
        return
    LOGS.mkdir(parents=True, exist_ok=True)
    # small N first, so many structures have results early; days interleaved across structures
    todo.sort(key=lambda j: (j['n'], j['didx'], j['network'], j['trading'], j['price']))
    threads = a.threads or max(1, (os.cpu_count() or 2) // a.workers)
    env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'P2P_GRB_THREADS': str(threads)}
    t_start = time.time()
    running, done = {}, 0
    queue = list(todo)
    while queue or running:
        while queue and len(running) < a.workers and not (
                a.max_hours and time.time() - t_start > 3600 * a.max_hours):
            j = queue.pop(0)
            log = LOGS / f"{j['structure']}_{j['date']}_{a.res}.log"
            cmd = [sys.executable, str(HERE / 'run_fgne.py'), '--lean', '--network', j['network'],
                   '--n', str(j['n']), '--trading', j['trading'], '--k', str(j['k']),
                   '--price-year', str(j['price']), '--date-index', str(j['didx']),
                   '--res', a.res]
            fh = open(log, 'w')
            running[subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE,
                                     env=env)] = (j, fh, time.time())
        if not running:
            print('max-hours reached; rerun the same command to continue')
            break
        time.sleep(1)
        for proc in [p for p in running if p.poll() is not None]:
            j, fh, t0 = running.pop(proc)
            fh.close()
            rc = proc.returncode
            log = LOGS / f"{j['structure']}_{j['date']}_{a.res}.log"
            if rc != 0 and any(k in log.read_text() for k in NETWORK_ERRORS):
                # web licence (WLS) needs internet: wait and requeue instead of failing
                print(f"  licence/network error on {j['structure']} {j['date']}; "
                      f"requeued, waiting 120 s", flush=True)
                queue.append(j)
                time.sleep(120)
                continue
            done += 1
            print(f"[{done}/{len(todo)}] {j['structure']} {j['date']}: "
                  f"{'ok' if rc == 0 else f'FAILED rc={rc}'} {time.time() - t0:.0f} s "
                  f"(elapsed {(time.time() - t_start) / 3600:.2f} h)", flush=True)

if __name__ == '__main__':
    main()
