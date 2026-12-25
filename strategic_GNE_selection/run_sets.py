"""Sensitivity to WHO is in the community, and to who trades with whom (N = 8).

    python run_sets.py --dry-run        list of jobs
    python run_sets.py --list           composition of every draw, ring orders
    python run_sets.py --workers 3      waits until batch_runs.py --plan all36 is complete, then runs
    python run_sets.py --now            does not wait

Experiments (12 monthly days x prices 2016/2020/2024, all rules, 48 h / 30 min as run_day.py):
    set01..set20  pool. 8 prosumers drawn without replacement from 33: the N = 32 population + the
                  office with workplace EV (only in N = 4/8/16). HP profiles: seed 42, in draw order.
    ord01..ord10  ring. The 8 standard prosumers, only the order around the ring changes.
Reference: ieee33_8_pool and ieee33_8_cyclic in structures_v2.
Network: ieee33 only (no limit active in the main campaign; each point is still checked).
Results: structures_v2_sets/<label>/<structure>/results/<date>/. Resumes: same command again.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]

OUT = 'structures_v2_sets'
N, N_SETS, N_ORDERS = 8, 20, 10
PRICES = [2016, 2020, 2024]
DAYS = [3 * m + 1 for m in range(12)]
SETS = [f'set{i:02d}' for i in range(1, N_SETS + 1)]
ORDERS = [f'ord{i:02d}' for i in range(1, N_ORDERS + 1)]


def candidates():
    """33 distinct prosumers with 33 distinct labels; the office shares bus 11 with one household."""
    from populations.ieee33 import _PROSUMER_SCENARIOS as P
    office = [p for p in P[16] if p['name'] == 'Office building']
    assert len(P[32]) == 32 and len(office) == 1
    return [dict(p) for p in P[32]] + [dict(office[0])]


def draw(label):
    """8 indices into candidates(); fixed by the label."""
    import numpy as np
    return sorted(np.random.default_rng(1000 + int(label[3:])).choice(33, N, replace=False).tolist())


def drawn_population(label):
    pop, used = [], set()
    for p in (candidates()[i] for i in draw(label)):
        if p['bus'] in used:                                 # office and household both at bus 11
            p['bus'] = next(b for b in range(1, 33) if b not in used and b != 11)
        used.add(p['bus']); pop.append(p)
    # a moved prosumer may collide with a later one
    while len({p['bus'] for p in pop}) < N:
        seen = set()
        for p in pop:
            if p['bus'] in seen:
                p['bus'] = next(b for b in range(1, 33) if b not in {q['bus'] for q in pop})
            seen.add(p['bus'])
    return pop


def ring(label):
    """Ring order: the first ORDERS rings that differ from each other and from the standard ring."""
    import numpy as np

    def edges(o):
        return sorted((min(a, b), max(a, b)) for a, b in zip(o, o[1:] + o[:1]))
    rng, seen, k = np.random.default_rng(2000), [edges(list(range(N)))], int(label[3:])
    while len(seen) <= k:
        o = rng.permutation(N).tolist()
        if edges(o) not in seen:
            seen.append(edges(o))
    return seen[k]


def job_env(label, price):
    market = 'pool' if label.startswith('set') else 'cyclic'
    return market, dict(P2P_RESULTS=f'{OUT}/{label}', P2P_NETWORK='ieee33', P2P_N=str(N), P2P_TRADING=market,
                        P2P_PRICE_YEAR=str(price))


def out_file(label, price, day):
    import config
    from run_day import structure
    market, _ = job_env(label, price)
    return ROOT / OUT / label / structure('ieee33', N, market, price) / 'results' / config.analysis_dates('ieee33')[day] / 'market.json'


def worker(label, price, days):
    market, env = job_env(label, price)
    os.environ.update(env)                                   # before config is imported
    import run_day
    import scenarios as S
    if label.startswith('set'):
        pop = drawn_population(label)
        S._PROSUMERS = pop
        S._load_population = lambda topology, n: [dict(p) for p in pop]
    else:
        S.make_trading_edges = lambda buses: ring(label)
    return run_day.run(N, market, price, days, ['ieee33'])


def jobs(labels):
    from run_day import finished
    return [(x, p, todo) for x in labels for p in PRICES
            if (todo := [d for d in DAYS if not finished(out_file(x, p, d))])]


def main_left():
    from batch_runs import jobs as main_jobs
    return sum(len(j['todo']) * len(j['nets']) for j in main_jobs('all36', [4, 8, 16], PRICES))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--one'); ap.add_argument('--price', type=int); ap.add_argument('--days', type=int, nargs='+')
    ap.add_argument('--labels', nargs='+', default=SETS + ORDERS)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--dry-run', action='store_true'); ap.add_argument('--list', action='store_true')
    ap.add_argument('--now', action='store_true')
    a = ap.parse_args()
    if a.one:
        return 1 if worker(a.one, a.price, a.days) else 0
    if a.list:
        for x in SETS:
            P = drawn_population(x)
            print(f"{x}  PV {sum(p['pv_capacity_kwp'] for p in P):3.0f} kWp  BESS {sum(p['bess_kwh'] for p in P):3.0f} kWh  "
                  f"HP {sum(p['has_hp'] for p in P)}  EV {sum(bool(p['ev_profile']) for p in P)}  " + ', '.join(p['name'] for p in P))
        for x in ORDERS:
            print(x, ring(x))
        return 0
    from batch_runs import LOGS, keep_awake
    J = jobs(a.labels)
    print(f'{len(a.labels)} labels, {len(a.labels) * 36} days, {sum(len(j[2]) for j in J)} left in {len(J)} jobs', flush=True)
    if a.dry_run:
        return 0
    keep_awake(True)
    logs = LOGS.parent / 'run_sets'
    logs.mkdir(parents=True, exist_ok=True)
    running, bad, done = {}, 0, 0
    try:
        while not a.now and (left := main_left()):
            print(f'{time.strftime("%H:%M")} waiting for the main campaign: {left} structure-days left', flush=True)
            time.sleep(600 if left > 6 else 60)
        queue = list(J)
        while queue or running:
            while queue and len(running) < a.workers:
                x, p, todo = queue.pop(0)
                fh = open(logs / f'{x}_{p}.log', 'a', encoding='utf8')
                cmd = [sys.executable, str(Path(__file__).resolve()), '--one', x, '--price', str(p), '--days', *map(str, todo)]
                env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'PYTHONUTF8': '1', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
                running[subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE, env=env)] = (f'{x} {p}', fh, time.time())
            time.sleep(1)
            for q in [q for q in running if q.poll() is not None]:
                name, fh, t = running.pop(q)
                fh.close(); done += 1; bad += q.returncode != 0
                print(f"{time.strftime('%H:%M')} [{done}/{len(J)}] {name}: {'ok' if q.returncode == 0 else 'FAILED DAYS, see log'} "
                      f'{(time.time() - t) / 60:.1f} min', flush=True)
    finally:
        keep_awake(False)
        for q in running:
            q.terminate()
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
