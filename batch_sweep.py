"""batch_sweep.py — run batch_main.py over the scenario grid.

Each scenario (network × population × price year × trading graph) runs in its
own process: config.py picks up P2P_* environment variables, so nothing has
to be edited between runs. batch_main.py skips dates that already have
results, so the sweep can be stopped and restarted at any time.

Waves (see the analysis plan):
    1 — N = 4 (cyclic only), 8 (cyclic, kNN with k = 2)   [kNN: k = N/4]
    2 — N = 16     (kNN with k = 4)
    3 — N = 32     (kNN with k = 8), only if computationally feasible
Every wave: networks ieee33, lv3, lv5, lv6 · prices 2016, 2020, 2024 ·
trading graphs cyclic, kNN · 36 analysis days (3 per month → seasons).

Order: all of N = 4 first, then N = 8, so the smaller cases finish early.

Logs: structures/<structure>/sweep.log (stdout of batch_main.py).

Usage:
    python batch_sweep.py                  # wave 1, 2 parallel jobs
    python batch_sweep.py --wave 2 --jobs 3
    python batch_sweep.py --status         # progress table, runs nothing
    python batch_sweep.py --dry-run        # list scenarios, runs nothing
    python batch_sweep.py --cases centralized distributed  # add the ADMM check
    python batch_sweep.py --networks lv3 --prices 2024 --max-dates 1  # smoke test
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402  (only for names/dates; scenarios run in subprocesses)

WAVES = {1: (4, 8), 2: (16,), 3: (32,)}
KNN_K = {4: 1, 8: 2, 16: 4, 32: 8}   # k = N/4 (constant density); N = 4 kNN is skipped
TRADINGS = ('cyclic', 'knn')
SKIP_TRADINGS = {4: ('knn',)}   # kNN at N = 4 is (nearly) the ring or complete graph


# ══════════════════════════════════════════════════════════════════════════════
# Scenario grid
# ══════════════════════════════════════════════════════════════════════════════

def scenario_env(network, n, trading, price_year):
    env = {'P2P_NETWORK': network, 'P2P_N': str(n),
           'P2P_TRADING': trading, 'P2P_PRICE_YEAR': str(price_year)}
    if trading == 'knn':
        env['P2P_K'] = str(KNN_K[n])
    return env


def structure_of(env):
    """Folder name of a scenario, computed exactly as config.py does."""
    k_old = config.K_NEIGHBOURS
    try:
        config.K_NEIGHBOURS = int(env.get('P2P_K', k_old))
        return config.structure_name(env['P2P_NETWORK'], int(env['P2P_N']),
                                     env['P2P_TRADING'], int(env['P2P_PRICE_YEAR']))
    finally:
        config.K_NEIGHBOURS = k_old


def grid(sizes, networks, prices, tradings):
    out = []
    for n in sizes:
        for network in networks:
            for price_year in prices:
                for trading in tradings:
                    if trading in SKIP_TRADINGS.get(n, ()):
                        continue
                    env = scenario_env(network, n, trading, price_year)
                    out.append((structure_of(env), env))
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Progress
# ══════════════════════════════════════════════════════════════════════════════

def progress(structure, network, cases):
    """(dates done, infeasible, total) — a date is done when all cases + fairness exist."""
    dates = config.analysis_dates(network)
    res = ROOT / config.RESULTS / structure / 'results'
    done = infeasible = 0
    for d in dates:
        if (res / d / 'infeasible.json').exists():
            infeasible += 1
        elif all((res / d / f'{c}.json').exists() for c in [*cases, 'fairness']):
            done += 1
    return done, infeasible, len(dates)


def print_status(scenarios, cases):
    total_done = total = 0
    print(f"{'structure':32s} {'done':>6s} {'infeas':>7s}")
    for name, env in scenarios:
        done, inf, n = progress(name, env['P2P_NETWORK'], cases)
        total_done += done + inf
        total += n
        flag = 'ok' if done + inf == n else ''
        print(f"{name:32s} {done:3d}/{n:<3d} {inf:7d}  {flag}")
    print(f"\n{total_done}/{total} scenario-days finished "
          f"({len(scenarios)} scenarios)")


# ══════════════════════════════════════════════════════════════════════════════
# Runner
# ══════════════════════════════════════════════════════════════════════════════

def run_one(name, env, cases, max_dates):
    log = ROOT / config.RESULTS / name / 'sweep.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    full_env = {**os.environ, **env, 'P2P_CASES': ','.join(cases),
                'PYTHONUNBUFFERED': '1'}
    if max_dates:
        full_env['P2P_MAX_DATES'] = str(max_dates)
    t0 = time.time()
    with log.open('a') as fh:
        fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  {env}  cases={cases}\n")
        fh.flush()
        rc = subprocess.run([sys.executable, str(ROOT / 'batch_main.py')],
                            cwd=ROOT, env=full_env, stdout=fh,
                            stderr=subprocess.STDOUT).returncode
    return name, rc, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--wave', type=int, default=1, choices=sorted(WAVES))
    ap.add_argument('--sizes', type=int, nargs='+', help='override the wave sizes')
    ap.add_argument('--networks', nargs='+', default=list(config.NETWORKS))
    ap.add_argument('--prices', type=int, nargs='+', default=list(config.PRICE_YEARS))
    ap.add_argument('--tradings', nargs='+', default=list(TRADINGS))
    ap.add_argument('--cases', nargs='+', default=['centralized'],
                    help='centralized (default); add distributed for the ADMM check')
    ap.add_argument('--jobs', type=int, default=2, help='scenarios run in parallel')
    ap.add_argument('--max-dates', type=int, default=0,
                    help='only the first k dates per scenario (smoke test)')
    ap.add_argument('--retries', type=int, default=3, help='retry rounds for failed scenarios')
    ap.add_argument('--retry-wait', type=float, default=10, help='minutes before each retry')
    ap.add_argument('--status', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    sizes = args.sizes or WAVES[args.wave]
    scenarios = grid(sizes, args.networks, args.prices, args.tradings)

    if args.status:
        print_status(scenarios, args.cases)
        return
    if args.dry_run:
        for name, env in scenarios:
            print(f"{name:32s} {env}")
        print(f"\n{len(scenarios)} scenarios")
        return

    todo = [(name, env) for name, env in scenarios
            if args.max_dates
            or sum(progress(name, env['P2P_NETWORK'], args.cases)[:2])
            < len(config.analysis_dates(env['P2P_NETWORK']))]
    print(f"{len(scenarios)} scenarios, {len(todo)} to run, "
          f"{args.jobs} parallel, cases={args.cases}")

    t0 = time.time()
    failed = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_one, name, env, args.cases,
                               args.max_dates)
                   for name, env in todo]
        for k, fut in enumerate(as_completed(futures), 1):
            name, rc, dt = fut.result()
            done, inf, n = progress(name, dict(todo)[name]['P2P_NETWORK'], args.cases)
            state = 'ok' if rc == 0 else f'FAILED (exit {rc}, see sweep.log)'
            print(f"[{k}/{len(todo)}] {name:32s} {done}/{n} days, {inf} infeasible, "
                  f"{dt/60:.1f} min  {state}   (elapsed {(time.time()-t0)/3600:.2f} h)",
                  flush=True)
            if rc != 0:
                failed.append(name)

    # Retry failures (e.g. network blip: Gurobi WLS token, price/weather download)
    for attempt in range(1, args.retries + 1):
        if not failed:
            break
        print(f"\nRetry {attempt}/{args.retries} of {len(failed)} failed scenarios "
              f"in {args.retry_wait} min ...", flush=True)
        time.sleep(60 * args.retry_wait)
        retry, failed = failed, []
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for name, rc, dt in pool.map(
                    lambda nm: run_one(nm, dict(todo)[nm], args.cases, args.max_dates),
                    retry):
                done, inf, n = progress(name, dict(todo)[name]['P2P_NETWORK'], args.cases)
                print(f"  {name:32s} {done}/{n} days  "
                      f"{'ok' if rc == 0 else f'FAILED (exit {rc})'}", flush=True)
                if rc != 0:
                    failed.append(name)

    print()
    print_status(scenarios, args.cases)
    if failed:
        print(f"\nFailed: {failed}")


if __name__ == '__main__':
    main()
