"""Batch over run_day.py. Skips finished days; stop any time and run the same command again.

    python batch_runs.py --plan main --dry-run
    python batch_runs.py --plan main --workers 3

Plans (N = 4, 8, 16; 4 networks; prices 2016/2020/2024), in this order:
    pool   pool market, 12 monthly days
    main   pool, then cyclic and knn, 12 monthly days
    all36  as main, all 36 days: first the 14th of every month, then the 7th and 21st
Logs: _logs/batch_runs/<job>.log. Windows: the PC is kept awake while the batch runs.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from run_day import NETWORKS, finished, out_path  # noqa: E402

LOGS = HERE / '_logs' / 'batch_runs'
MONTHLY = [3 * m + 1 for m in range(12)]


def jobs(plan, ns, prices):
    import config
    if plan == 'all36':                                      # the 12 monthly days of every case first
        return jobs('main', ns, prices) + jobs('rest', ns, prices)
    days = [d for d in range(36) if d not in MONTHLY] if plan == 'rest' else MONTHLY
    out = []
    for market in ['pool'] if plan == 'pool' else ['pool', 'cyclic', 'knn']:
        for n in ns:
            if market == 'knn' and n < 8:
                continue
            for price in prices:
                for nets in ([[x] for x in NETWORKS] if market == 'knn' else [NETWORKS]):
                    dates = config.analysis_dates(nets[0])
                    todo = [d for d in days
                            if not all(finished(out_path(x, n, market, price, dates[d])) for x in nets)]
                    out.append(dict(n=n, market=market, price=price, nets=nets, todo=todo, days=len(days), days_list=days))
    return out


def keep_awake(on):
    if os.name == 'nt':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', choices=['pool', 'main', 'all36'], default='main')
    ap.add_argument('--n', type=int, nargs='+', default=[4, 8, 16])
    ap.add_argument('--price', type=int, nargs='+', default=[2016, 2020, 2024])
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    J = jobs(a.plan, a.n, a.price)
    total, todo = sum(j['days'] * len(j['nets']) for j in J), [j for j in J if j['todo']]
    left = sum(len(j['todo']) * len(j['nets']) for j in todo)
    print(f'plan {a.plan}: {total} structure-days, {total - left} done, {left} left in {len(todo)} jobs', flush=True)
    if a.dry_run:
        for j in todo:
            print(f"  N={j['n']:<2} {j['market']:6} {j['price']} {'+'.join(j['nets']):22} {len(j['todo'])} days")
        return 0
    LOGS.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'PYTHONUTF8': '1', 'OMP_NUM_THREADS': '1',
           'OPENBLAS_NUM_THREADS': '1'}
    running, bad, done, t0 = {}, 0, 0, time.time()
    keep_awake(True)
    try:
        queue = list(todo)
        while queue or running:
            while queue and len(running) < a.workers:
                j = queue.pop(0)
                name = f"{'rest' if len(j['days_list']) == 24 else 'main'}_N{j['n']}_{j['market']}_{j['price']}_{'all' if len(j['nets']) > 1 else j['nets'][0]}"
                fh = open(LOGS / f'{name}.log', 'a', encoding='utf8')
                cmd = [sys.executable, str(HERE / 'run_day.py'), '--n', str(j['n']), '--market', j['market'],
                       '--price', str(j['price']), '--networks', *j['nets'], '--days', *map(str, j['todo'])]
                running[subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE, env=env)] = (
                    name, fh, time.time())
            time.sleep(1)
            for p in [p for p in running if p.poll() is not None]:
                name, fh, t = running.pop(p)
                fh.close(); done += 1; bad += p.returncode != 0
                print(f"[{done}/{len(todo)}] {name}: {'ok' if p.returncode == 0 else 'FAILED DAYS, see log'} "
                      f'{(time.time() - t) / 60:.1f} min (elapsed {(time.time() - t0) / 3600:.2f} h)', flush=True)
    finally:
        keep_awake(False)
        for p in running:                                    # interrupted: finished days are on disk
            p.terminate()
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
