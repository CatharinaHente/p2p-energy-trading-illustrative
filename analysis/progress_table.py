"""Progress overview: what ran, for which structure and day.

    python progress_table.py      -> figures/progress.png (+ totals on stdout)

Rows: every structure (network, N, graph, price profile). Columns: the 36 batch days.
Cell colour = deepest stage that day reached (from the files on disk):
    batch      centralized.json (+ no_trade, fairness)            v-GNE and no-trade
    lean       fair_gne/1h/fgne_lean        selected SW, NBS, MM
    anchors    fgne_anchors or fgne_grid    + KS, SW w/o losers, TW (exact)
    pool       fgne_grid                    + sampled GNE pool (rings + explore)
Marks: dot = ADMM run (distributed.json); star = full trial pipeline (fair_gne/1h/fgne);
orange outline = running now (ps); dashed outline = queued in logs/hyp_run.sh.
"""
import re
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
S = ROOT / 'structures'
LOGS = ROOT / 'logs'
STAGES = ['missing', 'batch', 'lean', 'anchors', 'pool']
COLOR = {'missing': '#ffffff', 'batch': '#e8e8e8', 'lean': '#b9d3ec', 'anchors': '#5b9bd5',
         'pool': '#123e73'}
INK, MUTE = '#1a1a1a', '#6b6b6b'


def sname(net, n, tr, k, py):
    return f'{net}_{n}_{tr}' + (k if tr == 'knn' else '') + ('' if str(py) == '2016' else f'_p{py}')


def structures():
    def key(s):
        m = re.match(r'(\w+?)_(\d+)_(cyclic|knn\d+)(?:_p(\d+))?$', s)
        return (m.group(1), int(m.group(2)), m.group(3) != 'cyclic', int(m.group(4) or 2016))
    return sorted([p.name for p in S.iterdir() if p.is_dir() and re.match(r'.+_\d+_(cyclic|knn)', p.name)],
                  key=key)


def day_state(d):
    b = d / 'fair_gne' / '1h'
    if (b / 'fgne_grid' / 'result.json').exists():
        st = 'pool'
    elif (b / 'fgne_anchors' / 'result.json').exists():
        st = 'anchors'
    elif (b / 'fgne_lean' / 'result.json').exists():
        st = 'lean'
    elif (d / 'centralized.json').exists():
        st = 'batch'
    else:
        st = 'missing'
    return st, (d / 'distributed.json').exists(), (b / 'fgne').is_dir()


def running():
    out = subprocess.run(['ps', '-Ao', 'command'], capture_output=True, text=True).stdout
    run = set()
    for line in out.splitlines():
        if 'grid_search.py' not in line or 'python' not in line:
            continue
        a = dict(re.findall(r'--([\w-]+) (\S+)', line))
        s = sname(a['network'], a['n'], a.get('trading', 'cyclic'), a.get('k', ''),
                  a.get('price-year', 2016))
        run.add((s, int(a['date-index'])))
    return run


def queued():
    q = set()
    for f in ('hyp_N16_jobs.txt', 'hyp_N32_jobs.txt', 'anchors_rest_jobs.txt'):
        p = LOGS / f
        if p.exists():
            for line in p.read_text().split('\n'):
                if line.strip():
                    net, n, tr, k, py, d = line.split()
                    q.add((sname(net, n, tr, k, py), int(d)))
    for n in (16, 32):                      # last step of hyp_run.sh: full grid (pool), one day
        q.add((f'ieee33_{n}_cyclic', 16))
    return q


def main():
    rows = structures()
    dates = sorted(x.name for x in (S / rows[0] / 'results').iterdir() if x.name.startswith('20'))
    R, Q = running(), queued()
    grid = {}
    for s in rows:
        ds = sorted(x for x in (S / s / 'results').iterdir() if x.name.startswith('20'))
        grid[s] = [day_state(d) for d in ds]
    nr, nc = len(rows), 36
    cw, rh = .26, .19
    fig = plt.figure(figsize=(4.2 + nc * cw + 4.4, 1.9 + nr * rh))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-16, nc + 17)
    ax.set_ylim(nr + 6.5, -1.5)
    ax.axis('off')
    # header: months
    for m in range(12):
        ax.text(3 * m + 1.5, -.6, ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep',
                                   'Oct', 'Nov', 'Dec'][m], ha='center', fontsize=8.5, color=INK)
        if m:
            ax.plot([3 * m, 3 * m], [0, nr], c='white', lw=1.6, zorder=3)
    ax.text(-15.8, -.6, 'structure', fontsize=8.5, color=MUTE)
    hdr = ['batch', 'ADMM', 'lean', 'anch.', 'pool']
    for k, h in enumerate(hdr):
        ax.text(nc + 1.2 + 3.1 * k, -.6, h, fontsize=8.5, color=MUTE)
    totals = {h: [0, 0] for h in hdr}
    prev = None
    for i, s in enumerate(rows):
        g = s.split('_')[0] + '_' + s.split('_')[1]
        if prev and g != prev:
            ax.plot([-16, nc + 17], [i, i], c='#bbbbbb', lw=.8)
        prev = g
        ax.text(-15.8, i + .5, s, va='center', fontsize=7.2, color=INK, family='monospace')
        cnt = dict(batch=0, ADMM=0, lean=0, anch=0, pool=0)
        for j, (st, admm, full) in enumerate(grid[s]):
            ax.add_patch(Rectangle((j + .06, i + .08), .88, .84, fc=COLOR[st], ec='none'))
            if admm:
                ax.plot(j + .5, i + .5, 'o', ms=2.2, c='#f4a259' if st == 'pool' else INK)
            if full:
                ax.plot(j + .5, i + .5, '*', ms=7, c='#f4a259', mec='white', mew=.4)
            if (s, j) in R:
                ax.add_patch(Rectangle((j + .02, i + .04), .96, .92, fc='none', ec='#e8590c', lw=1.6))
            elif ((s, j) in Q and STAGES.index(st) < 3) or (
                    s in ('ieee33_16_cyclic', 'ieee33_32_cyclic') and j == 16 and st != 'pool'):
                ax.add_patch(Rectangle((j + .06, i + .08), .88, .84, fc='none', ec='#e8590c',
                                       lw=.9, ls=(0, (2, 1.5))))
            cnt['batch'] += st != 'missing'
            cnt['ADMM'] += admm
            cnt['lean'] += STAGES.index(st) >= 2
            cnt['anch'] += STAGES.index(st) >= 3
            cnt['pool'] += st == 'pool'
        for k, (h, v) in enumerate(cnt.items()):
            den = 36 if h in ('batch', 'ADMM') else 12
            frac = v / den
            ax.text(nc + 1.2 + 3.1 * k, i + .5, f'{v}/{den}' if h != 'pool' or v else '–',
                    va='center', fontsize=7, color=INK if frac >= 1 else ('#b03a2e' if v == 0 and h in ('lean', 'anch') else MUTE),
                    fontweight='bold' if frac >= 1 else 'normal')
            totals[hdr[k]][0] += v
            totals[hdr[k]][1] += den
    # legend
    y = nr + 1.2
    items = [('batch', 'batch only (v-GNE, no trade)'), ('lean', 'lean f-GNE: SW, NBS, MM'),
             ('anchors', '+ exact KS, SW w/o losers, TW'), ('pool', '+ sampled GNE pool')]
    x = -15.8
    for st, lab in items:
        ax.add_patch(Rectangle((x, y), .88, .84, fc=COLOR[st], ec='#cccccc', lw=.5))
        ax.text(x + 1.3, y + .45, lab, va='center', fontsize=8.5)
        x += 13.5
    y += 1.5
    x = -15.8
    ax.plot(x + .45, y + .45, 'o', ms=3, c=INK)
    ax.text(x + 1.3, y + .45, 'ADMM (distributed) run', va='center', fontsize=8.5)
    ax.plot(x + 13.5 + .45, y + .45, '*', ms=8, c='#f4a259')
    ax.text(x + 14.8, y + .45, 'full trial pipeline (MM spectrum, frontier, samples)', va='center', fontsize=8.5)
    ax.add_patch(Rectangle((x + 40.5, y + .04), .9, .9, fc='none', ec='#e8590c', lw=1.6))
    ax.text(x + 41.8, y + .45, 'running now', va='center', fontsize=8.5)
    ax.add_patch(Rectangle((x + 49, y + .04), .9, .9, fc='none', ec='#e8590c', lw=.9, ls=(0, (2, 1.5))))
    ax.text(x + 50.3, y + .45, 'queued (logs/hyp_run.sh)', va='center', fontsize=8.5)
    y += 1.6
    tot = '   '.join(f'{h}: {a}/{b} days ({100 * a / b:.0f} %)' for h, (a, b) in totals.items())
    ax.text(-15.8, y + .45, 'Totals  ' + tot + '   (lean / anchors / pool counted against the 12 monthly days)',
            fontsize=8.5, color=INK)
    from datetime import datetime
    ax.text(-15.8, -1.3, f'Progress by structure and day — state on disk {datetime.now():%Y-%m-%d %H:%M}',
            fontsize=12, fontweight='bold', color=INK)
    out = HERE / 'figures' / 'progress.png'
    fig.savefig(out, dpi=170, bbox_inches='tight', facecolor='white')
    print('saved', out)
    for h, (a, b) in totals.items():
        print(f'{h:6s} {a:5d} / {b:5d}')
    print('running:', sorted(R))


if __name__ == '__main__':
    main()
