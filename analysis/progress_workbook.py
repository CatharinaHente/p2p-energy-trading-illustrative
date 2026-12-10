"""Progress map as a workbook: every structure, every run type, every one of the 36 days.

    python progress_workbook.py     -> progress_<YYYY-MM-DD>.xlsx (next to this script)

Sheets
    Map      one row per (structure, run); one column per batch day; cell = status code
    Summary  done / planned per run type and N (formulas over Map)
    Flags    every result that exists but has a problem, with the reason
    Legend   run types (what they target, where they are written), status codes, rules
Status codes: ✓ done · ! exists but flagged · ✗ planned day, missing · R running now ·
Q queued (logs/hyp_run.sh) · · not in the plan (blank pale cell)
"Planned" = all 36 days for the batch, the 12 monthly days (7th/14th/21st -> 14th; lv3 15th,
...) for every fairness run; ADMM is a validation run without a day plan (green where it ran).
"""
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
S = ROOT / 'structures'
LOGS = ROOT / 'logs'
MONTHLY = set(range(1, 36, 3))          # day index 1, 4, ..., 34 = the middle day of each month
GAP_MM, GAP_CURVE = 1e-2, 1e-5          # MM certified gap (EUR) / threshold-curve dual gap

RUNS = [  # key, label, colour, targets, produced by, file
    ('batch', 'Batch (centralized)', 'D9D9D9', 'v-GNE (= social optimum), no trade, fairness '
     'metrics; 48 h horizon, 30 min', 'batch_sweep.py', 'centralized / no_trade / fairness.json'),
    ('admm', 'ADMM (distributed)', 'BFBFBF', 'validation: distributed result = centralized',
     'batch_sweep.py (distributed)', 'distributed.json'),
    ('lean_SW', 'f-GNE lean: SW', 'DDEBF7', 'v-GNE of the 24 h / 1 h game (reference for PoF/PoO)',
     'batch_fgne.py --plan monthly_all', 'fair_gne/1h/fgne_lean'),
    ('lean_NBS', 'f-GNE lean: NBS', 'DDEBF7', 'Nash bargaining GNE (dual, certified)',
     'batch_fgne.py', 'fair_gne/1h/fgne_lean'),
    ('lean_MM', 'f-GNE lean: MM', 'DDEBF7', f'max-min (MMloss) GNE; flagged if certified gap > '
     f'{GAP_MM} EUR', 'batch_fgne.py', 'fair_gne/1h/fgne_lean'),
    ('KS', 'Anchor: KS', 'E2D9F3', 'Kalai-Smorodinsky GNE, exact (fgne.solve_ks)',
     'grid_search.py --anchors-only', 'fair_gne/1h/fgne_anchors (or fgne_grid)'),
    ('SW_IR', 'Anchor: SW w/o losers', 'E2D9F3', 'max welfare s.t. nobody below no trade, exact',
     'grid_search.py --anchors-only', 'fgne_anchors / fgne_grid'),
    ('TW_half', 'Anchor: TW ½τ_MM', 'E2D9F3', 'threshold welfare, tau = half the MM worst-off gain',
     'grid_search.py --anchors-only', 'fgne_anchors / fgne_grid (curve)'),
    ('TW_MM', 'Anchor: TW τ_MM', 'E2D9F3', 'threshold welfare, tau = MM worst-off gain',
     'grid_search.py --anchors-only', 'fgne_anchors / fgne_grid (curve)'),
    ('pool', 'GNE pool (spectrum)', 'FCE4D6', 'sampled GNEs: rings around the v-GNE + Sobol '
     'explore (the set to choose from)', 'grid_search.py (no --anchors-only)', 'fgne_grid'),
    ('explore', 'Weight sweep (pilot)', 'FCE4D6', '553 weight vectors: grid, lines, clouds',
     'explore_weights.py', 'fgne_explore'),
    ('var', 'Var search', 'FCE4D6', 'min-variance GNE by weight search', 'var_search.py', 'fgne_var'),
    ('full', 'Full trial pipeline', 'FFF2CC', 'Hall MM, a1 scaling, frontier, samples (old '
     'pipeline, one day)', 'run_fgne.py (full)', 'fair_gne/1h/fgne'),
]
STATUS = {  # code: (fill, font colour, meaning)
    '✓': ('63BE7B', '000000', 'done and verified'),
    '!': ('FFC000', '000000', 'result exists but flagged (see Flags)'),
    '✗': ('F8696B', 'FFFFFF', 'planned day, no result'),
    'R': ('ED7D31', 'FFFFFF', 'running now'),
    'Q': ('FFEB84', '000000', 'queued in logs/hyp_run.sh'),
    '·': ('F7F7F7', 'BFBFBF', 'not in the plan for this run'),
}
FONT = 'Arial'


def sname(net, n, tr, k, py):
    return f'{net}_{n}_{tr}' + (k if tr == 'knn' else '') + ('' if str(py) == '2016' else f'_p{py}')


def parse(s):
    m = re.match(r'(\w+?)_(\d+)_(cyclic|knn\d+)(?:_p(\d+))?$', s)
    return m.group(1), int(m.group(2)), m.group(3), int(m.group(4) or 2016)


def structures():
    names = [p.name for p in S.iterdir() if p.is_dir() and re.match(r'.+_\d+_(cyclic|knn\d+)', p.name)]
    return sorted(names, key=lambda s: (parse(s)[0], parse(s)[1], parse(s)[2] != 'cyclic', parse(s)[3]))


def running():
    out = subprocess.run(['ps', '-Ao', 'command'], capture_output=True, text=True).stdout
    run = set()
    for line in out.splitlines():
        if 'grid_search.py' in line and 'python' in line:
            a = dict(re.findall(r'--([\w-]+) (\S+)', line))
            run.add((sname(a['network'], a['n'], a.get('trading', 'cyclic'), a.get('k', ''),
                           a.get('price-year', 2016)), int(a['date-index']), '--anchors-only' in line))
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
    pool_q = {('ieee33_16_cyclic', 16), ('ieee33_32_cyclic', 16)}   # last step of hyp_run.sh
    return q, pool_q


def load(p):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def day_status(d):
    """{run: (code, reason)} for one day folder, from the files alone."""
    b = d / 'fair_gne' / '1h'
    st = {}
    have = [(d / f).exists() for f in ('centralized.json', 'no_trade.json', 'fairness.json')]
    st['batch'] = ('✓', '') if all(have) else (('!', 'batch files incomplete') if any(have) else ('✗', ''))
    st['admm'] = ('✓', '') if (d / 'distributed.json').exists() else ('·', '')
    L = load(b / 'fgne_lean' / 'result.json') if (b / 'fgne_lean' / 'result.json').exists() else None
    pts = {p['name']: p for p in L['points']} if L else {}
    for key, name in (('lean_SW', 'SW'), ('lean_NBS', 'NBS'), ('lean_MM', 'MMloss')):
        p = pts.get(name)
        if p is None:
            st[key] = ('✗', 'missing in lean result' if L else '')
            continue
        ok = p.get('verification', {}).get('is_GNE', False)
        why = '' if ok else 'not verified as GNE'
        if name == 'MMloss' and (p.get('mm_certified_gap') or 0) > GAP_MM:
            why = f"MM certified gap {p['mm_certified_gap']:.3g} EUR (min gain {p['min_gain']:.3g})"
        if name == 'NBS' and (p.get('nbs_certified_gap') or 0) > 1e-6:
            why = f"NBS certified gap {p['nbs_certified_gap']:.3g}"
        st[key] = ('!' if why else '✓', why)
    af = next((b / x / 'result.json' for x in ('fgne_grid', 'fgne_anchors')
               if (b / x / 'result.json').exists()), None)
    A = load(af) if af else None
    if A:
        an = A['anchors']
        for key in ('KS', 'SW_IR'):
            p = an.get(key)
            ok = p is not None and p.get('is_GNE', False) and abs(p.get('gap', 0) or 0) < GAP_CURVE
            st[key] = ('✓', '') if ok else ('!', 'not verified' if p else 'missing in anchors result')
        n = max((int(c['name'].split('_')[1]) for c in A.get('curve', [])), default=0)
        byk = {int(c['name'].split('_')[1]): c for c in A.get('curve', [])}
        for key, k in (('TW_half', n // 2), ('TW_MM', n)):
            c = byk.get(k)
            if c is None:
                st[key] = ('!', 'curve point missing')
            elif c.get('failed') or 'gains' not in c:
                st[key] = ('!', f"curve point failed ({c.get('failed', 'no gains')})")
            elif abs(c.get('gap', 0)) >= GAP_CURVE:
                st[key] = ('!', f"dual gap {c['gap']:.3g}")
            elif min(c['gains']) - c['tau'] < -1e-4:
                st[key] = ('!', f"misses its own threshold: min gain - tau = {min(c['gains']) - c['tau']:.3g} EUR")
            else:
                st[key] = ('✓', '')
    else:
        for key in ('KS', 'SW_IR', 'TW_half', 'TW_MM'):
            st[key] = ('✗', '')
    G = load(b / 'fgne_grid' / 'result.json') if (b / 'fgne_grid' / 'result.json').exists() else None
    if G:
        n_ok = sum(1 for p in G['points'] if not p.get('failed') and p.get('is_GNE', True))
        st['pool'] = ('✓', f'{n_ok} GNEs')
    else:
        st['pool'] = ('✗', '')
    st['explore'] = ('✓', '') if (b / 'fgne_explore' / 'result.json').exists() else ('✗', '')
    st['var'] = ('✓', '') if (b / 'fgne_var' / 'result.json').exists() else ('✗', '')
    st['full'] = ('✓', '') if (b / 'fgne').is_dir() else ('✗', '')
    return st


def own_check():
    """{(structure, date, run key): reason} from own_criterion_check.csv (if present)."""
    f = HERE / 'own_criterion_check.csv'
    if not f.exists():
        return {}
    import pandas as pd
    D = pd.read_csv(f)
    D = D[D.loses & ~D.rule.str.startswith('TW_')]      # TW: threshold misses handled per day
    key = {'SW': 'lean_SW', 'NBS': 'lean_NBS', 'MM': 'lean_MM', 'KS': 'KS', 'SW_IR': 'SW_IR'}
    return {(r.structure, r.date, key[r.rule]):
            f'beaten on its own criterion by {r.best_other_name} (margin {r.margin:.3g})'
            for r in D.itertuples()}


def build():
    now = datetime.now()
    rows = structures()
    dates = sorted(x.name for x in (S / rows[0] / 'results').iterdir() if x.name.startswith('20'))
    R, (Q, PQ) = running(), queued()
    OWN = own_check()
    wb = Workbook()
    ws = wb.active
    ws.title = 'Map'
    f = lambda **k: Font(name=FONT, size=k.pop('size', 9), **k)    # noqa: E731
    thin = Side(style='thin', color='FFFFFF')
    sep = Side(style='medium', color='808080')
    center = Alignment(horizontal='center', vertical='center')

    ws['A1'] = f'Progress map — state on disk {now:%Y-%m-%d %H:%M}'
    ws['A1'].font = f(size=13, bold=True)
    ws['A2'] = ('Rows: structure × run. Columns: the 36 batch days (network-specific dates shifted '
                '+0/+1/+2/+3 days; header shows the ieee33 date). Codes: ✓ done · ! flagged · '
                '✗ planned, missing · R running · Q queued · · not planned. See Legend and Flags.')
    ws['A2'].font = f(italic=True, color='595959')
    H = 4
    head = ['structure', 'network', 'N', 'graph', 'price', 'run', 'targets', 'planned', 'done ✓',
            'flagged !', 'missing ✗', 'running/queued']
    first_day = len(head) + 1
    for j, h in enumerate(head, 1):
        c = ws.cell(H, j, h)
        c.font = f(bold=True)
        c.fill = PatternFill('solid', fgColor='EDEDED')
        c.alignment = Alignment(horizontal='center', vertical='bottom', wrap_text=True)
    for j, dt in enumerate(dates):
        c = ws.cell(H, first_day + j, dt[5:])
        c.font = f(bold=True, size=8, color='C00000' if j in MONTHLY else '000000')
        c.alignment = Alignment(text_rotation=90, horizontal='center')
        c.fill = PatternFill('solid', fgColor='FFE5E5' if j in MONTHLY else 'EDEDED')
        ws.cell(H - 1, first_day + j, ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug',
                                       'Sep', 'Oct', 'Nov', 'Dec'][j // 3] if j % 3 == 0 else None
                ).font = f(bold=True, size=8)
    last_day = first_day + len(dates) - 1
    dl, dr = get_column_letter(first_day), get_column_letter(last_day)
    flags = []
    r = H + 1
    for s in rows:
        net, n, gr, py = parse(s)
        ds = sorted(x for x in (S / s / 'results').iterdir() if x.name.startswith('20'))
        day = [day_status(d) for d in ds]
        for j, d in enumerate(ds):
            for (ss, dd, kk), why in OWN.items():
                if ss == s and dd == d.name and day[j][kk][0] in '✓!':
                    old = day[j][kk][1]
                    day[j][kk] = ('!', (old + '; ' if old else '') + why)
        for k, (key, label, col, target, *_rest) in enumerate(RUNS):
            vals = [net, n, gr, py, label, target]
            for j, v in enumerate([s] + vals, 1):
                c = ws.cell(r, j, v)
                c.font = f(bold=(j == 1 and k == 0))
                c.fill = PatternFill('solid', fgColor=col)
            planned = 36 if key == 'batch' else (0 if key == 'admm' else len(MONTHLY & set(range(len(ds)))))
            ws.cell(r, 8, planned)
            rq = 0
            for j in range(len(ds)):
                code, why = day[j][key]
                if code == '✗' and key not in ('batch',) and j not in MONTHLY:
                    code = '·'
                anchor_run = key in ('KS', 'SW_IR', 'TW_half', 'TW_MM')
                if anchor_run and code == '✗':
                    if any((s, j) == (a, b) for a, b, _ in R):
                        code = 'R'
                    elif (s, j) in Q:
                        code = 'Q'
                if key == 'pool' and code == '✗' and (s, j) in PQ:
                    code = 'Q'
                rq += code in 'RQ'
                c = ws.cell(r, first_day + j, code)
                c.alignment = center
                c.font = f(size=8)
                c.border = Border(left=thin, right=thin, top=thin, bottom=thin)
                if why and code == '!':
                    flags.append((s, ds[j].name, label, why))
            ws.cell(r, 9, f'=COUNTIF({dl}{r}:{dr}{r},"✓")')
            ws.cell(r, 10, f'=COUNTIF({dl}{r}:{dr}{r},"!")')
            ws.cell(r, 11, f'=COUNTIF({dl}{r}:{dr}{r},"✗")')
            ws.cell(r, 12, f'=COUNTIF({dl}{r}:{dr}{r},"R")+COUNTIF({dl}{r}:{dr}{r},"Q")')
            for j in range(8, 13):
                ws.cell(r, j).font = f()
                ws.cell(r, j).alignment = center
            if k == 0:
                for j in range(1, last_day + 1):
                    ws.cell(r, j).border = Border(top=sep, left=ws.cell(r, j).border.left,
                                                  right=ws.cell(r, j).border.right,
                                                  bottom=ws.cell(r, j).border.bottom)
            r += 1
    last = r - 1
    rng = f'{dl}{H + 1}:{dr}{last}'
    for code, (fill, fc, _) in STATUS.items():
        ws.conditional_formatting.add(rng, CellIsRule(operator='equal', formula=[f'"{code}"'],
                                                      fill=PatternFill('solid', fgColor=fill),
                                                      font=Font(name=FONT, size=8, color=fc, bold=code != '·')))
    widths = {1: 22, 2: 8, 3: 5, 4: 8, 5: 6, 6: 22, 7: 44, 8: 7, 9: 7, 10: 7, 11: 7, 12: 9}
    for j, w in widths.items():
        ws.column_dimensions[get_column_letter(j)].width = w
    for j in range(first_day, last_day + 1):
        ws.column_dimensions[get_column_letter(j)].width = 3.2
    ws.row_dimensions[H].height = 42
    ws.freeze_panes = ws.cell(H + 1, first_day)
    ws.auto_filter.ref = f'A{H}:{dr}{last}'

    # ── Summary (formulas over Map) ─────────────────────────────────────────────────────────
    sm = wb.create_sheet('Summary')
    sm['A1'] = f'Done / planned per run type and N — {now:%Y-%m-%d}'
    sm['A1'].font = f(size=13, bold=True)
    sm['A2'] = ('Formulas over Map (SUMIFS on the run label and N). "done" counts ✓ only; '
                'flagged (!) results are counted separately.')
    sm['A2'].font = f(italic=True, color='595959')
    Ns = sorted({parse(s)[1] for s in rows})
    hdr = ['run', 'targets'] + [x for n in Ns for x in (f'N={n} done', f'N={n} flagged', f'N={n} planned')] + \
          ['all done', 'all planned', 'done %']
    for j, h in enumerate(hdr, 1):
        c = sm.cell(4, j, h)
        c.font = f(bold=True)
        c.fill = PatternFill('solid', fgColor='EDEDED')
        c.alignment = Alignment(horizontal='center', wrap_text=True)
    for i, (key, label, col, target, *_r) in enumerate(RUNS, 5):
        sm.cell(i, 1, label).fill = PatternFill('solid', fgColor=col)
        sm.cell(i, 2, target)
        j = 3
        for n in Ns:
            for colL in ('I', 'J', 'H'):
                sm.cell(i, j, f'=SUMIFS(Map!{colL}:{colL},Map!F:F,$A{i},Map!C:C,{n})')
                j += 1
        sm.cell(i, j, f'=SUMIFS(Map!I:I,Map!F:F,$A{i})')
        sm.cell(i, j + 1, f'=SUMIFS(Map!H:H,Map!F:F,$A{i})')
        L1, L2 = get_column_letter(j), get_column_letter(j + 1)
        c = sm.cell(i, j + 2, f'=IF({L2}{i}=0,"–",{L1}{i}/{L2}{i})')
        c.number_format = '0%'
        for jj in range(1, j + 3):
            sm.cell(i, jj).font = f(size=10)
    sm.column_dimensions['A'].width = 24
    sm.column_dimensions['B'].width = 60
    for j in range(3, len(hdr) + 1):
        sm.column_dimensions[get_column_letter(j)].width = 9
    sm.cell(5 + len(RUNS) + 1, 1, 'Planned = 36 days (batch) or the 12 monthly days (fairness runs); '
            'ADMM has no plan.').font = f(italic=True, color='595959')

    # ── Flags ───────────────────────────────────────────────────────────────────────────────
    fl = wb.create_sheet('Flags')
    fl['A1'] = f'Results that exist but are flagged — {now:%Y-%m-%d} ({len(flags)} entries)'
    fl['A1'].font = f(size=13, bold=True)
    for j, h in enumerate(['structure', 'date', 'run', 'reason'], 1):
        c = fl.cell(3, j, h)
        c.font = f(bold=True)
        c.fill = PatternFill('solid', fgColor='EDEDED')
    for i, row in enumerate(sorted(flags), 4):
        for j, v in enumerate(row, 1):
            fl.cell(i, j, v).font = f(size=10)
    for j, w in enumerate([22, 12, 24, 70], 1):
        fl.column_dimensions[get_column_letter(j)].width = w
    fl.freeze_panes = 'A4'
    fl.auto_filter.ref = f'A3:D{3 + len(flags)}'

    # ── Legend ──────────────────────────────────────────────────────────────────────────────
    lg = wb.create_sheet('Legend')
    lg['A1'] = f'Legend — {now:%Y-%m-%d %H:%M}'
    lg['A1'].font = f(size=13, bold=True)
    for j, h in enumerate(['run', 'targets', 'produced by', 'written to'], 1):
        c = lg.cell(3, j, h)
        c.font = f(bold=True)
        c.fill = PatternFill('solid', fgColor='EDEDED')
    for i, (key, label, col, target, script, out) in enumerate(RUNS, 4):
        for j, v in enumerate([label, target, script, out], 1):
            c = lg.cell(i, j, v)
            c.font = f(size=10)
            c.alignment = Alignment(wrap_text=True, vertical='top')
        lg.cell(i, 1).fill = PatternFill('solid', fgColor=col)
    r0 = 5 + len(RUNS)
    lg.cell(r0, 1, 'status codes').font = f(bold=True)
    for i, (code, (fill, fc, meaning)) in enumerate(STATUS.items(), r0 + 1):
        c = lg.cell(i, 1, code)
        c.fill = PatternFill('solid', fgColor=fill)
        c.font = Font(name=FONT, size=10, color=fc, bold=True)
        c.alignment = center
        lg.cell(i, 2, meaning).font = f(size=10)
    r1 = r0 + len(STATUS) + 2
    notes = [
        'Plan: batch = 36 days per structure (7th/14th/21st of every month, shifted per network); '
        'fairness runs = the 12 monthly days (column headers in red).',
        'Days with S_v-GNE <= 0.05 EUR (mostly February) are excluded later in the analysis '
        '(fair_metrics.py) but still count as done here.',
        f'MM flagged when mm_certified_gap > {GAP_MM} EUR (STATUS caveat 4); TW flagged when the '
        f'curve point failed or its dual gap >= {GAP_CURVE}.',
        'Anchors-only runs (fgne_anchors) compute KS, SW w/o losers and TW exactly but no GNE pool; '
        'the selection is exact, not chosen from a computed spectrum (STATUS caveat 16 draft).',
        'Running = grid_search.py processes found by ps at build time; queued = jobs listed in '
        'logs/hyp_N16_jobs.txt, hyp_N32_jobs.txt, anchors_rest_jobs.txt and the two pool runs at the '
        'end of logs/hyp_run.sh. N=32 knn jobs that ended without result are not retried by the chain '
        'but still appear as Q.',
        'Own-criterion check (own_criterion_check.py): every rule is scored on its own criterion '
        'against all computed GNEs of the day (other rules, curve points, pool); a selection beaten '
        'by > 1e-6 is flagged. TW points are flagged when they miss their own threshold by > 1e-4 EUR.',
        'Rebuild: python analysis/own_criterion_check.py && python analysis/progress_workbook.py '
        '(reads the files on disk, no computation).',
    ]
    lg.cell(r1, 1, 'notes').font = f(bold=True)
    for i, t in enumerate(notes, r1 + 1):
        c = lg.cell(i, 1, t)
        c.font = f(size=10)
        lg.merge_cells(start_row=i, start_column=1, end_row=i, end_column=4)
        c.alignment = Alignment(wrap_text=True, vertical='top')
        lg.row_dimensions[i].height = 30
    for j, w in enumerate([24, 60, 34, 40], 1):
        lg.column_dimensions[get_column_letter(j)].width = w

    out = HERE / f'progress_{now:%Y-%m-%d}.xlsx'
    wb.save(out)
    print('saved', out, '| rows', last - H, '| flags', len(flags))
    return out


if __name__ == '__main__':
    build()
