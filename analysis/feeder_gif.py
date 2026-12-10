"""Animated feeder drawing for slides (GIF), same drawing as the 'P2P Study Networks' page:
feeder tree from the substation (left) to the feeder ends (right), buses grey, prosumers coloured
by type, trading links as curved arcs. Consecutive states cross-fade.

    python feeder_gif.py                      -> figures/feeder_<network>.gif, one per network
    python feeder_gif.py --seq lv3            -> only one network

Data: figures/feeder_data.json (networks, populations, trading graphs; extracted from the page,
which was generated from network.py, populations/, trading.py).
"""
import argparse
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / 'figures' / 'feeder_data.json').read_text())

BG, FG, MUTED, WIRE, TRADE = '#ffffff', '#17211e', '#5c6a66', '#9aa8a4', '#0b6e8a'
CAT = [('Residential ++', '#c2410c', 'PV + BESS + HP + EV'),
       ('Residential --', '#7c3aed', 'EV'),
       ('Residential PV only', '#ca8a04', 'PV + BESS'),
       ('Residential HP only', '#0f766e', 'heat pump'),
       ('Residential nothing', '#64748b', 'demand only'),
       ('Commercial', '#2563eb', 'office, restaurant, facility')]
NET_LABEL = {'ieee33': 'IEEE 33-bus', 'lv3': 'SimBench LV rural', 'lv5': 'SimBench LV semi-urban',
             'lv6': 'SimBench LV urban'}
TR_LABEL = {'cyclic': 'cyclic trading graph', 'knn': 'k-nearest-neighbour trading graph (k = N/4)'}
W_PX, H_PX, DPI = 1600, 900, 100

SEQUENCES = {   # one per network: grow N with cyclic trading, then kNN (k = N/4)
    net: [(net, n, 'cyclic') for n in (4, 8, 16, 32)] + [(net, n, 'knn') for n in (8, 16, 32)]
    for net in ('ieee33', 'lv3', 'lv5', 'lv6')}


def cat_colour(name):
    return next((c for n, c, _ in CAT if n == name), CAT[-1][1])


def render(net, n, tr):
    """One state as an RGB array (W_PX x H_PX)."""
    G = D['networks'][net]
    pop = D['populations'][f'{net}_{n}']
    edges = D['graphs'][f'{net}_{n}_{tr}']
    max_depth = max(nd[1] for nd in G['nodes'])
    rows = max(G['leaves'], 4)
    # drawing box in pixels (y down), stretched to the slide instead of fixed row height
    x0, x1, y0, y1 = 60, W_PX - 60, 165, H_PX - 125
    X = lambda d: x0 + d * (x1 - x0) / max_depth                       # noqa: E731
    row_h = min((y1 - y0) / (rows - 1), 150)
    top = y0 + ((y1 - y0) - row_h * (rows - 1)) / 2
    Y = lambda s: top + s * row_h                                       # noqa: E731
    P = {b: (X(d), Y(s)) for b, d, s, *_ in G['nodes']}

    fig = plt.figure(figsize=(W_PX / DPI, H_PX / DPI), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_PX); ax.set_ylim(H_PX, 0); ax.axis('off')
    for u, v in G['branches']:
        (xa, ya), (xb, yb) = P[u], P[v]
        xm = (xa + xb) / 2
        ax.plot([xa, xm, xm, xb], [ya, ya, yb, yb], c=WIRE, lw=1.6, solid_joinstyle='miter', zorder=1)
    bx = np.array([P[b][0] for b in P if b]); by = np.array([P[b][1] for b in P if b])
    ax.scatter(bx, by, s=9, c=WIRE, zorder=2, lw=0)
    ax.scatter(*P[0], s=110, c=FG, zorder=3, lw=0)
    ax.text(P[0][0] - 4, P[0][1] + 26, 'substation', color=MUTED, fontsize=12, family='monospace')
    pp = [P[p['bus']] for p in pop]
    lw_e, al_e = (2.2, .65) if len(edges) <= 40 else (1.1, .35)   # dense kNN at N = 32
    for a, b in edges:
        (xa, ya), (xb, yb) = pp[a], pp[b]
        mx, my, dx, dy = (xa + xb) / 2, (ya + yb) / 2, xb - xa, yb - ya
        L = np.hypot(dx, dy) or 1
        bend = min(130, 0.22 * L) + 12
        path = MPath([(xa, ya), (mx - dy / L * bend, my + dx / L * bend), (xb, yb)],
                     [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3])
        ax.add_patch(PathPatch(path, fc='none', ec=TRADE, lw=lw_e, alpha=al_e, zorder=4))
    r = 15 if n <= 8 else 12 if n <= 16 else 10
    for k, p in enumerate(pop):
        ax.scatter(*pp[k], s=(2 * r) ** 2 * 0.6, c=cat_colour(p['name']), edgecolor=BG, lw=2.2, zorder=5)
        if n <= 16:
            ax.text(pp[k][0], pp[k][1] - r - 6, f'P{k + 1}', ha='center', va='bottom', fontsize=11,
                    color=FG, zorder=6, fontweight='bold')
    ax.text(60, 62, NET_LABEL[net], fontsize=30, color=FG, fontweight='bold', va='center')
    ax.text(60, 108, f'N = {n} prosumers  ·  {TR_LABEL[tr]}  ·  {len(edges)} trading links  ·  '
            f'{G["buses"]} buses', fontsize=17, color=MUTED, va='center')
    hs = [Line2D([], [], ls='', marker='o', ms=12, mfc=c, mec=BG, label=f'{nm}') for nm, c, _ in CAT]
    hs += [Line2D([], [], c=TRADE, lw=2.5, alpha=.7, label='trading link'),
           Line2D([], [], c=WIRE, lw=1.8, marker='o', ms=4, mfc=WIRE, label='feeder line / bus')]
    fig.legend(handles=hs, loc='lower center', ncol=4, frameon=False, fontsize=13,
               bbox_to_anchor=(.5, .01), handletextpad=.4, columnspacing=2.0, labelcolor=FG)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=DPI, facecolor=BG)
    plt.close(fig)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert('RGB'), dtype=np.float32)


def make_gif(states, out, hold_ms=2200, fade_frames=8, fade_ms=60, scale=1.0):
    imgs = [render(*s) for s in states]
    frames, durations = [], []
    for i, a in enumerate(imgs):
        frames.append(a); durations.append(hold_ms)
        b = imgs[(i + 1) % len(imgs)]
        white = np.full_like(a, 255.0)      # fade out to near-white, then in: no overlapping text
        h = fade_frames // 2
        for u in np.linspace(0, .9, h + 1)[1:]:
            frames.append((1 - u) * a + u * white); durations.append(fade_ms)
        for u in np.linspace(.9, 0, h + 1)[1:-1]:
            frames.append((1 - u) * b + u * white); durations.append(fade_ms)
    pil = [Image.fromarray(f.clip(0, 255).astype(np.uint8)) for f in frames]
    if scale != 1.0:
        pil = [p.resize((int(W_PX * scale), int(H_PX * scale)), Image.LANCZOS) for p in pil]
    # one shared palette from the held frames keeps colours steady (no dithering flicker)
    held = [p for p, d in zip(pil, durations) if d == hold_ms]
    pal = Image.fromarray(np.vstack([np.asarray(p) for p in held])).quantize(
        colors=255, method=Image.Quantize.MEDIANCUT)
    lut = np.array(pal.getpalette()[:768], dtype=int).reshape(-1, 3)
    q = [p.quantize(palette=pal, dither=Image.Dither.NONE) for p in pil]
    lut[q[0].getpixel((2, 2))] = 255         # the background's palette entry -> exact white
    for x in q:
        x.putpalette(lut.astype(np.uint8).ravel().tolist())
    q[0].save(out, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True,
              disposal=1)
    print('saved', out, f'{len(q)} frames, {out.stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', choices=list(SEQUENCES), nargs='*', default=list(SEQUENCES))
    ap.add_argument('--hold', type=int, default=2200, help='ms per state')
    ap.add_argument('--scale', type=float, default=1.0, help='output size factor (1 = 1600x900)')
    a = ap.parse_args()
    for name in a.seq:
        make_gif(SEQUENCES[name], HERE / 'figures' / f'feeder_{name}.gif', hold_ms=a.hold, scale=a.scale)
