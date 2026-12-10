"""Slide picture: the ieee33 N = 8 community (DER, agents, P2P market), vertical, schematic.

    python setting_picture.py      # -> figures/setting_ieee33_8.{png,svg}

Feeder drawn schematically (trunk + the three laterals that carry prosumers), houses where the
prosumers sit, their DER as icons, and the cyclic trading graph as dashed links.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import panel as P  # noqa: E402

INK, ACCENT, MUTE = '#14213D', '#D9822B', '#8A93A6'
WALL, ROOF = '#FFFDF8', '#3E4A61'
COL = dict(pv='#2F5D9E', bess='#2A9D8F', hp='#C8553D', ev='#3D6FB6')
plt.rcParams['font.family'] = ['Helvetica Neue', 'DejaVu Sans']

# schematic position of each prosumer's house (centre of the wall), keyed by bus
POS = {5: (-1.8, -5.6), 11: (-1.8, -8.7), 17: (0.0, -11.0),          # trunk
       20: (3.0, -2.7), 21: (1.8, -5.9),                              # lateral at bus 1
       23: (-3.0, -3.3),                                              # lateral at bus 2
       30: (4.9, -8.9), 32: (3.6, -11.0)}                             # lateral at bus 5
FEEDER = [[(0, 0.2), (0, -10.3)],                                     # trunk, ends at bus 17
          [(0, -1.0), (1.8, -1.0), (1.8, -5.3)],                      # buses 18-21
          [(0, -1.8), (-3.0, -1.8), (-3.0, -2.7)],                    # buses 22-24
          [(0, -7.3), (3.6, -7.3), (3.6, -10.4)]]                     # buses 25-32
TAPS = {5: (0, -5.6), 11: (0, -8.7), 20: (1.8, -2.7), 30: (3.6, -8.9)}  # side connections


def house(ax, x, y, pv, commercial):
    w, h = (1.25, 1.05) if commercial else (1.05, 0.7)
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=WALL, ec=INK, lw=1.6, zorder=4))
    if commercial:
        ax.add_patch(Rectangle((x - w / 2 - .05, y + h / 2), w + .1, .1, fc=ROOF, ec=INK, lw=1.2, zorder=4))
        for i in range(3):
            for j in range(2):
                ax.add_patch(Rectangle((x - .45 + i * .34, y - .05 - j * .32), .2, .2, fc='#DCE3EE',
                                       ec='none', zorder=5))
        if pv:
            for i in range(3):
                ax.add_patch(Polygon([(x - .5 + i * .36, y + h / 2 + .1), (x - .22 + i * .36, y + h / 2 + .1),
                                      (x - .27 + i * .36, y + h / 2 + .3), (x - .55 + i * .36, y + h / 2 + .3)],
                                     fc=COL['pv'], ec=WALL, lw=.8, zorder=6))
    else:
        top = y + h / 2
        ax.add_patch(Polygon([(x - w / 2 - .12, top), (x, top + .55), (x + w / 2 + .12, top)],
                             fc=ROOF, ec=INK, lw=1.4, zorder=4))
        ax.add_patch(Rectangle((x - .12, y - h / 2), .24, .38, fc=ROOF, ec='none', zorder=5))
        if pv:  # panel on the right roof slope
            ax.add_patch(Polygon([(x + .08, top + .40), (x + .5, top + .09), (x + .62, top + .15),
                                  (x + .2, top + .47)], fc=COL['pv'], ec=WALL, lw=.8, zorder=6))
    return h


def icon(ax, kind, x, y, s=.36):
    c = COL[kind]
    if kind == 'bess':
        ax.add_patch(FancyBboxPatch((x - s * .35, y - s * .5), s * .7, s, boxstyle='round,pad=0.01,rounding_size=0.04',
                                    fc=c, ec='none', zorder=6))
        ax.add_patch(Rectangle((x - s * .15, y + s * .5), s * .3, s * .1, fc=c, ec='none', zorder=6))
        ax.plot([x - s * .15, x + s * .15], [y, y], c=WALL, lw=1.5, zorder=7)
        ax.plot([x, x], [y - s * .15, y + s * .15], c=WALL, lw=1.5, zorder=7)
    elif kind == 'hp':
        ax.add_patch(FancyBboxPatch((x - s * .5, y - s * .45), s, s * .9, boxstyle='round,pad=0.01,rounding_size=0.05',
                                    fc=c, ec='none', zorder=6))
        ax.add_patch(Circle((x, y), s * .3, fc='none', ec=WALL, lw=1.4, zorder=7))
        ax.plot([x - s * .3, x + s * .3], [y, y], c=WALL, lw=1, zorder=7)
        ax.plot([x, x], [y - s * .3, y + s * .3], c=WALL, lw=1, zorder=7)
    elif kind == 'ev':
        ax.add_patch(FancyBboxPatch((x - s * .75, y - s * .2), s * 1.5, s * .4, boxstyle='round,pad=0.01,rounding_size=0.08',
                                    fc=c, ec='none', zorder=6))
        ax.add_patch(Polygon([(x - s * .4, y + s * .2), (x - s * .2, y + s * .48), (x + s * .3, y + s * .48),
                              (x + s * .5, y + s * .2)], fc=c, ec='none', zorder=6))
        for dx in (-.42, .42):
            ax.add_patch(Circle((x + dx * s, y - s * .22), s * .16, fc=INK, ec=WALL, lw=1, zorder=7))
    elif kind == 'pv':
        ax.add_patch(Polygon([(x - s * .45, y - s * .3), (x + s * .3, y - s * .3), (x + s * .5, y + s * .3),
                              (x - s * .25, y + s * .3)], fc=c, ec=WALL, lw=.8, zorder=6))
        ax.plot([x - s * .1, x + s * .1], [y - s * .3, y + s * .3], c=WALL, lw=.8, zorder=7)


def main():
    pop = P.population('ieee33', 8)
    fig, ax = plt.subplots(figsize=(7.2, 11))
    ax.set_xlim(-4.2, 6.2); ax.set_ylim(-13.9, 1.4); ax.set_aspect('equal'); ax.axis('off')

    # feeder
    for line in FEEDER:
        xs, ys = zip(*line)
        ax.plot(xs, ys, c=INK, lw=3, solid_capstyle='round', zorder=2)
    for b, (tx, ty) in TAPS.items():
        hx, hy = POS[b]
        ax.plot([tx, hx], [ty, hy], c=INK, lw=1.6, zorder=2)
        ax.add_patch(Circle((tx, ty), .09, fc=INK, zorder=3))
    for x in (-0.13, 0.13):         # substation
        ax.add_patch(Circle((x, 0.62), .32, fc='none', ec=INK, lw=2, zorder=3))
    ax.text(0.6, 0.62, 'grid', va='center', fontsize=15, color=INK)

    # P2P market: cyclic trading graph over the prosumer order
    centres = [POS[p['bus']] for p in pop]
    for i in range(len(pop)):
        a, b = centres[i], centres[(i + 1) % len(pop)]
        ax.add_patch(FancyArrowPatch(a, b, connectionstyle='arc3,rad=0.18', arrowstyle='-',
                                     color=ACCENT, lw=2.2, ls=(0, (4, 3)), alpha=.85, zorder=1, shrinkA=6, shrinkB=6))

    # prosumers and their DER
    for p in pop:
        x, y = POS[p['bus']]
        commercial = not p['demand_profile'].startswith('H0')
        h = house(ax, x, y, p['pv_capacity_kwp'] > 0, commercial)
        kinds = [k for k, on in (('bess', p['bess_kwh'] > 0), ('hp', p['has_hp']), ('ev', bool(p['ev_type']))) if on]
        for k, kind in enumerate(kinds):
            icon(ax, kind, x - .42 * (len(kinds) - 1) + .84 * k, y - h / 2 - .42)

    # legend
    ly = -12.7
    for kind, label, lx in (('pv', 'PV', -3.7), ('bess', 'battery', -2.1), ('hp', 'heat pump', 0.3),
                            ('ev', 'EV', 3.3)):
        icon(ax, kind, lx, ly, s=.42)
        ax.text(lx + .42, ly, label, va='center', fontsize=14, color=INK)
    ly -= .85
    ax.plot([-3.95, -3.35], [ly] * 2, c=INK, lw=3, solid_capstyle='round')
    ax.text(-3.2, ly, 'distribution feeder', va='center', fontsize=14, color=INK)
    ax.plot([0.15, 0.95], [ly] * 2, c=ACCENT, lw=2.2, ls=(0, (4, 3)))
    ax.text(1.1, ly, 'P2P trade (cyclic graph)', va='center', fontsize=14, color=INK)

    out = HERE / 'figures' / 'setting_ieee33_8'
    for ext in ('png', 'svg'):
        fig.savefig(f'{out}.{ext}', dpi=220, bbox_inches='tight', transparent=True)
    print('saved', out.with_suffix('.png'), out.with_suffix('.svg'))


if __name__ == '__main__':
    main()
