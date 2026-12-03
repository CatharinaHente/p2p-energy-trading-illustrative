# analysis/

| file | content |
|---|---|
| `00_overview.ipynb` | all structures: economic gap (by N, season, price year, trade graph), efficiency / IR vs N, seasonality, paired factor effects, who loses, compact fairness, heatmap, trade volume and line loading |
| `01–04_network_<net>.ipynb` | one per network, same template: headline table, gap grid (N × graph × price), seasons, individual prosumers, grid use, f-GNE results |
| `05_gne.ipynb` | f-GNE selection: trial day (all points, certificates, Hall MM, a₁ scaling, Fig. 3, GNE-set breadth) and the monthly panel (PoF, PoO, gap by selected GNE, factors) |
| `panel.py` | data layer: `load_panel()` (batch results, cached in `_cache/`), `load_fgne()`, metric definitions, plot helpers |
| `build_notebooks.py` | writes all notebooks; edit cells here so the network notebooks stay identical |
| `STATUS.md` | what works, what is partial, open problems |

```bash
python analysis/build_notebooks.py                       # rewrite notebooks (no outputs)
python analysis/build_notebooks.py --execute             # rewrite + run
python -c "import sys; sys.path.insert(0,'analysis'); import panel; panel.load_panel(refresh=True)"   # after new batch runs
```

Figures live in the notebooks. `SAVE = True` in a notebook's options cell exports PNGs to
`analysis/figures/` (git-ignored).

Monthly f-GNE batch (all 84 structures × middle day of each month, 1 h, lean):

```bash
cd strategic_GNE_selection
python batch_fgne.py --plan monthly_all --dry-run | head -1      # progress
tail -3 _logs/batch_fgne_monthly_all.log; grep FAILED _logs/batch_fgne_monthly_all.log
nohup python batch_fgne.py --plan monthly_all --res 1h --workers 3 --threads 2 \
      > _logs/batch_fgne_monthly_all.log 2>&1 &                  # (re)start; skips finished days
```
