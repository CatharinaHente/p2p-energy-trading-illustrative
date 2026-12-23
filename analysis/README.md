# analysis

Current state and open points: `STATUS.md`.

| script | reads |
|---|---|
| **`market_results.py`** | current campaign `structures_v2/` → `market_results.csv` (48 h), `--horizon 24` → `market_results_24h.csv` |
| everything below | first campaign `structures/` (results on the Mac) |

## Notebooks (generated: edit `build_notebooks.py`, not the .ipynb)

| file | content | saved output |
|---|---|---|
| `00_overview_vGNE` | batch, 84 structures × 36 days | 3024 days; cell 30 is a stray cell from the reduction notebook |
| `00_overview_fGNE` | same figures at SW, NBS, MMloss | **stale: 147 of 892 days** |
| `01`-`04_network_<net>` | one per network | not checked in detail |
| `05_gne` | trial day + monthly panel | 892 days |

```bash
python analysis/build_notebooks.py --execute                  # rewrite + run all
python analysis/build_notebooks.py --execute --only <names>   # subset
```

## Scripts

| script | does | output |
|---|---|---|
| `panel.py` | data layer, metric definitions, cache `_cache/panel.pkl` | |
| `figs.py` | figures of both overviews | |
| `fair_metrics.py` | POF + 3 PoO for all rules | `fair_metrics.pkl` |
| `result_figures.py` | thesis/slide figures from the pkl | `figures/res_*.png` |
| `prosumer_gains.py` | gain per prosumer, v-GNE | `figures/res_prosumer_gains_*.png` |
| `spectrum_select.py` | sampled pool vs exact points | `spectrum_select.csv` |
| `progress_workbook.py` | what ran, 84 × 36 | `progress_<date>.xlsx` |
| `progress_table.py` | same as a picture | `figures/progress.png` |
| `grid_plot.py`, `gne_bars.py` | one day, sampled GNEs / slide build | `figures/` |
| `setting_picture.py`, `feeder_gif.py` | slide pictures | `figures/` |
| `explore_plot.py`, `explore_select.py` | weight-sweep pilot | `figures/explore_*` |

- `figures/` and `_cache/` are git-ignored
- `feeder_gif.py` needs `figures/feeder_data.json`: not in git, so it fails on a fresh clone
- `progress_table.py`, `progress_workbook.py` call `ps`: macOS/Linux only

## Rebuild order after new runs

```bash
cd analysis
python -c "import panel; panel.load_panel(refresh=True)"   # only after new batch days
python fair_metrics.py
python progress_workbook.py
python result_figures.py
python build_notebooks.py --execute
```


## Definitions (`panel.py`)

| symbol | formula |
|---|---|
| u_i (gain) | J_i(no trade) − J_i |
| S | Σ u_i |
| B, L | gains of winners, losses of losers; S = B − L |
| s | S(v-GNE)/N |
| POF | 1 − S(fair)/S(v-GNE) |
| PoO_IR | share with u_i ≥ 0: fair − v-GNE |
| PoO_EQ | (std u v-GNE − std u fair)/s |
| PoO_25 | (mean u of lowest N/4: fair − v-GNE)/s |

- Days with S(v-GNE) ≤ 0.05 EUR: dropped from POF/PoO
- `05_gne` also has an older `PoO` (1 − F(SW)/F(fair)): median 1.00 for all N, not informative
