# structures (first campaign, read only)

Current results: `structures_v2/`.

One folder per structure. `results/` is git-ignored (~5.8 GB, only on the Mac); git holds only the sweep logs.

```
<structure>/sweep.log                      batch log
<structure>/results/summary.json           metrics, all days
<structure>/results/<date>/
  no_trade.json  centralized.json  fairness.json  [distributed.json]
  fair_gne/1h/  (0p5h: trial day only)
    fgne_lean/     SW, NBS, MMloss
    fgne_anchors/  KS, SW_IR, TW curve
    fgne_grid/     same + sampled GNEs
    fgne/          full trial pipeline
    fgne_var/  fgne_explore/  fgne_swir/   side runs
    reduction/  selection/  cache/         old pipeline
```

- In git: 80 of 84 folders. Missing: `ieee33_4_cyclic`, `ieee33_8_cyclic`, `ieee33_16_cyclic`, `lv3_4_cyclic` (no `sweep.log`; results exist on the Mac)
- `sweep_wave1.log`: 36 structures, 1296/1296 days
- `sweep_16knn4_32.log`: 48 structures, 1728/1728 days
- Tracebacks in some `sweep.log` files are from interrupted runs on 2026-11-30; every log ends with 36/36
