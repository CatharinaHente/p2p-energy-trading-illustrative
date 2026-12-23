# logs (first campaign)

Runs of `grid_search.py` (KS, SW_IR, TW, sampled pool). Chain finished 2026-12-08 14:59.

| file | content | days finished |
|---|---|---|
| `grid_search_ieee33_N4_N8.log` | full pool, ieee33 cyclic 2016 | 24/24 |
| `anchors_N4_N8.log` | `--anchors-only`, 407 jobs | 279 |
| `anchors_rest.log` | the rest, list `anchors_rest_jobs.txt` | 128/128 |
| `hyp_N16.log` | N = 16, ieee33 + lv3, 2016 + 2024, 4 days each | 32/32 |
| `hyp_N32.log` | N = 32, same plan | 16/32 (all knn8 missing) |
| `grid_N16.log` | full pool, 2016-06-14 | 1/1 |
| `grid_N32.log` | same, N = 32 | 0/1, licence connection lost |

- `hyp_run.sh`: runs the whole chain, skips finished days; `hyp_jobs.sh`: one job with time cap
- Both need macOS/Linux (`xargs`, `perl`, `host`)
- `progress_table.py` and `progress_workbook.py` read the job lists: keep `hyp_*_jobs.txt`, `anchors_rest_jobs.txt`
- "FAILED"-like matches in the logs are mostly "0 failed"
