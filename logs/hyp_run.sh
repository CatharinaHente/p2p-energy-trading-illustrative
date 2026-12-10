#!/bin/sh
# chained: N=16 subset -> N=32 subset -> rest of N=4/8 -> full grid, one day, N=16 and 32
cd "$(dirname "$0")/../strategic_GNE_selection"
export P2P_GRB_THREADS=2
L=../logs
todo() {  # drop jobs whose result exists
  python - "$1" <<'PY'
import os, sys
for l in open(sys.argv[1]):
    net, n, tr, k, py, d = l.split()
    s = f"{net}_{n}_{tr}" + (k if tr == 'knn' else '') + ('' if py == '2016' else f'_p{py}')
    dt = sorted(x for x in os.listdir(f'../structures/{s}/results') if x.startswith('20'))[int(d)]
    if not any(os.path.exists(f'../structures/{s}/results/{dt}/fair_gne/1h/{x}/result.json')
               for x in ('fgne_anchors', 'fgne_grid')):
        print(l.strip())
PY
}
todo $L/hyp_N16_jobs.txt      | sed 's/^/5400 /'  | xargs -P 4 -L 1 $L/hyp_jobs.sh >> $L/hyp_N16.log 2>&1
todo $L/hyp_N32_jobs.txt      | sed 's/^/10800 /' | xargs -P 4 -L 1 $L/hyp_jobs.sh >> $L/hyp_N32.log 2>&1
todo $L/anchors_rest_jobs.txt | sed 's/^/3600 /'  | xargs -P 4 -L 1 $L/hyp_jobs.sh >> $L/anchors_rest.log 2>&1
for n in 16 32; do
  until host token.gurobi.com >/dev/null 2>&1; do sleep 30; done
  P2P_GRB_THREADS=4 python grid_search.py --network ieee33 --n $n --trading cyclic --price-year 2016 --date-index 16 > $L/grid_N$n.log 2>&1 &
done
wait
echo ALL DONE $(date)
