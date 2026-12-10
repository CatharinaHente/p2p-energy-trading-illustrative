#!/bin/sh
# one anchors-only run with a time cap (s): cap network n trading k price date_index
# skips finished runs; waits for the Gurobi licence server; one retry after a licence error
cap=$1; net=$2; n=$3; tr=$4; k=$5; py=$6; d=$7
for attempt in 1 2; do
  until host token.gurobi.com >/dev/null 2>&1; do sleep 30; done
  echo "START $net $n $tr $k $py $d $(date +%H:%M) attempt $attempt"
  out=$(perl -e 'alarm shift; exec @ARGV' $cap python grid_search.py --network $net --n $n --trading $tr --k $k --price-year $py --date-index $d --anchors-only 2>&1 | grep -v "^$")
  echo "$out"
  echo "$out" | grep -q "token.gurobi.com" || break
  sleep 60
done
