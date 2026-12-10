#!/bin/sh
# one anchors-only run: network n trading k price date_index ; skip if a result exists
net=$1; n=$2; tr=$3; k=$4; py=$5; d=$6
python grid_search.py --network $net --n $n --trading $tr --k $k --price-year $py --date-index $d --anchors-only 2>&1 | grep -v "^$"
