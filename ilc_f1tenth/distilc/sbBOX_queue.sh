#!/bin/bash
# sbBOX_queue.sh (2026-12-06): the 6 box-arm runs (PPO + DR, RMA x seeds 0-2) in parallel on ube, 5 procs each on disjoint cores (30 of 36).
cd "$(dirname "$(readlink -f "$0")")"
i=0; for NET in freePPON rmaN; do for S in 0 1 2; do
  bash sbBOX_one.sh "$NET $S" $((i*5))-$((i*5+4)) 5 & i=$((i+1)); done; done; wait
echo "$(date +%H:%M) ALL DONE" >> logs/sbBOX/progress.txt
