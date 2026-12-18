#!/bin/bash
# sbJ_sched.sh LIST BUDGET CPUSET: strict-priority runner for sbJ_one.sh items "PANEL NET SEED" (cost rubber 2, else 8 cores, counted over ALL
# hw_stage / ladder_eval processes here). Waits for each item's policy (runs/fig1/<net>_s<seed>/policy_final.npz). Markers logs/sbJ/started/.
cd "$(dirname "$(readlink -f "$0")")"; LIST=$1; BUDGET=$2; CPUS=$3; mkdir -p logs/sbJ/started
used() { ps -eo args= | awk '/hw_stage[.]py|ladder_eval[.]py/ && !/spawn/ {n=0; for (i=1;i<=NF;i++) if ($i ~ /SB_rubber_|PRACB_rubber_/) n=1; u += n ? 2 : 8} END {print u+0}'; }
while true; do
  left=0; started=0
  while read -r it; do
    [ -z "$it" ] && continue; key=$(echo $it | tr ' ' '_'); [ -e logs/sbJ/started/$key ] && continue
    left=$((left+1)); read pa ne se <<< "$it"; [ -f runs/fig1/${ne}_s${se}/policy_final.npz ] || continue
    c=8; [ $pa = rubber ] && c=2
    if [ $(( $(used) + c )) -le $BUDGET ]; then touch logs/sbJ/started/$key; setsid nohup bash sbJ_one.sh "$it" $CPUS > /dev/null 2>&1 < /dev/null & started=1; sleep 20; break; fi
    break
  done < $LIST
  [ $left = 0 ] && break
  [ $started = 0 ] && sleep 30
done
