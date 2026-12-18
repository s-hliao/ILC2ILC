#!/bin/bash
# matcha_queue.sh (2026-12-06, CAR_CAMPAIGN_1206.md): ablations A1-A5 (square2fast, PPO+DR x 3), then the complex-track DistILC arms
# (ETHZ_a33, fig8R165; PPO+DR, RMA x 3), via camp_one.sh; 6 slots x 5 procs on cores 0-29 (load <= ~34 with the others).
cd "$(dirname "$(readlink -f "$0")")"; mkdir -p logs/camp
JOBS=()
for S in 0 1 2; do
  JOBS+=("abl_open freePPON $S mocap_square2fast_b0_free --jac open")
  JOBS+=("abl_beta1 freePPON $S mocap_square2fast_b0_free --beta 1.0")
  JOBS+=("abl_fixcap freePPON $S mocap_square2fast_b0_free --tr 0 --cap 0.4")
  JOBS+=("abl_noanchor freePPON $S mocap_square2fast_b0_free --anchor-w 0")
  JOBS+=("abl_last freePPON $S mocap_square2fast_b0_free --age-decay 0")
done
for G in mocap_fig8R165_b0_free ethzmobil43_b0_free_a33; do for NET in freePPON rmaN; do for S in 0 1 2; do
  JOBS+=("trk_${G%%_b0*} $NET $S $G"); done; done; done
slot() { local k=$1; shift; while true; do
  local n; n=$(flock logs/camp/.q -c 'n=$(cat logs/camp/.qi 2>/dev/null || echo 0); echo $((n+1)) > logs/camp/.qi; echo $n'); [ $n -ge ${#JOBS[@]} ] && break
  read TAG NET S G EXTRA <<< "${JOBS[$n]}"; bash camp_one.sh $TAG $NET $S $G $((k*5))-$((k*5+4)) 5 "$EXTRA"; done; }
rm -f logs/camp/.qi
for k in 0 1 2 3 4 5; do slot $k & done; wait
echo "$(date +%m-%d_%H:%M) MATCHA QUEUE DONE" >> logs/camp/progress.txt
