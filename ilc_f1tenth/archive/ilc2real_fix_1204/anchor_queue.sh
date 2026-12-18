#!/bin/bash
# anchor_queue.sh JOBFILE NSLOTS FIRSTCORE CORES_PER "WAIT_SHELL_TEST"   (2026-12-06 anchor test; rule in CAR_CAMPAIGN_1206.md "Anchor test")
# Waits until WAIT_SHELL_TEST succeeds (polls every 5 min), then runs NSLOTS slots; each slot pulls the next line of JOBFILE
# ("TAG NET SEED GOAL ITERS ANCHOR_W BOX_OUT HELDOUT") under flock and runs camp_anchor.sh on its own CORES_PER cores.
cd "$(dirname "$(readlink -f "$0")")"; J=$1; N=$2; C0=$3; K=$4; W=$5
until bash -c "$W"; do sleep 300; done
echo "$(date +%m-%d_%H:%M) anchor queue $J start ($N slots)" >> logs/camp/progress.txt
: > $J.next; echo 0 > $J.next
slot() { local c="$1"
  while true; do
    i=$(flock $J.lock bash -c "i=\$(cat $J.next); echo \$((i+1)) > $J.next; echo \$i")
    line=$(sed -n "$((i+1))p" $J); [ -z "$line" ] && break
    read T NET S G IT AW BO HO <<< "$line"
    bash camp_anchor.sh $T $NET $S $G $c $K $IT $AW $BO $HO
  done; }
for s in $(seq 0 $((N-1))); do slot "$((C0+s*K))-$((C0+s*K+K-1))" & done; wait
echo "$(date +%m-%d_%H:%M) ANCHOR QUEUE $J DONE" >> logs/camp/progress.txt
