#!/bin/bash
# (12-19) Payload C3/C4 on MILDER payloads (gap screen: 1.4 kg @ 0.4 m and 1.5 kg @ 0.3 m fall on both courses, 0 falls without payload).
# Repeated fixed course, cap 0.03, XA settings, 8 iterations; then fair scores (10 jittered runs) at it 3 / 5 / 7.
# usage: payload_mild.sh HOST  (lambda: nominal G, 4 runs, 2 per GPU | matcha: oracle G on 1.4 @ 0.4, 2 runs)
HOST=$1
if [ $HOST = lambda ]; then cd ~/distilc_1218/ilc_go1lla; PY=~/venvs/pg0c/bin/python
  export LD_LIBRARY_PATH=/home/henry/nvidia_595.99.02/root/usr/lib/x86_64-linux-gnu; GPUS=(0 1 0 1); OR=0; CASES="1.4,0.4 1.5,0.3"
else cd ~/ilc_ws/src/ilc_go1lla; PY=/home/henry/venvs/pg0/bin/python; GPUS=(1 2); OR=1; CASES="1.4,0.4"; fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2
LF=runs/goalwalk/run_full_lambda/lightF_s0.pkl; D=runs/ilcability_1218; R=results/ilcability_1218; mkdir -p $D $R
COM="--params $LF --room -2.39 1.92 -2.56 2.50 --variant run --kernel 1 --model fb --cross 25 --seed 0 --oracle-G $OR --cap 0.03 --iters 8"
i=0
for cm in $CASES; do m=${cm%,*}; dy=${cm#*,}; CASE=fricE:0.6,$m,$dy,0.10
  for c in room_c0 room_rev_c0; do o=$D/MILD_${m}_${dy}_${c}_or$OR
    CUDA_VISIBLE_DEVICES=${GPUS[$i]} taskset -c $((6 * i))-$((6 * i + 5)) $PY stages/stage_continuous.py $COM --case $CASE --fixed-course courses/$c.json \
        --out $o 2>&1 | grep --line-buffered -e '^{' -e Error -e Traceback > $o.log &
    i=$((i + 1)); done; done; wait
i=0
for d in $D/MILD_*_or$OR/; do run=$(basename $d); c=$(echo $run | grep -o "room_rev_c0\|room_c0" | head -1)
  m=$(echo $run | cut -d_ -f2); dy=$(echo $run | cut -d_ -f3)
  P=""; for k in 3 5 7; do [ -f $d/policy_it$k.pkl ] && P="$P,it$k=$d/policy_it$k.pkl"; done
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} $PY scoring/course_eval_multi.py --params $LF --variant run --case fricE:0.6,$m,$dy,0.10 --course courses/$c.json \
      --reps 10 --pols "${P#,}" --out $R/evalmild_$run.json > $R/evalmild_$run.log 2>&1 &
  i=$((i + 1)); done; wait; echo ALLDONE $(date +%H:%M) > $R/mild_or$OR.done
