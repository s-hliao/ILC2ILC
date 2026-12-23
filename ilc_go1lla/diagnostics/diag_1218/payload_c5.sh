#!/bin/bash
# (12-19) Payload C5: random-goal practice (8 goals / iteration, 8 iterations), nominal G, 1.8 kg @ 0.4 m, function-space step vs box step;
# fair scores (10 jittered runs) on the held-out courses room_c0 / room_rev_c0 at it 4 and 7.   usage: payload_c5.sh HOST "STEP:SEED:GPU ..."
HOST=$1; JOBS=$2
if [ $HOST = lambda ]; then cd ~/distilc_1218/ilc_go1lla; PY=~/venvs/pg0c/bin/python; export LD_LIBRARY_PATH=/home/henry/nvidia_595.99.02/root/usr/lib/x86_64-linux-gnu; CPU0=24
else cd ~/ilc_ws/src/ilc_go1lla; PY=/home/henry/venvs/pg0/bin/python; CPU0=0; fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2
LF=runs/goalwalk/run_full_lambda/lightF_s0.pkl; D=runs/ilcability_1218; R=results/ilcability_1218; CASE=fricE:0.6,1.8,0.4,0.10
COM="--params $LF --case $CASE --room -2.39 1.92 -2.56 2.50 --variant run --kernel 1 --model fb --cross 25 --oracle-G 0 --cap 0.03 --iters 8 --practice 8 --ntk-delta 1.0"
i=0
for j in $JOBS; do st=$(echo $j | cut -d: -f1); sd=$(echo $j | cut -d: -f2); g=$(echo $j | cut -d: -f3); o=$D/C5_${st}_s$sd
  CUDA_VISIBLE_DEVICES=$g taskset -c $((CPU0 + 6 * i))-$((CPU0 + 6 * i + 5)) $PY diagnostics/diag_1218/stage_ntk.py $COM --step $st --seed $sd --out $o 2>&1 \
      | grep --line-buffered -e '^{' -e Error -e Traceback > $o.log &
  i=$((i + 1)); done; wait
for j in $JOBS; do st=$(echo $j | cut -d: -f1); sd=$(echo $j | cut -d: -f2); g=$(echo $j | cut -d: -f3); d=$D/C5_${st}_s$sd
  for c in room_c0 room_rev_c0; do
    CUDA_VISIBLE_DEVICES=$g $PY scoring/course_eval_multi.py --params $LF --variant run --case $CASE --course courses/$c.json --reps 10 \
        --pols "it4=$d/policy_it4.pkl,it7=$d/policy_it7.pkl" --out $R/evalc5_C5_${st}_s${sd}_$c.json > $R/evalc5_C5_${st}_s${sd}_$c.log 2>&1 &
  done; done; wait; echo ALLDONE $(date +%H:%M) > $R/c5_$HOST.done
