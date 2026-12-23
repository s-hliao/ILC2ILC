#!/bin/bash
# (12-19) Payload C4 (NOMINAL G) with the FUNCTION-SPACE step (diagnostics/diag_1218/stage_ntk.py --ntk-delta 1), repeated fixed course,
# cap 0.03, XA settings, 8 iterations; then fair scores (10 jittered runs) at it 3 / 5 / 7.
# usage: payload_ntk.sh HOST   (matcha: 1.8 kg @ 0.4 m, the C4-failed case | lambda: 1.4 kg @ 0.4 m)
HOST=$1
if [ $HOST = lambda ]; then cd ~/distilc_1218/ilc_go1lla; PY=~/venvs/pg0c/bin/python
  export LD_LIBRARY_PATH=/home/henry/nvidia_595.99.02/root/usr/lib/x86_64-linux-gnu; GPUS=(0 1); CM=1.4,0.4; CPU0=24
else cd ~/ilc_ws/src/ilc_go1lla; PY=/home/henry/venvs/pg0/bin/python; GPUS=(0 3); CM=1.8,0.4; CPU0=0; fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2
LF=runs/goalwalk/run_full_lambda/lightF_s0.pkl; D=runs/ilcability_1218; R=results/ilcability_1218; mkdir -p $D $R
m=${CM%,*}; dy=${CM#*,}; CASE=fricE:0.6,$m,$dy,0.10
COM="--params $LF --room -2.39 1.92 -2.56 2.50 --variant run --kernel 1 --model fb --cross 25 --seed 0 --oracle-G 0 --cap 0.03 --iters 8 --step ntk --ntk-delta 1.0"
i=0
for c in room_c0 room_rev_c0; do o=$D/NTK_${m}_${dy}_${c}
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} taskset -c $((CPU0 + 6 * i))-$((CPU0 + 6 * i + 5)) $PY diagnostics/diag_1218/stage_ntk.py $COM --case $CASE --fixed-course courses/$c.json \
      --out $o 2>&1 | grep --line-buffered -e '^{' -e Error -e Traceback > $o.log &
  i=$((i + 1)); done; wait
i=0
for c in room_c0 room_rev_c0; do d=$D/NTK_${m}_${dy}_${c}; run=$(basename $d)
  P=""; for k in 3 5 7; do [ -f $d/policy_it$k.pkl ] && P="$P,it$k=$d/policy_it$k.pkl"; done
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} $PY scoring/course_eval_multi.py --params $LF --variant run --case $CASE --course courses/$c.json \
      --reps 10 --pols "${P#,}" --out $R/evalntk_$run.json > $R/evalntk_$run.log 2>&1 &
  i=$((i + 1)); done; wait; echo ALLDONE $(date +%H:%M) > $R/ntk_${m}.done
