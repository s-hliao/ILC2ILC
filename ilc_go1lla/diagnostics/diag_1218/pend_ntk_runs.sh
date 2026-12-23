#!/bin/bash
# (12-19) Pendulum (encoder +2 deg) stage with the FUNCTION-SPACE step (stage_pendulum_ntk.py), repeated course, cap 0.03, 12 iterations;
# then fair scores (pend_eval: 10 jittered runs x 2 courses) of refits 2 / 4 / 8 / 12.   usage: pend_ntk_runs.sh HOST DELTA
HOST=$1; DL=$2
if [ $HOST = lambda ]; then cd ~/distilc_1218/ilc_go1lla; PY=~/venvs/pg0c/bin/python; export LD_LIBRARY_PATH=/home/henry/nvidia_595.99.02/root/usr/lib/x86_64-linux-gnu; GPUS=(0 1)
else cd ~/ilc_ws/src/ilc_go1lla; PY=/home/henry/venvs/pg0/bin/python; GPUS=(1 2); fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2
P=runs/pend_1218/pend_L40_s0b/params.pkl; D=runs/ilcability_1218; R=results/ilcability_1218; mkdir -p $D $R
REAL="--real-pole 0.30 0.40 0.0 --real-th-offset 2"; i=0
for c in room_c0 room_rev_c0; do o=$D/PN_${c}_d$DL
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} taskset -c $((6 * i + 12))-$((6 * i + 17)) $PY diagnostics/diag_1218/stage_pendulum_ntk.py --params $P $REAL --room -2.39 1.92 -2.56 2.50 \
      --fixed-course courses/$c.json --iters 12 --cap 0.03 --ntk-delta $DL --out $o 2>&1 | grep --line-buffered -e '^{' -e Error -e Traceback > $o.log &
  i=$((i + 1)); done; wait
i=0
for c in room_c0 room_rev_c0; do d=$D/PN_${c}_d$DL; run=$(basename $d); P2=""; for k in 1 3 7 11; do [ -f $d/policy_it$k.pkl ] && P2="$P2,r$((k + 1))=$d/policy_it$k.pkl"; done
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} $PY scoring/pend_eval.py --params $P $REAL --pols "${P2#,}" --out $R/peval_$run.json > $R/peval_$run.log 2>&1 &
  i=$((i + 1)); done; wait; echo ALLDONE $(date +%H:%M) > $R/pntk_d$DL.done
