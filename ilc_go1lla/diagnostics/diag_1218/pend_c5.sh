#!/bin/bash
# (12-19) Pendulum C5 (encoder +2 deg): random-goal practice, 12 iterations, function-space step (delta 0.1) vs box step; pend_eval on the
# held-out courses at r4 / r8 / r12.   usage: pend_c5.sh HOST CPU0 NCPU "STEP:SEED:GPU ..."
HOST=$1; CPU0=$2; NC=$3; JOBS=$4
if [ $HOST = lambda ]; then cd ~/distilc_1218/ilc_go1lla; PY=~/venvs/pg0c/bin/python; export LD_LIBRARY_PATH=/home/henry/nvidia_595.99.02/root/usr/lib/x86_64-linux-gnu
else cd ~/ilc_ws/src/ilc_go1lla; PY=/home/henry/venvs/pg0/bin/python; fi
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2
P=runs/pend_1218/pend_L40_s0b/params.pkl; D=runs/ilcability_1218; R=results/ilcability_1218; mkdir -p $D $R
REAL="--real-pole 0.30 0.40 0.0 --real-th-offset 2"; i=0
for j in $JOBS; do st=$(echo $j | cut -d: -f1); sd=$(echo $j | cut -d: -f2); g=$(echo $j | cut -d: -f3); o=$D/PC5_${st}_s$sd
  CUDA_VISIBLE_DEVICES=$g taskset -c $((CPU0 + NC * i))-$((CPU0 + NC * i + NC - 1)) $PY diagnostics/diag_1218/stage_pendulum_ntk.py --params $P $REAL \
      --room -2.39 1.92 -2.56 2.50 --iters 12 --practice 8 --cap 0.03 --step $st --ntk-delta 0.1 --seed $sd --out $o 2>&1 \
      | grep --line-buffered -e '^{' -e Error -e Traceback > $o.log &
  i=$((i + 1)); done; wait
for j in $JOBS; do st=$(echo $j | cut -d: -f1); sd=$(echo $j | cut -d: -f2); g=$(echo $j | cut -d: -f3); d=$D/PC5_${st}_s$sd
  CUDA_VISIBLE_DEVICES=$g $PY scoring/pend_eval.py --params $P $REAL --pols "r4=$d/policy_it3.pkl,r8=$d/policy_it7.pkl,r12=$d/policy_it11.pkl" \
      --out $R/peval_PC5_${st}_s$sd.json > $R/peval_PC5_${st}_s$sd.log 2>&1 &
done; wait; echo ALLDONE $(date +%H:%M) > $R/pc5_$HOST.done
