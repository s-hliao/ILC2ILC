#!/bin/bash
# (12-18, test 3) XA settings (hardware pick: --cross 25, fb model, kernel rows), payload case, seeds 0-2, with the retention check.
cd ~/ilc_ws/src/ilc_go1lla
PY=/home/henry/venvs/pg0/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
LF=runs/goalwalk/run_full_lambda/lightF_s0.pkl; CASE=fricE:0.6,1.8,0.4,0.10; D=runs/diag_1218
COM="--params $LF --case $CASE --room -2.39 1.92 -2.56 2.50 --variant run --iters 5 --practice 8 --kernel 1 --model fb --cross 25"
mkdir -p $D
for s in 0 1 2; do
  ( CUDA_VISIBLE_DEVICES=3 taskset -c $((8 + 4 * s))-$((11 + 4 * s)) $PY diagnostics/diag_1218/stage_retention.py $COM --seed $s --out $D/RET_XA_s$s 2>&1 \
      | grep --line-buffered -e '^{' -e Error -e Traceback > $D/RET_XA_s$s.log; echo DONE $s >> $D/retention.progress ) &
done; wait; echo ALLDONE >> $D/retention.progress
