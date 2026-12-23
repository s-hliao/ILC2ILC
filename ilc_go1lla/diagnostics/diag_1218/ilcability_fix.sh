#!/bin/bash
# (12-18) Payload ILC-ability C3/C4 WITH the fixes (stage_smooth.py: --smooth 4, --trust 1, --max-lag 50), fixed course repeated,
# TRUE vs NOMINAL G, room_c0 / room_rev_c0, 6 iterations. Same rule as results/ilcability_1218/PASS_RULE.md.
cd ~/ilc_ws/src/ilc_go1lla
PY=/home/henry/venvs/pg0/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
LF=runs/goalwalk/run_full_lambda/lightF_s0.pkl; CASE=fricE:0.6,1.8,0.4,0.10; D=runs/ilcability_1218; PR=$D/fix.progress
COM="--params $LF --case $CASE --room -2.39 1.92 -2.56 2.50 --variant run --iters 6 --kernel 1 --model fb --cross 25 --seed 0 --smooth 4 --trust 1 --max-lag 50"
i=0
for c in room_c0 room_rev_c0; do for orc in 1 0; do
  g=$((1 + i / 2)); o=$D/FIX_${c}_oracle$orc; cpus=$((24 + 2 * i))-$((25 + 2 * i)); i=$((i + 1))
  ( CUDA_VISIBLE_DEVICES=$g taskset -c $cpus $PY diagnostics/diag_1218/stage_smooth.py $COM --fixed-course courses/$c.json --oracle-G $orc --out $o 2>&1 \
      | grep --line-buffered -e '^{' -e Error -e Traceback > $o.log; echo DONE $c $orc $(date +%H:%M) >> $PR ) &
done; done; wait; echo ALLDONE $(date +%H:%M) >> $PR
