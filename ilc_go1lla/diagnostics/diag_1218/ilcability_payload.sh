#!/bin/bash
# (12-18) ILC-ability of the offset payload, criteria C3/C4 of results/ilcability_1218/PASS_RULE.md: the stage on ONE fixed course
# repeated every iteration, TRUE-model G (--oracle-G 1) vs NOMINAL G, cap 0.03 / 0.1, room_c0 / room_rev_c0, 8 iterations.
# Starts when test 1 (preventable.py, pids 1644382 1644385 1662798 1662799 ) has freed GPUs 0-1.
cd ~/ilc_ws/src/ilc_go1lla
for p in 1644382 1644385 1662798 1662799 ; do while kill -0 $p 2>/dev/null; do sleep 30; done; done
PY=/home/henry/venvs/pg0/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
LF=runs/goalwalk/run_full_lambda/lightF_s0.pkl; CASE=fricE:0.6,1.8,0.4,0.10; D=runs/ilcability_1218; mkdir -p $D; PR=$D/payload.progress
COM="--params $LF --case $CASE --room -2.39 1.92 -2.56 2.50 --variant run --iters 8 --kernel 1 --model fb --cross 25 --seed 0"
i=0
for c in room_c0 room_rev_c0; do for orc in 1 0; do for cap in 0.03 0.1; do
  g=$((i % 2)); cpus=$((16 + 2 * i))-$((17 + 2 * i)); o=$D/PAY_${c}_oracle${orc}_cap${cap}; i=$((i + 1))
  ( CUDA_VISIBLE_DEVICES=$g taskset -c $cpus $PY stages/stage_continuous.py $COM --fixed-course courses/$c.json --oracle-G $orc --cap $cap --out $o 2>&1 \
      | grep --line-buffered -e '^{' -e Error -e Traceback > $o.log; echo DONE $c $orc $cap $(date +%H:%M) >> $PR ) &
done; done; done; wait; echo ALLDONE $(date +%H:%M) >> $PR
