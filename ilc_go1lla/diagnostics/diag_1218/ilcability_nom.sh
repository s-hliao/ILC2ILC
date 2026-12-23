#!/bin/bash
# (12-19) Payload C4 (NOMINAL G) variants, fixed course repeated, cap 0.03 (trust region dropped: it shrank the cap on noisy J):
#   SM  : --smooth 4                      (stage_smooth.py), 8 iterations
#   SML : --smooth 4 --max-lag 50         (stage_smooth.py), 8 iterations
#   LONG: plain stage_continuous.py, 14 iterations (is nominal-G learning only slower?)
cd ~/ilc_ws/src/ilc_go1lla
PY=/home/henry/venvs/pg0/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
LF=runs/goalwalk/run_full_lambda/lightF_s0.pkl; CASE=fricE:0.6,1.8,0.4,0.10; D=runs/ilcability_1218; PR=$D/nom.progress
COM="--params $LF --case $CASE --room -2.39 1.92 -2.56 2.50 --variant run --kernel 1 --model fb --cross 25 --seed 0 --oracle-G 0"
i=0
go() { name=$1; script=$2; shift 2; o=$D/$name; g=$((i % 4)); cpus=$((4 * i))-$((4 * i + 3)); i=$((i + 1))
  ( CUDA_VISIBLE_DEVICES=$g taskset -c $cpus $PY $script $COM "$@" --out $o 2>&1 | grep --line-buffered -e '^{' -e Error -e Traceback > $o.log
    echo DONE $name $(date +%H:%M) >> $PR ) & }
for c in room_c0 room_rev_c0; do
  go NOM_SM_$c diagnostics/diag_1218/stage_smooth.py --fixed-course courses/$c.json --iters 8 --smooth 4
  go NOM_SML_$c diagnostics/diag_1218/stage_smooth.py --fixed-course courses/$c.json --iters 8 --smooth 4 --max-lag 50
  go NOM_LONG_$c stages/stage_continuous.py --fixed-course courses/$c.json --iters 14
done; wait; echo ALLDONE $(date +%H:%M) >> $PR
