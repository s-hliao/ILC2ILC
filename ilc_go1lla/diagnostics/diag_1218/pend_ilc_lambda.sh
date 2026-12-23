#!/bin/bash
# (12-19, on Lambda ~/distilc_1218/ilc_go1lla) Pendulum ILC-ability C3/C4: fixed course repeated, 5 iterations + scoring pass.
#   A: real = encoder zero +2 deg (pole physics nominal -> true G = nominal G): plain stage vs fixes (--smooth 4 --trust 1 --max-lag 50)
#   B: real = tip x2 (0.60 kg): fixes, true vs nominal G
cd ~/distilc_1218/ilc_go1lla
export LD_LIBRARY_PATH=/home/henry/nvidia_595.99.02/root/usr/lib/x86_64-linux-gnu XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2
PY=~/venvs/pg0c/bin/python; P=runs/pend_1218/pend_L40_s0b/params.pkl; D=runs/ilcability_1218; mkdir -p $D
COM="--params $P --room -2.39 1.92 -2.56 2.50 --iters 5"; FIX="--smooth 4 --trust 1 --max-lag 50"
i=0
go() { o=$D/$1; shift; CUDA_VISIBLE_DEVICES=$((i % 2)) taskset -c $((5 * i))-$((5 * i + 4)) $PY stages/stage_pendulum.py $COM "$@" --out $o 2>&1 \
         | grep --line-buffered -e '^{' -e Error -e Traceback > $o.log & i=$((i + 1)); }
for c in room_c0 room_rev_c0; do
  go PA_${c}_plain --real-pole 0.30 0.40 0.0 --real-th-offset 2 --fixed-course courses/$c.json
  go PA_${c}_fix   --real-pole 0.30 0.40 0.0 --real-th-offset 2 --fixed-course courses/$c.json $FIX
  go PB_${c}_fix_oracle1 --real-pole 0.60 0.40 0.0 --oracle-G 1 --fixed-course courses/$c.json $FIX
  go PB_${c}_fix_oracle0 --real-pole 0.60 0.40 0.0 --oracle-G 0 --fixed-course courses/$c.json $FIX
done; wait; echo ALLDONE $(date +%H:%M) > $D/pend_ilc.done
