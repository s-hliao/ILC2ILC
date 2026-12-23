#!/bin/bash
# (12-19, Lambda) Pendulum, real = encoder zero +2 deg: plain stage on the repeated course, 12 iterations (the ideal correction is
# ~0.11 rms = ~4x the per-iteration cap 0.03), cap 0.03 and 0.06, both courses; 2 jobs per GPU (4 per GPU crashed with CUDA faults).
# Then fair scores of refits 2, 4, 8, 12.
cd ~/distilc_1218/ilc_go1lla
export LD_LIBRARY_PATH=/home/henry/nvidia_595.99.02/root/usr/lib/x86_64-linux-gnu XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2
PY=~/venvs/pg0c/bin/python; P=runs/pend_1218/pend_L40_s0b/params.pkl; D=runs/ilcability_1218; R=results/ilcability_1218
REAL="--real-pole 0.30 0.40 0.0 --real-th-offset 2"; i=0
for c in room_c0 room_rev_c0; do for cap in 0.03 0.06; do o=$D/PL_${c}_cap$cap
  CUDA_VISIBLE_DEVICES=$((i % 2)) taskset -c $((6 * i))-$((6 * i + 5)) $PY stages/stage_pendulum.py --params $P $REAL --room -2.39 1.92 -2.56 2.50 \
      --fixed-course courses/$c.json --iters 12 --cap $cap --out $o 2>&1 | grep --line-buffered -e '^{' -e Error -e Traceback > $o.log &
  i=$((i + 1)); done; done; wait
i=0
for d in $D/PL_*/; do run=$(basename $d); P2=""; for k in 1 3 7 11; do [ -f $d/policy_it$k.pkl ] && P2="$P2,r$((k + 1))=$d/policy_it$k.pkl"; done
  CUDA_VISIBLE_DEVICES=$((i % 2)) $PY scoring/pend_eval.py --params $P $REAL --pols "${P2#,}" --out $R/peval_$run.json > $R/peval_$run.log 2>&1 &
  i=$((i + 1)); done; wait; echo ALLDONE $(date +%H:%M) > $R/plong.done
