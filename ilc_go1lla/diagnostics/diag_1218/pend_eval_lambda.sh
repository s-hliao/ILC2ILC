#!/bin/bash
# (12-19, Lambda) Fair scores of the pendulum ILC-ability runs: networks after refits 1, 3, 5 (policy_it0/2/4) on each run's real pole.
cd ~/distilc_1218/ilc_go1lla
export LD_LIBRARY_PATH=/home/henry/nvidia_595.99.02/root/usr/lib/x86_64-linux-gnu XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2
PY=~/venvs/pg0c/bin/python; P=runs/pend_1218/pend_L40_s0b/params.pkl; D=runs/ilcability_1218; R=results/ilcability_1218; mkdir -p $R
until [ -f $D/pend_ilc.done ]; do sleep 60; done
i=0
for d in $D/PA_*/ $D/PB_*/; do run=$(basename $d)
  case $run in PA_*) REAL="--real-pole 0.30 0.40 0.0 --real-th-offset 2";; PB_*) REAL="--real-pole 0.60 0.40 0.0";; esac
  P2=""; for k in 0 2 4; do [ -f $d/policy_it$k.pkl ] && P2="$P2,r$((k + 1))=$d/policy_it$k.pkl"; done
  CUDA_VISIBLE_DEVICES=$((i % 2)) $PY scoring/pend_eval.py --params $P $REAL --pols "${P2#,}" --out $R/peval_$run.json > $R/peval_$run.log 2>&1 &
  i=$((i + 1))
done; wait; echo ALLDONE > $R/peval.done
