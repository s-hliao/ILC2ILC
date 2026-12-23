#!/bin/bash
# (12-19) Payload C1 screen for MILDER payloads (the nominal G is off by 1.8 kg at 0.4 m: C4 failed). Zero-shot falls, 10 jittered runs.
cd ~/ilc_ws/src/ilc_go1lla
PY=/home/henry/venvs/pg0/bin/python; export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2
LF=runs/goalwalk/run_full_lambda/lightF_s0.pkl; R=results/ilcability_1218/gapscreen; mkdir -p $R
i=0
for cs in 0.6 0.6,0.75,0.3,0.10 0.6,1.0,0.3,0.10 0.6,1.25,0.3,0.10 0.6,1.0,0.4,0.10 0.6,1.4,0.4,0.10 0.6,1.5,0.3,0.10; do
  for c in room_c0 room_rev_c0; do
    ( CUDA_VISIBLE_DEVICES=$((1 + i % 2)) $PY scoring/course_eval_multi.py --params $LF --variant run --case fricE:$cs --course courses/$c.json --reps 10 \
        --out $R/zs_${cs}_$c.json > $R/zs_${cs}_$c.log 2>&1 ) &
    i=$((i + 1)); [ $((i % 6)) -eq 0 ] && wait
  done
done; wait; echo ALLDONE > $R/done
