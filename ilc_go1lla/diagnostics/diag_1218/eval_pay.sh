#!/bin/bash
# (12-19) Fair scores (10 jittered runs) of ALL plain payload ILC-ability runs (PAY_*), iterations 3, 5, 7.
cd ~/ilc_ws/src/ilc_go1lla
PY=/home/henry/venvs/pg0/bin/python; export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2
LF=runs/goalwalk/run_full_lambda/lightF_s0.pkl; CASE=fricE:0.6,1.8,0.4,0.10; D=runs/ilcability_1218; R=results/ilcability_1218
i=0
for d in $D/PAY_*/; do run=$(basename $d); c=$(echo $run | grep -o "room_rev_c0\|room_c0" | head -1)
  P=""; for k in 3 5 7; do P="$P,it$k=$D/$run/policy_it$k.pkl"; done
  ( CUDA_VISIBLE_DEVICES=$((i % 4)) $PY scoring/course_eval_multi.py --params $LF --variant run --case $CASE --course courses/$c.json --reps 10 \
      --pols "${P#,}" --out $R/evalall_$run.json 2>&1 | grep -E "Traceback" > $R/evalall_$run.log ) &
  i=$((i + 1))
done; wait; echo ALLDONE > $R/eval_pay.done
