#!/bin/bash
# (12-19) Fair scores of the payload ILC-ability runs: every iteration's network, 10 jittered runs on the course it practised.
cd ~/ilc_ws/src/ilc_go1lla
PY=/home/henry/venvs/pg0/bin/python; export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2
LF=runs/goalwalk/run_full_lambda/lightF_s0.pkl; CASE=fricE:0.6,1.8,0.4,0.10; D=runs/ilcability_1218; R=results/ilcability_1218; mkdir -p $R
i=0
for run in FIX_room_c0_oracle1 FIX_room_c0_oracle0 FIX_room_rev_c0_oracle1 FIX_room_rev_c0_oracle0 PAY_room_c0_oracle1_cap0.03 PAY_room_rev_c0_oracle1_cap0.03; do
  c=$(echo $run | grep -o "room_rev_c0\|room_c0" | head -1); P=""
  for k in 1 3 5; do [ -f $D/$run/policy_it$k.pkl ] && P="$P,it$k=$D/$run/policy_it$k.pkl"; done
  ( CUDA_VISIBLE_DEVICES=$((i % 3)) $PY scoring/course_eval_multi.py --params $LF --variant run --case $CASE --course courses/$c.json --reps 10 \
      --pols "${P#,}" --out $R/eval_$run.json 2>&1 | grep -E "falls|Traceback" > $R/eval_$run.log ) &
  i=$((i + 1))
done; wait; echo ALLDONE > $R/eval_fix.done
