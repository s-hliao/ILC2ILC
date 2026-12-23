#!/bin/bash
# (12-19) After ilcability_nom.sh: fair scores (10 jittered runs) of the NOM_* runs at iterations 3, 7 (and 13 for LONG).
cd ~/ilc_ws/src/ilc_go1lla
until grep -q ALLDONE runs/ilcability_1218/nom.progress 2>/dev/null; do sleep 60; done
PY=/home/henry/venvs/pg0/bin/python; export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2
LF=runs/goalwalk/run_full_lambda/lightF_s0.pkl; CASE=fricE:0.6,1.8,0.4,0.10; D=runs/ilcability_1218; R=results/ilcability_1218
i=0
for d in $D/NOM_*/; do run=$(basename $d); c=$(echo $run | grep -o "room_rev_c0\|room_c0" | head -1)
  P=""; for k in 3 7 10 13; do [ -f $d/policy_it$k.pkl ] && P="$P,it$k=$d/policy_it$k.pkl"; done
  ( CUDA_VISIBLE_DEVICES=$((i % 4)) $PY scoring/course_eval_multi.py --params $LF --variant run --case $CASE --course courses/$c.json --reps 10 \
      --pols "${P#,}" --out $R/evalnom_$run.json 2>&1 | grep -E "Traceback" > $R/evalnom_$run.log ) &
  i=$((i + 1))
done; wait; echo ALLDONE > $R/eval_nom.done
