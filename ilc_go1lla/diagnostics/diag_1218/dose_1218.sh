#!/bin/bash
# (12-18, test 4) PAYLOAD DOSE-RESPONSE, on Lambda (~/distilc_1218/ilc_go1lla). Payload mass {0.75, 1.5, 2.25} kg x sideways offset
# {0, 0.2, 0.4} m (dz 0.10, floor mu 0.6, elliptic cones) = 9 cases. Per case: XA stage (--cross 25, fb, kernel), seeds 0-1, 5 iters;
# then course_eval_multi on room_c0 and room_rev_c0 (10 jittered runs): zero-shot + both stage networks (it4).
cd ~/distilc_1218/ilc_go1lla
PY=~/venvs/pg0c/bin/python
export LD_LIBRARY_PATH=/home/henry/nvidia_595.99.02/root/usr/lib/x86_64-linux-gnu XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2 \
       XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
LF=runs/goalwalk/run_full_lambda/lightF_s0.pkl; D=runs/dose_1218; R=results/dose_1218; PR=$D/progress; mkdir -p $D $R
COM="--params $LF --room -2.39 1.92 -2.56 2.50 --variant run --iters 5 --practice 8 --kernel 1 --model fb --cross 25"
CASES=(); for m in 0.75 1.5 2.25; do for dy in 0.0 0.2 0.4; do CASES+=("$m,$dy"); done; done
slot=0; MAXJ=12
run() { # gpu cpus cmd...
  local g=$1 c=$2; shift 2; CUDA_VISIBLE_DEVICES=$g taskset -c $c "$@"; }
throttle() { while [ $(jobs -rp | wc -l) -ge $MAXJ ]; do wait -n; done; }
for cs in "${CASES[@]}"; do m=${cs%,*}; dy=${cs#*,}; CASE=fricE:0.6,$m,$dy,0.10
  for s in 0 1; do throttle; g=$((slot % 2)); c=$(( (slot % 12) * 3 ))-$(( (slot % 12) * 3 + 2 )); slot=$((slot + 1)); o=$D/XA_m${m}_dy${dy}_s$s
    ( run $g $c $PY stages/stage_continuous.py $COM --case $CASE --seed $s --out $o 2>&1 | grep --line-buffered -e '^{' -e Error -e Traceback > $o.log
      echo SDONE $m $dy $s $(date +%H:%M) >> $PR ) &
  done
done; wait
for cs in "${CASES[@]}"; do m=${cs%,*}; dy=${cs#*,}; CASE=fricE:0.6,$m,$dy,0.10
  for c in room_c0 room_rev_c0; do throttle; g=$((slot % 2)); cc=$(( (slot % 12) * 3 ))-$(( (slot % 12) * 3 + 2 )); slot=$((slot + 1))
    ( run $g $cc $PY scoring/course_eval_multi.py --params $LF --variant run --case $CASE --course courses/$c.json --reps 10 \
        --runs $D/XA_m${m}_dy${dy}_s0,$D/XA_m${m}_dy${dy}_s1 --it 4 --out $R/m${m}_dy${dy}_$c.json 2>&1 \
        | grep --line-buffered -v -e "limit reached" -e "solver iter" -e warn_overflow -e "^Module" > $R/m${m}_dy${dy}_$c.log
      echo EDONE $m $dy $c $(date +%H:%M) >> $PR ) &
  done
done; wait; echo ALLDONE $(date +%H:%M) >> $PR
