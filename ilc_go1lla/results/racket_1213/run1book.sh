#!/bin/bash
# (12-13) 1 book (~0.75 kg) + racket (~0.3 kg) -> ~1.05 kg at dy 0.3/0.4/0.5, dz 0.10 (INFERRED masses)
cd /home/henry/ilc_ws/src/ilc_go1lla; D=results/racket_1213
PY=/home/henry/venvs/pg0/bin/python; X=XLA_PYTHON_CLIENT_PREALLOCATE=false
NOM=runs/goalwalk/L_vel2_s0/params.pkl; CK=runs/goalwalk/A3ck/s00026214400/params.pkl
run() { env $X CUDA_VISIBLE_DEVICES=$1 taskset -c $2 $PY scripts/course_eval_cont.py --params $3 --case $5 --course courses/room_c0.json --out $D/$4.json > $D/$4.log 2>&1; }
( for dy in 0.3 0.4 0.5; do run 3 8-11 $CK ck026_1b_dy$dy fricE:0.6,1.05,$dy,0.10; done ) &
( for dy in 0.3 0.4 0.5; do run 2 12-15 $NOM nom_1b_dy$dy fricE:0.6,1.05,$dy,0.10; done ) &
wait; echo ALLDONE > $D/done1b
