#!/bin/bash
# (12-13) racket payload: 2 books (~1.5 kg) on a racket head out to the SIDE, handle centred -> ~1.8 kg point mass at dy 0.3/0.4/0.5 m, dz 0.10
# (INFERRED masses; the point mass's parallel-axis inertia is included by walkenv.perturb_model). room_c0, continuous, zero-shot.
cd /home/henry/ilc_ws/src/ilc_go1lla; D=results/racket_1213
PY=/home/henry/venvs/pg0/bin/python; X=XLA_PYTHON_CLIENT_PREALLOCATE=false
NOM=runs/goalwalk/L_vel2_s0/params.pkl; CK=runs/goalwalk/A3ck/s00026214400/params.pkl
run() { env $X CUDA_VISIBLE_DEVICES=$1 taskset -c $2 $PY scripts/course_eval_cont.py --params $3 --case $5 --course courses/room_c0.json --out $D/$4.json > $D/$4.log 2>&1; }
( for dy in 0.3 0.4 0.5; do run 0 0-3 $CK ck026_dy$dy fricE:0.6,1.8,$dy,0.10; done ) &
( for dy in 0.3 0.4 0.5; do run 1 4-7 $NOM nom_dy$dy fricE:0.6,1.8,$dy,0.10; done ) &
wait; echo ALLDONE > $D/done
