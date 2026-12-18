#!/bin/bash
# (12-14) find a sim case reproducing the hardware turn falls of the 'run' nets (hard turn at speed after a goal switch, roll outward)
cd /home/henry/ilc_ws/src/ilc_go1lla; D=results/turnfall_1214; P=runs/goalwalk/run_full_lambda/nomF_s0.pkl
run() { env XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=$1 taskset -c $2 /home/henry/venvs/pg0/bin/python scripts/course_eval_cont.py --params $P --variant run --case $4 --course $5 --out $D/$3.json > $D/$3.log 2>&1; }
( for mu in 0.6 0.4 0.3 0.2; do run 0 0-5 rev_mu$mu fricE:$mu courses/room_rev_c0.json; done ) &
( for mu in 0.4 0.3; do run 1 6-11 room_mu$mu fricE:$mu courses/room_c0.json; done; run 1 6-11 rev_rk2 fricE:0.6,1.8,0.4,0.10 courses/room_rev_c0.json; run 1 6-11 rev_mu04_rk1 fricE:0.4,1.05,0.4,0.10 courses/room_rev_c0.json ) &
wait; echo DONE > $D/done
