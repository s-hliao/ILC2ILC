#!/bin/bash
cd /home/henry/ilc_ws/src/ilc_go1lla; D=results/pert_1213; P=runs/goalwalk/run_full_lambda/lightF_s0.pkl
run() { env XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=2 taskset -c 24-29 /home/henry/venvs/pg0/bin/python scripts/course_eval_cont.py --params $P --variant run --case $2 --course courses/room_c0.json --out $D/$1.json > $D/$1.log 2>&1; }
run lightF_base fricE:0.6; run lightF_rk2_dy04 fricE:0.6,1.8,0.4,0.10; run lightF_rk2_dy03 fricE:0.6,1.8,0.3,0.10; run lightF_rk1_dy04 fricE:0.6,1.05,0.4,0.10
echo DONE > $D/racket_done
