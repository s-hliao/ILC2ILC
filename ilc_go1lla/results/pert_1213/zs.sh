#!/bin/bash
# (12-13) zero-shot screen of consistent perturbations, from-scratch nominal 'run' net (nomF_s0), room_c0 continuous, elliptic
cd /home/henry/ilc_ws/src/ilc_go1lla; D=results/pert_1213; P=runs/goalwalk/run_full_lambda/nomF_s0.pkl
run() { env XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=$1 taskset -c $2 /home/henry/venvs/pg0/bin/python scripts/course_eval_cont.py --params $P --variant run --case $4 --course courses/room_c0.json --out $D/$3.json > $D/$3.log 2>&1; }
( run 0 0-5 base fricE:0.6; run 0 0-5 yaw5 yawE:5; run 0 0-5 yaw10 yawE:10; run 0 0-5 yaw20 yawE:20 ) &
( run 1 6-11 weakFR50 weakE:FR,0.5; run 1 6-11 weakFR35 weakE:FR,0.35; run 1 6-11 deadFR weakE:FR,0.0; run 1 6-11 deadRL weakE:RL,0.0 ) &
( run 2 12-17 padFR2 padE:FR,0.02; run 2 12-17 padFR3 padE:FR,0.03; run 2 12-17 padRR3 padE:RR,0.03 ) &
( run 3 18-23 drag10 dragE:10; run 3 18-23 drag20 dragE:20; run 3 18-23 drag30 dragE:30 ) &
wait; echo DONE > $D/zs_done
