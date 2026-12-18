#!/bin/bash
# train_noend_1208.sh (2026-12-08, user: "investigate training as well"; walls only exist on the real car): the deployed PPO+DR / RMA recipe
# (freePPON_s0 / rmaN_s0 args.json: 6 plans square2fast/figfast x1.00/0.85/0.70, plans_nom06 at mu 0.6, init freeBCN_s0, dr 1.0, 300 its,
# 1024 lanes, reward task; RMA hist 40, adapt 150, p2-onpolicy, p2-am 10) with NO run end in training (F1T_TRAIN_NO_END=1: no wall /
# heading / stall end). Control: freePPONwall05_s0 = same code and seed WITH the ends (F1T_SAFETY_EY 0.5).
cd "$(dirname "$0")"
export F1T_MU=0.6 F1T_PLANS=$PWD/plans_nom06 XLA_PYTHON_CLIENT_PREALLOCATE=false NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=2
PY=~/miniconda3/envs/f1t/bin/python; L=logs/noend_1208
P="mocap_square2fast_b0_free mocap_square2fast_b0_free_v85 mocap_square2fast_b0_free_v70 mocap_figfast_b0_free mocap_figfast_b0_free_v85 mocap_figfast_b0_free_v70"
PPO="--init runs/freeBCN_s0/policy_final.npz --mode ppo --dr 1.0 --iters 300 --lanes 1024 --reward task"
RMA="--init runs/freeBCN_s0/policy_final.npz --mode rma --dr 1.0 --iters 300 --lanes 1024 --reward task --hist 40 --adapt-iters 150 --p2-onpolicy 1 --p2-am 10.0"
tr() { n=$1; shift; [ -f runs/$n/policy_final.npz ] || $PY -u ppo_dr.py --out runs/$n --plans $P "$@" > $L/$n.log 2>&1; echo "$(date +%m-%d_%H:%M) trained $n $([ -f runs/$n/policy_final.npz ] && echo OK || echo FAILED)" >> $L/progress.txt; }
( for s in 0 1 2; do F1T_TRAIN_NO_END=1 tr freePPONnoend_s$s $PPO --seed $s --gpu 0; done ) &
( for s in 0 1; do F1T_TRAIN_NO_END=1 tr rmaNnoend_s$s $RMA --seed $s --gpu 1; done ) &
( F1T_SAFETY_EY=0.5 tr freePPONwall05_s0 $PPO --seed 0 --gpu 3; F1T_TRAIN_NO_END=1 tr rmaNnoend_s2 $RMA --seed 2 --gpu 3 ) &
wait
echo "$(date +%m-%d_%H:%M) ALL_TRAIN_DONE" >> $L/progress.txt
