#!/bin/bash
# drwide_1124.sh (2026-11-24, user: "shouldn't DR have fixed them?"): the deployed PPO+DR / RMA recipe (freePPON_s0 / rmaN_s0 args.json:
# 6 plans square2fast/figfast x1.00/0.85/0.70, plans_nom06 at mu 0.6, init freeBCN_s0, dr 1.0, 300 iters, 1024 lanes) with ONLY the
# friction range widened to x0.4-1.2 (F1T_DR_MU, log-uniform; default x0.8-1.2) to cover the real car (~x0.5 rubber / x0.6 plastic).
# Control: the same recipe unchanged, retrained here (freePPONrep_s0 / rmaNrep_s0), so old vs wide differ only in the friction range.
cd "$(dirname "$0")"; source env_tight.sh
export F1T_MU=0.6 F1T_PLANS=$PWD/plans_nom06 F1T_SAFETY_EY=1.0 XLA_PYTHON_CLIENT_PREALLOCATE=false NUMBA_NUM_THREADS=1
unset XLA_FLAGS
PY=~/miniconda3/envs/f1t/bin/python; L=logs/drwide_1124
P="mocap_square2fast_b0_free mocap_square2fast_b0_free_v85 mocap_square2fast_b0_free_v70 mocap_figfast_b0_free mocap_figfast_b0_free_v85 mocap_figfast_b0_free_v70"
PPO="--init runs/freeBCN_s0/policy_final.npz --mode ppo --dr 1.0 --iters 300 --lanes 1024 --reward task --seed 0"
RMA="--init runs/freeBCN_s0/policy_final.npz --mode rma --dr 1.0 --iters 300 --lanes 1024 --reward task --seed 0 --hist 40 --adapt-iters 150 --p2-onpolicy 1 --p2-am 10.0"
( F1T_DR_MU="0.4 1.2" $PY -u ppo_dr.py --plans $P --out runs/freePPONwide_s0 $PPO --gpu 1 > $L/freePPONwide_s0.log 2>&1 ) &
( F1T_DR_MU="0.4 1.2" $PY -u ppo_dr.py --plans $P --out runs/rmaNwide_s0 $RMA --gpu 2 > $L/rmaNwide_s0.log 2>&1 ) &
( $PY -u ppo_dr.py --plans $P --out runs/freePPONrep_s0 $PPO --gpu 3 > $L/freePPONrep_s0.log 2>&1
  $PY -u ppo_dr.py --plans $P --out runs/rmaNrep_s0 $RMA --gpu 3 > $L/rmaNrep_s0.log 2>&1 ) &
wait; echo "$(date '+%F %T') DONE" > $L/done
