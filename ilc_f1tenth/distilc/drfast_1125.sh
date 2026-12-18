#!/bin/bash
# drfast_1125.sh (2026-11-25, user: "would training in sim to be faster fix this?"): the deployed PPO+DR / RMA recipe (as drwide_1124.sh)
# on the 6 training plans PLUS faster versions of the same two tracks (square2fast x1.10 / x1.20, figfast x1.20), seed 0.
#   freePPONfast_s0      default friction DR (x0.8-1.2): speed alone
#   freePPONfastwide_s0  friction DR x0.4-1.2: speed + low grip
#   rmaNfastwide_s0      RMA, friction DR x0.4-1.2
# Controls already trained: freePPONrep_s0 / freePPONwide_s0 / rmaNwide_s0 (drwide_1124.sh). Evaluated by drcheck_1124.py.
cd "$(dirname "$0")"; source env_tight.sh
export F1T_MU=0.6 F1T_PLANS=$PWD/plans_nom06 F1T_SAFETY_EY=1.0 XLA_PYTHON_CLIENT_PREALLOCATE=false NUMBA_NUM_THREADS=1
unset XLA_FLAGS
PY=~/miniconda3/envs/f1t/bin/python; L=logs/drfast_1125; mkdir -p $L
P="mocap_square2fast_b0_free mocap_square2fast_b0_free_v85 mocap_square2fast_b0_free_v70 mocap_figfast_b0_free mocap_figfast_b0_free_v85 mocap_figfast_b0_free_v70 mocap_square2fast_b0_free_x110 mocap_square2fast_b0_free_x120 mocap_figfast_b0_free_x120"
PPO="--init runs/freeBCN_s0/policy_final.npz --mode ppo --dr 1.0 --iters 300 --lanes 1024 --reward task --seed 0"
RMA="--init runs/freeBCN_s0/policy_final.npz --mode rma --dr 1.0 --iters 300 --lanes 1024 --reward task --seed 0 --hist 40 --adapt-iters 150 --p2-onpolicy 1 --p2-am 10.0"
( $PY -u ppo_dr.py --plans $P --out runs/freePPONfast_s0 $PPO --gpu 1 > $L/freePPONfast_s0.log 2>&1 ) &
( F1T_DR_MU="0.4 1.2" $PY -u ppo_dr.py --plans $P --out runs/freePPONfastwide_s0 $PPO --gpu 2 > $L/freePPONfastwide_s0.log 2>&1 ) &
( F1T_DR_MU="0.4 1.2" $PY -u ppo_dr.py --plans $P --out runs/rmaNfastwide_s0 $RMA --gpu 3 > $L/rmaNfastwide_s0.log 2>&1 ) &
wait; echo "$(date '+%F %T') DONE" > $L/done
