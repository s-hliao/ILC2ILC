#!/bin/bash
# 2026-12-06: walk-by-walk training videos (scripts/render_training_sequential.py), user: "imagine that the walks are occurring sequentially";
# 40 walks = the hardware budget (+ one full 432-walk run at 8x). matcha GPU3 after the pay3R box re-eval, cores 22-23.
cd ~/ilc_ws/src/ilc_go1lla
until [ -f runs/gstage/reeval_pay3R_box.json ]; do sleep 60; done
R() { XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=3 taskset -c 22-23 ~/venvs/pg0/bin/python scripts/render_training_sequential.py "$@" 2>&1 \
       | grep -v -e "solver iter" -e "warn_overflow" -e "iterations limit" | grep '"out"'; }
O=videos/cycle_1206; FE=foamE:0.1,0.05,2.0; L=runs/gstage/fromlambda; G=runs/goalwalk
RMA="--run $L/long2_rmaS_time_s0 --params $G/rmaT2_A3/params.pkl --rma-adapt $G/rmaT2_A3/adapt.pkl --case $FE --dist 1.0 --seed 0 --label RMA-student"
CK="--run $L/ck026_prog_s1 --params $G/A3ck/s00026214400/params.pkl --case $FE --dist 1.0 --seed 1 --label cheap-DR"
A3="--run runs/gstage/long2_A3_prog_s0 --params $G/L_ax_A3_motors/params.pkl --case $FE --dist 1.0 --seed 0 --label full-DR-A3"
P3="--run runs/gstage/pay3R_progress_s1 --params $G/L_vel2_s0/params.pkl --case payload3R --dist 1.5 --seed 1 --practice 4 --label nominal-net-old-step"
P3B="--run runs/gstage/pay3Rbox_progress_s0 --params $G/L_vel2_s0/params.pkl --case payload3R --dist 1.5 --seed 0 --practice 4 --label nominal-net-constrained-step"
R $RMA --walks 40 --speed 1 --out $O/seq40_rma_foam_1x.mp4
R $CK --walks 40 --speed 1 --out $O/seq40_cheapDR_foam_1x.mp4
R $A3 --walks 40 --speed 1 --out $O/seq40_fullDR_foam_1x.mp4
R $P3B --walks 40 --speed 1 --out $O/seq40_payload3kg_constrained_1x.mp4
R $P3 --walks 40 --speed 1 --out $O/seq40_payload3kg_oldstep_1x.mp4
R $RMA --walks 432 --speed 8 --heldout 24 --out $O/seq432_rma_foam_8x.mp4
echo DONE > $O/render_seq.done
