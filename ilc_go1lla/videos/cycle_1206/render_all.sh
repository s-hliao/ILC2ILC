#!/bin/bash
# 2026-12-06: training-cycle videos (scripts/render_training_cycle.py), 4x and 1x, 24 held-out goals. matcha GPU3 (shared), cores 14-15.
cd ~/ilc_ws/src/ilc_go1lla
R() { XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=3 taskset -c 14-15 ~/venvs/pg0/bin/python scripts/render_training_cycle.py "$@" 2>&1 \
       | grep -v -e "solver iter" -e "warn_overflow" -e "iterations limit" | grep '"out"'; }
O=videos/cycle_1206; FE=foamE:0.1,0.05,2.0
for sp in 4 1; do
  R --run runs/gstage/fromlambda/long2_rmaS_time_s0 --params runs/goalwalk/rmaT2_A3/params.pkl --rma-adapt runs/goalwalk/rmaT2_A3/adapt.pkl \
    --case $FE --dist 1.0 --seed 0 --speed $sp --label "RMA student" --out $O/cycle_rma_foam_time_s0_${sp}x.mp4
  R --run runs/gstage/fromlambda/ck026_prog_s1 --params runs/goalwalk/A3ck/s00026214400/params.pkl \
    --case $FE --dist 1.0 --seed 1 --speed $sp --label "cheap DR, 4 % of full training" --out $O/cycle_cheapDR_foam_prog_s1_${sp}x.mp4
  R --run runs/gstage/long2_A3_prog_s0 --params runs/goalwalk/L_ax_A3_motors/params.pkl \
    --case $FE --dist 1.0 --seed 0 --speed $sp --label "full DR A3" --out $O/cycle_fullDR_foam_prog_s0_${sp}x.mp4
done
echo DONE > $O/render.done
