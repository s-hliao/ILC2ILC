#!/bin/bash
# 2026-12-08: A3 DR checkpoint at 13.1M steps (ck013) zero-shot on the 5 softest realistic grades + nominal (24 bearings, 1 m), as grades_zs_1207
cd ~/ilc_ws/src/ilc_go1lla
for c in foamE:0.1,0.02,1,0.5 foamE:0.1,0.03,1,0.5 foamE:0.1,0.05,1,0.8 foamE:0.06,0.05,2,0.5 foamE:0.04,0.01,2,0.8 nominal; do
  t=$(echo $c | tr ':,' '__')
  CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 ~/venvs/pg0/bin/python scripts/reeval_goalwalk.py --params runs/goalwalk/A3ck/s00013107200/params.pkl --case $c --cone elliptic --dist 1.0 --bearings 24 --out results/grades_zs_1208/ck013__$t.json 2>&1 | grep -v "solver iter\|warn_overflow" | tail -1
done
echo ALLDONE
