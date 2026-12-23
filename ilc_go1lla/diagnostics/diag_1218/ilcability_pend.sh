#!/bin/bash
# (12-18) Pendulum walker ILC-ability (results/ilcability_1218/PASS_RULE.md). Waits for the continued training (runs/pend_1218/pend_L40_s0b),
# then C1 (zero-shot gap, matcha GPU 3) and C3/C4 on Lambda: stage_pendulum.py on ONE fixed course repeated, TRUE vs NOMINAL pole G,
# cap 0.03 / 0.1, room_c0 / room_rev_c0, real pole = tip 0.45 kg (x1.5), 5 iterations + a final scoring pass.
cd ~/ilc_ws/src/ilc_go1lla
until grep -q "^DONE wall_s" runs/pend_1218/pend_L40_s0b.out; do grep -q Traceback runs/pend_1218/pend_L40_s0b.out && exit 1; sleep 60; done
P=runs/pend_1218/pend_L40_s0b/params.pkl; L=henry@172.26.86.229
rsync -az --exclude __pycache__ ilc_go1lla stages courses $L:distilc_1218/ilc_go1lla/ && ssh $L 'mkdir -p ~/distilc_1218/ilc_go1lla/runs/pend_1218/pend_L40_s0b' && rsync -az $P $L:distilc_1218/ilc_go1lla/$P
ssh $L "cd ~/distilc_1218/ilc_go1lla; export LD_LIBRARY_PATH=/home/henry/nvidia_595.99.02/root/usr/lib/x86_64-linux-gnu XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2
  D=runs/ilcability_1218; mkdir -p \$D; i=0
  for c in room_c0 room_rev_c0; do for orc in 1 0; do for cap in 0.03 0.1; do o=\$D/PEND_\${c}_oracle\${orc}_cap\${cap}
    (CUDA_VISIBLE_DEVICES=\$((i % 2)) taskset -c \$((4 * i))-\$((4 * i + 3)) setsid nohup ~/venvs/pg0c/bin/python stages/stage_pendulum.py --params $P --real-pole 0.45 0.40 0.0 \
      --room -2.39 1.92 -2.56 2.50 --fixed-course courses/\$c.json --oracle-G \$orc --cap \$cap --iters 5 --out \$o 2>&1 | grep --line-buffered -e '^{' -e Error -e Traceback > \$o.log &)
    i=\$((i + 1)); done; done; done"
CUDA_VISIBLE_DEVICES=3 XLA_PYTHON_CLIENT_PREALLOCATE=false /home/henry/venvs/pg0/bin/python diagnostics/diag_1218/pend_zs.py $P 2>&1 | grep -E "falls/run|Traceback" > diagnostics/diag_1218/pend_zs_s0b.out
echo DONE >> diagnostics/diag_1218/pend_zs_s0b.out
