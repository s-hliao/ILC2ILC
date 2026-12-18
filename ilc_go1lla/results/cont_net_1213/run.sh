#!/bin/bash
# (12-13) hw-controller closed loop (CPU), continuous room_c0, gyro delay 12 ms: ck026 vs continuous-trained ck026 (s0, s1); + payload
cd /home/henry/ilc_ws/src/ilc_go1lla; D=results/cont_net_1213
for c in nominal payload:2.27,-0.10,0.08; do for n in ck026_lightdr ck026_cont_s0 ck026_cont_s1; do
  t=${n}_${c%%:*}
  CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu taskset -c 28-31 ~/venvs/pg0/bin/python hw/sim_closed_loop_cont.py --npz hw/policies/goal_$n.npz --case $c --course courses/room_c0.json --gyro-delay-ms 12 --cone elliptic --save-dir $D/$t > $D/$t.log 2>&1
done; done
echo ALLDONE > $D/done
