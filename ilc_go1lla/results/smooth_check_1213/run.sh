#!/bin/bash
# (12-13) chatter check of the smoothness fine-tunes vs their bases + nominal, hw controller closed loop, room_c0, gyro delay 12/16 ms
cd /home/henry/ilc_ws/src/ilc_go1lla; D=results/smooth_check_1213
for ms in 12 16; do for n in A3_delay_ar01 A3_ax_A3_motors vel2_s0; do
  CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu taskset -c 28-31 ~/venvs/pg0/bin/python hw/sim_closed_loop_cont.py --npz hw/policies/goal_$n.npz --course courses/room_c0.json --gyro-delay-ms $ms --cone elliptic --save-dir $D/${n}_$ms > $D/${n}_$ms.log 2>&1
done; done; echo ALLDONE > $D/done
