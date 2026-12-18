#!/bin/bash
# big2_1111.sh (2026-11-11, user: "i need a general trajectory that does a lot of shifting ... has to be significant at those spread
# out points"): ~/flow_fig3_1111/shift_screen.py over all 5306 saved stage runs (all_screen.json; rank_shift.py: fraction of the lap
# whose path moves > 0.30 m zero-shot -> last, last rms <= 0.35 m and <= 0.6 x zero-shot) -> the PPO+DR cells with the broadest
# shift: rubber peanut x150 (both rubber cars), rubber ETHZMobil (mu 1.667), plus the plastic square mu x0.4 (the most perturbed
# plastic car on the hardware track). Re-run with the HARDWARE stage settings (= big_1111.sh: --cap 0.8 --tr-max 0.8 --anchor-w 10
# --err-scale ... 1.0, 4 iterations), every other argument = the original run's args.json, cars = that car only. s0-2 x ss9001.
cd /home/henry/ilc_ws/src/ilc_f1tenth/ilc2real_fix; source env_tight.sh >/dev/null 2>&1
export F1T_MU=0.6 F1T_PLANS=$PWD/plans_nom06 F1T_DEV_TIME=1 F1T_SPIN_RHO=3 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
PY=~/miniconda3/envs/f1t/bin/python; mkdir -p logs/big2
one() { OLD=runs/screen/$1; CAR=$2; D=runs/screen/BIG_$1_$3
  ARGS=$($PY - $OLD/args.json $D "$CAR" <<'PYEOF'
import json, sys, shlex
a = json.load(open(sys.argv[1])); a["out"] = sys.argv[2]; a["cars"] = [sys.argv[3]]
a["cap"] = 0.8; a["tr_max"] = 0.8; a["anchor_w"] = 10.0; a["iters"] = 4
a["err_scale"] = list(a["err_scale"][:5]) + [1.0]
out = []
for k, v in a.items():
    if v is None or v is False: continue
    f = "--" + k.replace("_", "-")
    if v is True: out += [f]
    elif isinstance(v, list): out += [f] + [str(x) for x in v]
    else: out += [f, str(v)]
print(" ".join(shlex.quote(x) for x in out))
PYEOF
)
  [ -f $D/summary.json ] || eval F1T_PROCS=2 taskset -c 0-29 $PY -u hw_stage.py $ARGS > logs/big2/$(basename $D).log 2>&1
  echo "$(date +%H:%M) $D $( [ -f $D/summary.json ] && echo OK || echo FAILED)" >> logs/big2/progress.txt; }
for s in 0 1 2; do
  one SB_peax150_freePPON_s${s}_ss9001 ax:mu=1.833,mass=1.1 r1833 &
  one SB_peax150_freePPON_s${s}_ss9001 ax:mu=1.667 r1667 &
  one SB_ethzr_freePPON_s${s}_ss9001 ax:mu=1.667 r1667 &
  one SB_plastic_freePPON_s${s}_ss9001 ax:mu=0.4000 p04 &
done
wait; date > logs/big2/DONE
