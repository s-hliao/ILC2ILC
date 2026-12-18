#!/bin/bash
# big3_1111.sh (2026-11-11, user on the peanut x1.5 fig 3 candidate: "excellent, this is perfect. would be nice to show something similar on
# an ethz track"): the peanut's broad shift came from its speed (x1.5: the rubber car runs wide around the whole lap); the ETHZ runs so far
# were x1.0 / x1.1 (median lap shift <= 10 cm). = big2_1111.sh's recipe (hardware stage settings: --cap 0.8 --tr-max 0.8 --anchor-w 10
# --err-scale ... 1.0, 4 iterations; PPO + DR) on the existing faster ETHZ plans ethzmobil43_b0_free_x120 / _x130 (plans_nom06, with K),
# every other argument = SB_ethzr_freePPON_s<s>_ss9001's args.json, both rubber cars, s0-2.
cd /home/henry/ilc_ws/src/ilc_f1tenth/ilc2real_fix; source env_tight.sh >/dev/null 2>&1
export F1T_MU=0.6 F1T_PLANS=$PWD/plans_nom06 F1T_DEV_TIME=1 F1T_SPIN_RHO=3 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
PY=~/miniconda3/envs/f1t/bin/python; mkdir -p logs/big3
one() { OLD=runs/screen/$1; CAR=$2; GOAL=$3; D=runs/screen/BIG_$1_$4
  ARGS=$($PY - $OLD/args.json $D "$CAR" "$GOAL" <<'PYEOF'
import json, sys, shlex
a = json.load(open(sys.argv[1])); a["out"] = sys.argv[2]; a["cars"] = [sys.argv[3]]; a["goals"] = [sys.argv[4]]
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
  [ -f $D/summary.json ] || eval F1T_PROCS=2 taskset -c 0-29 $PY -u hw_stage.py $ARGS > logs/big3/$(basename $D).log 2>&1
  echo "$(date +%H:%M) $D $( [ -f $D/summary.json ] && echo OK || echo FAILED)" >> logs/big3/progress.txt; }
for s in 0 1 2; do for x in 120 130; do
  one SB_ethzr_freePPON_s${s}_ss9001 ax:mu=1.667 ethzmobil43_b0_free_x$x x${x}_r1667 &
  one SB_ethzr_freePPON_s${s}_ss9001 ax:mu=1.833,mass=1.1 ethzmobil43_b0_free_x$x x${x}_r1833 &
done; done
wait; date > logs/big3/DONE
