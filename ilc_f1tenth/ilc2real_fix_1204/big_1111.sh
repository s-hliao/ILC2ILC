#!/bin/bash
# big_1111.sh (2026-11-11, user: "barely anything changes in between stages, do the big step that we used on hardware"): the two fig 3 cells
# re-run with the HARDWARE stage settings (car_runs/stage_track.sh BIGSTEP=1 + DVSCALE=1.0, the six no-braking hardware evaluations):
# --cap 0.8 --tr-max 0.8 --anchor-w 10 --err-scale 0.10 1e9 1e9 1e9 1e9 1.0, 4 iterations. Every other argument = the original run's
# args.json; cars = the figure's car only. All 9 runs (s0-2 x ss9001-3) of each cell -> runs/screen/BIG_<original>.
cd /home/henry/ilc_ws/src/ilc_f1tenth/ilc2real_fix; source env_tight.sh >/dev/null 2>&1
export F1T_MU=0.6 F1T_PLANS=$PWD/plans_nom06 F1T_DEV_TIME=1 F1T_SPIN_RHO=3 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
PY=~/miniconda3/envs/f1t/bin/python; mkdir -p logs/big
one() { OLD=runs/screen/$1; CAR=$2; D=runs/screen/BIG_$1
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
  [ -f $D/summary.json ] || eval F1T_PROCS=2 taskset -c 0-29 $PY -u hw_stage.py $ARGS > logs/big/$(basename $D).log 2>&1
  echo "$(date +%H:%M) $D $( [ -f $D/summary.json ] && echo OK || echo FAILED)" >> logs/big/progress.txt; }
for s in 0 1 2; do for ss in 9001 9002 9003; do
  one SB_ethzp_freePPON_s${s}_ss$ss ax:mu=0.4000 &
  one PRACB_plastic_pnutdeep_freePPON_s${s}_ss$ss n04_harsh_steer &
done; done
wait; date > logs/big/DONE
