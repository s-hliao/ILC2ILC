#!/bin/bash
# sbBOX_one.sh "NET SEED" CPUSET PROCS (2026-12-06, user: "change the update law in a principled way to account for actuation limits" /
# "recalculate via constrained optimization the gauss-newton step given the actuator limits"): the figure-2 tier-panel SB stage with EXACTLY
# sbX_one.sh's arguments (the published _x8 run's args: 8 iterations, square2fast, 36 tier cars) plus --box 1 1 (the GN step is the box-
# constrained regularized least squares, |u + du| <= steering lock / current limits), out ..._x8box; then the practised scorer with per-run
# records and the combined score (ladder_eval_runs.py, its 0-8, seed 701, 4 starts, 5 laps -> sb_practised_runs.json), as rescore_comb_1204.sh.
# COMPARISON RULE (written before any result; the no-box arm = the existing _x8 runs, same args / seeds / scorer):
#  - each arm's score = the pooled combined score at its best iteration (sbX_one.sh's selection rule), as % of its own zero-shot;
#  - report per network (PPO + DR, RMA) and pooled: box vs no-box % change, paired per (seed, car) sign test, spin-outs, and the fraction
#    of the selected iteration's applied steering at the lock (|delta_cmd| >= 0.98 lock);
#  - ADOPT the box step unless it is worse than no-box by more than 5 points of zero-shot (pooled over both networks) or has more
#    spin-outs; it is the principled step (targets the car can apply), so a small loss is not grounds to reject it (user decides).
cd "$(dirname "$(readlink -f "$0")")"; source env_tight.sh >/dev/null 2>&1
export F1T_MU=0.6 F1T_PLANS=$PWD/plans_nom06 F1T_DEV_TIME=1 F1T_SPIN_RHO=3 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu FADA_JIT=1
PY=~/miniconda3/envs/f1t/bin/python; mkdir -p logs/sbBOX
read NET SEED <<< "$1"; CPUS=$2; P=${3:-5}
SRC=runs/screen/SB_tier_${NET}_s${SEED}_ss9001_x8; D=runs/screen/SB_tier_${NET}_s${SEED}_ss9001_x8box
ARGS=$($PY - $SRC/summary.json $D <<'PYEOF'
import json, sys, shlex
a = json.load(open(sys.argv[1]))["args"]; a["out"] = sys.argv[2]; a["iters"] = 8; a["box"] = [1.0, 1.0]
out = []
for k, v in a.items():
    if v is None: continue
    f = "--" + k.replace("_", "-")
    if isinstance(v, list): out += [f] + [str(x) for x in v]
    else: out += [f, str(v)]
print(" ".join(shlex.quote(x) for x in out))
PYEOF
)
[ -f $D/summary.json ] || eval F1T_PROCS=$P taskset -c $CPUS $PY -u hw_stage.py $ARGS > logs/sbBOX/$(basename $D).log 2>&1
TC=$($PY -c "import mb_car as m; print(\"|\".join(sorted(k for k in m.REAL_CARS if k[:5] in (\"tiera\",\"tierb\",\"tierc\"))))" 2>/dev/null)
[ -f $D/summary.json ] && [ ! -s $D/sb_practised_runs.json ] && LADDER_ITS="0 1 2 3 4 5 6 7 8" LADDER_OUT=sb_practised_runs.json LADDER_LAPS=5 \
  LADDER_PLANS=mocap_square2fast_b0_free LADDER_CARS="$TC" F1T_PROCS=$P taskset -c $CPUS nice -n 5 $PY -u ladder_eval_runs.py $D >> logs/sbBOX/$(basename $D).eval.log 2>&1
echo "$(date +%H:%M) done $1 $( [ -s $D/sb_practised_runs.json ] && echo OK || echo FAILED)" >> logs/sbBOX/progress.txt
