#!/bin/bash
# sbX_one.sh "NET SEED" CPUSET (2026-11-10, user: "run a couple extra laps on DistILC improvement for rma and our methods, choose the best one
# it converges to and stop there (may be rebounds as is common in ILC)"): figure 2 tier-panel SB stage with EXACTLY the published run's
# arguments (runs/screen/SB_tier_<net>_s<seed>_ss9001/args.json) except --iters 8 (was 4) and --out (..._x8); then the practised scorer
# (ladder_eval.py, its 0-8, seed 701, 4 starts, 5 laps -> sb_practised.json), as sbJ_one.sh.
# SELECTION RULE (written before any result): an arm's curve stops at the iteration with the lowest mean practised score over its runs x cars;
# the last iteration (8) is reported beside it. Applied to every DistILC-stage arm (PPO + DR, RMA, ours, ours + DR).
cd "$(dirname "$(readlink -f "$0")")"; source env_tight.sh >/dev/null 2>&1
export F1T_MU=0.6 F1T_PLANS=$PWD/plans_nom06 F1T_DEV_TIME=1 F1T_SPIN_RHO=3 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu FADA_JIT=1
PY=~/miniconda3/envs/f1t/bin/python; mkdir -p logs/sbX
read NET SEED <<< "$1"; CPUS=$2; P=8
OLD=runs/screen/SB_tier_${NET}_s${SEED}_ss9001; D=runs/screen/SB_tier_${NET}_s${SEED}_ss9001_x8
ARGS=$($PY - $OLD/summary.json $D <<'PYEOF'
import json, sys, shlex
a = json.load(open(sys.argv[1]))["args"]; a["out"] = sys.argv[2]; a["iters"] = 8
out = []
for k, v in a.items():
    if v is None: continue
    f = "--" + k.replace("_", "-")
    if isinstance(v, list): out += [f] + [str(x) for x in v]
    else: out += [f, str(v)]
print(" ".join(shlex.quote(x) for x in out))
PYEOF
)
[ -f $D/summary.json ] || eval F1T_PROCS=$P taskset -c $CPUS $PY -u training/hw_stage.py $ARGS > logs/sbX/$(basename $D).log 2>&1
TC=$($PY -c "import distilc_paths, mb_car as m; print(\"|\".join(sorted(k for k in m.REAL_CARS if k[:5] in (\"tiera\",\"tierb\",\"tierc\"))))" 2>/dev/null)
[ -f $D/summary.json ] && [ ! -s $D/sb_practised.json ] && LADDER_ITS="0 1 2 3 4 5 6 7 8" LADDER_OUT=sb_practised.json LADDER_LAPS=5 \
  LADDER_PLANS=mocap_square2fast_b0_free LADDER_CARS="$TC" F1T_PROCS=$P taskset -c $CPUS nice -n 5 $PY -u scoring/ladder_eval.py $D >> logs/sbX/$(basename $D).eval.log 2>&1
echo "$(date +%H:%M) done $1 $( [ -s $D/sb_practised.json ] && echo OK || echo FAILED)" >> logs/sbX/progress.txt
