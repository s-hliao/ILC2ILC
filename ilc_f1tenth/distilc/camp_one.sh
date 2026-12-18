#!/bin/bash
# camp_one.sh TAG NET SEED GOAL CPUSET PROCS ["EXTRA ARGS"] (2026-12-06, user: "rerun all the car experiments as necessary for the paper",
# "run ablations as well", "run on more complex tracks"; plan + rules: src/paper/final/CAR_CAMPAIGN_1206.md, written before launch).
# One DistILC_deploy stage run with EXACTLY the published figure-2 run's args (runs/screen/SB_tier_<NET>_s<SEED>_ss9001_x8/summary.json:
# 36 tier cars, 8 iterations, beta 0.5, xi 0.05, trust region <= 0.4, anchor 20, replay 0.5^age, ...) except:
#   --box 1 1 (the constrained step, CONSTRAINED_GN_1206.md) unless NOBOX=1;  --goals GOAL;  anchor plans [GOAL, figfast] when GOAL is not
#   square2fast (square2fast keeps the published [square2fast, figfast]);  EXTRA ARGS appended last (they override: the ablations).
# Then the practised scorer with per-run records + combined score (ladder_eval.py --runs: its 0-8, seed 701, 4 starts, LAPS laps on GOAL;
# LAPS 5, ETHZ 2 (a 20 s lap)). Out: runs/camp/<TAG>_<NET>_s<SEED>/{summary.json, its/, sb_practised_runs.json}.
cd "$(dirname "$(readlink -f "$0")")"; source env_tight.sh >/dev/null 2>&1
export F1T_MU=0.6 F1T_PLANS=$PWD/plans_nom06 F1T_DEV_TIME=1 F1T_SPIN_RHO=3 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu FADA_JIT=1
PY=~/miniconda3/envs/f1t/bin/python; mkdir -p logs/camp runs/camp
TAG=$1; NET=$2; SEED=$3; GOAL=$4; CPUS=$5; P=$6; EXTRA=$7
SRC=runs/screen/SB_tier_${NET}_s${SEED}_ss9001_x8; D=runs/camp/${TAG}_${NET}_s${SEED}
ARGS=$($PY - $SRC/summary.json $D $GOAL ${NOBOX:-0} <<'PYEOF'
import json, sys, shlex
a = json.load(open(sys.argv[1]))["args"]; a["out"] = sys.argv[2]; a["iters"] = 8; g = sys.argv[3]
a["goals"] = [g]
if g != "mocap_square2fast_b0_free": a["anchor_plans"] = [g, "mocap_figfast_b0_free"]
if sys.argv[4] != "1": a["box"] = [1.0, 1.0]
out = []
for k, v in a.items():
    if v is None: continue
    f = "--" + k.replace("_", "-")
    if isinstance(v, list): out += [f] + [str(x) for x in v]
    else: out += [f, str(v)]
print(" ".join(shlex.quote(x) for x in out))
PYEOF
)
LAPS=5; [[ $GOAL == ethz* ]] && LAPS=2
[ -f $D/summary.json ] || eval F1T_PROCS=$P taskset -c $CPUS $PY -u training/hw_stage.py $ARGS $EXTRA > logs/camp/$(basename $D).log 2>&1
TC=$($PY -c "import distilc_paths, mb_car as m; print(\"|\".join(sorted(k for k in m.REAL_CARS if k[:5] in (\"tiera\",\"tierb\",\"tierc\"))))" 2>/dev/null)
[ -f $D/summary.json ] && [ ! -s $D/sb_practised_runs.json ] && LADDER_ITS="0 1 2 3 4 5 6 7 8" LADDER_OUT=sb_practised_runs.json LADDER_LAPS=$LAPS \
  LADDER_PLANS=$GOAL LADDER_CARS="$TC" F1T_PROCS=$P taskset -c $CPUS nice -n 5 $PY -u scoring/ladder_eval.py --runs $D >> logs/camp/$(basename $D).eval.log 2>&1
echo "$(date +%m-%d_%H:%M) done $TAG $NET $SEED $( [ -s $D/sb_practised_runs.json ] && echo OK || echo FAILED)" >> logs/camp/progress.txt
