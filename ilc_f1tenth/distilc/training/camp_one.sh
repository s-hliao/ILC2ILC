#!/bin/bash
# The car campaign: one ILC stage on the 36 tier cars with the arguments of an earlier run, then the practised scorer. Plan and rules:
# src/paper/final/CAR_CAMPAIGN_1206.md. Finished steps are skipped when rerun. Two forms:
#
# camp_one.sh TAG NET SEED GOAL CPUSET PROCS ["EXTRA ARGS"]   (2026-12-06)
#   The published figure-2 run's arguments (runs/screen/SB_tier_<NET>_s<SEED>_ss9001_x8/summary.json: 8 iterations, beta 0.5, xi 0.05,
#   trust region <= 0.4, anchor 20, replay 0.5^age, ...) except --box 1 1 (the constrained step, CONSTRAINED_GN_1206.md), --goals GOAL, and
#   anchor plans [GOAL, figfast] when GOAL is not square2fast (which keeps the published [square2fast, figfast]). EXTRA ARGS come last and
#   override: the ablations, e.g. "--jac open", "--beta 1.0", "--tr 0 --cap 0.4", "--anchor-w 0", "--age-decay 0".
#   Scores every iteration: 4 starts, seed 701, 5 laps (ETHZ 2: a 20 s lap) -> runs/camp/<TAG>_<NET>_s<SEED>/sb_practised_runs.json.
#   Environment:  NOBOX=1    without the steering and current limits
#                 ITERS=16   iterations (default 8)
#                 HELDOUT=1  also score 4 unpractised tracks, 2 laps, its 0 2 4 6 8 (12 16) -> sb_heldout_runs.json
#   The anchor test (was camp_anchor.sh TAG NET SEED GOAL CPUSET PROCS ITERS ANCHOR_W BOX_OUT HELDOUT):
#                 ITERS=16 HELDOUT=1 camp_one.sh TAG NET SEED GOAL CPUSET PROCS "--anchor-w 0 --box-out hold"
#
# camp_one.sh --fig2 NET SEED CPUSET [PROCS]   (2026-11-10, was sbX_one.sh; figure 2, tier panel; makes the _x8 runs the first form reads)
#   The published run's arguments (runs/screen/SB_tier_<NET>_s<SEED>_ss9001) unchanged except 8 iterations (was 4)
#   -> runs/screen/..._ss9001_x8/sb_practised.json.
#   SELECTION RULE (written before any result): an arm's curve stops at the iteration with the lowest mean practised score over its runs x
#   cars; the last iteration (8) is reported beside it. Applied to every DistILC-stage arm (PPO + DR, RMA, ours, ours + DR).
cd "$(dirname "$(readlink -f "$0")")/.."; source env_tight.sh >/dev/null 2>&1
export F1T_MU=0.6 F1T_PLANS=$PWD/plans_nom06 F1T_DEV_TIME=1 F1T_SPIN_RHO=3 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu FADA_JIT=1
PY=~/miniconda3/envs/f1t/bin/python
if [ "$1" = --fig2 ]; then
  FIG2=1; TAG=fig2; NET=$2; SEED=$3; GOAL=mocap_square2fast_b0_free; CPUS=$4; P=${5:-8}; EXTRA=; IT=8; HELDOUT=
  SRC=runs/screen/SB_tier_${NET}_s${SEED}_ss9001; D=${SRC}_x8; LOGS=logs/sbX; OUT=sb_practised.json; KEEP=
else
  FIG2=0; TAG=$1; NET=$2; SEED=$3; GOAL=$4; CPUS=$5; P=$6; EXTRA=$7; IT=${ITERS:-8}
  SRC=runs/screen/SB_tier_${NET}_s${SEED}_ss9001_x8; D=runs/camp/${TAG}_${NET}_s${SEED}; LOGS=logs/camp; OUT=sb_practised_runs.json; KEEP=--runs
fi
[ -f $SRC/summary.json ] || { echo "camp_one.sh: no $SRC/summary.json to take the arguments from" >&2; exit 1; }
mkdir -p $LOGS $(dirname $D); LOG=$LOGS/$(basename $D)
ARGS=$($PY - $SRC/summary.json $D $GOAL $IT $FIG2 ${NOBOX:-0} <<'PYEOF'
import json, sys, shlex
src, out_dir, goal, iters, fig2, nobox = sys.argv[1:]
a = json.load(open(src))["args"]; a["out"] = out_dir; a["iters"] = int(iters)
if fig2 != "1":
    a["goals"] = [goal]
    if goal != "mocap_square2fast_b0_free": a["anchor_plans"] = [goal, "mocap_figfast_b0_free"]
    if nobox != "1": a["box"] = [1.0, 1.0]
out = []
for k, v in a.items():
    if v is None: continue
    f = "--" + k.replace("_", "-")
    if isinstance(v, list): out += [f] + [str(x) for x in v]
    else: out += [f, str(v)]
print(" ".join(shlex.quote(x) for x in out))
PYEOF
)
[ -f $D/summary.json ] || eval F1T_PROCS=$P taskset -c $CPUS $PY -u training/hw_stage.py $ARGS $EXTRA > $LOG.log 2>&1

TC=$($PY -c "import distilc_paths, mb_car as m; print(\"|\".join(sorted(k for k in m.REAL_CARS if k[:5] in (\"tiera\",\"tierb\",\"tierc\"))))" 2>/dev/null)
score() {  # OUT "ITERATIONS" LAPS "PLANS" LOG
  [ -f $D/summary.json ] && [ ! -s $D/$1 ] && LADDER_OUT=$1 LADDER_ITS="$2" LADDER_LAPS=$3 LADDER_PLANS="$4" LADDER_CARS="$TC" F1T_PROCS=$P \
    taskset -c $CPUS nice -n 5 $PY -u scoring/ladder_eval.py $KEEP $D >> $5 2>&1; }
LAPS=5; [[ $GOAL == ethz* ]] && LAPS=2
score $OUT "$(seq -s ' ' 0 $IT)" $LAPS $GOAL $LOG.eval.log
HITS="0 2 4 6 8"; [ $IT -gt 8 ] && HITS="$HITS 12 16"
[ "$HELDOUT" = 1 ] && score sb_heldout_runs.json "$HITS" 2 "mocap_peanut_b0_free mocap_oval165_b0_free_a40 mocap_stadT_b0_free mocap_figfast_b0_free" $LOG.heldout.log
echo "$(date +%m-%d_%H:%M) done $TAG $NET $SEED $( [ -s $D/$OUT ] && echo OK || echo FAILED) heldout=$( [ -s $D/sb_heldout_runs.json ] && echo OK || echo -)" >> $LOGS/progress.txt
