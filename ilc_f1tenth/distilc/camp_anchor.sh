#!/bin/bash
# camp_anchor.sh TAG NET SEED GOAL CPUSET PROCS ITERS ANCHOR_W BOX_OUT HELDOUT   (2026-12-06 night, user: "do some extensive testing before we
# drop [the anchor]"; plan + decision rule: src/paper/final/CAR_CAMPAIGN_1206.md "Anchor test", written before launch).
# = camp_one.sh (the published fig-2 SB args from runs/screen/SB_tier_<NET>_s<SEED>_ss9001_x8, --box 1 1, anchor plans [GOAL, figfast] off
# square2fast) with --iters ITERS --anchor-w ANCHOR_W --box-out BOX_OUT. If runs/camp/<TAG>_<NET>_s<SEED>/summary.json exists, no training.
# Scoring: practised (ladder_eval.py --runs, its 0..ITERS, seed 701, 4 starts, 5 laps / ETHZ 2) -> sb_practised_runs.json, unless present;
# HELDOUT=1: also 4 held-out tracks (peanut, oval165_a40, stadT, figfast = the published anchor plan), 2 laps, its 0 2 4 6 8 (+12 16)
# -> sb_heldout_runs.json.
cd "$(dirname "$(readlink -f "$0")")"; source env_tight.sh >/dev/null 2>&1
export F1T_MU=0.6 F1T_PLANS=$PWD/plans_nom06 F1T_DEV_TIME=1 F1T_SPIN_RHO=3 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu FADA_JIT=1
PY=~/miniconda3/envs/f1t/bin/python; mkdir -p logs/camp runs/camp
TAG=$1; NET=$2; SEED=$3; GOAL=$4; CPUS=$5; P=$6; IT=$7; AW=$8; BO=$9; HO=${10}
SRC=runs/screen/SB_tier_${NET}_s${SEED}_ss9001_x8; D=runs/camp/${TAG}_${NET}_s${SEED}
ARGS=$($PY - $SRC/summary.json $D $GOAL $IT $AW $BO <<'PYEOF'
import json, sys, shlex
a = json.load(open(sys.argv[1]))["args"]; a["out"] = sys.argv[2]; g = sys.argv[3]
a["iters"] = int(sys.argv[4]); a["anchor_w"] = float(sys.argv[5]); a["box_out"] = sys.argv[6]; a["box"] = [1.0, 1.0]; a["goals"] = [g]
if g != "mocap_square2fast_b0_free": a["anchor_plans"] = [g, "mocap_figfast_b0_free"]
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
[ -f $D/summary.json ] || eval F1T_PROCS=$P taskset -c $CPUS $PY -u training/hw_stage.py $ARGS > logs/camp/$(basename $D).log 2>&1
TC=$($PY -c "import distilc_paths, mb_car as m; print(\"|\".join(sorted(k for k in m.REAL_CARS if k[:5] in (\"tiera\",\"tierb\",\"tierc\"))))" 2>/dev/null)
ITS=$(seq -s ' ' 0 $IT)
[ -f $D/summary.json ] && [ ! -s $D/sb_practised_runs.json ] && LADDER_ITS="$ITS" LADDER_OUT=sb_practised_runs.json LADDER_LAPS=$LAPS \
  LADDER_PLANS=$GOAL LADDER_CARS="$TC" F1T_PROCS=$P taskset -c $CPUS nice -n 5 $PY -u scoring/ladder_eval.py --runs $D >> logs/camp/$(basename $D).eval.log 2>&1
HITS="0 2 4 6 8"; [ $IT -gt 8 ] && HITS="0 2 4 6 8 12 16"
[ "$HO" = 1 ] && [ -f $D/summary.json ] && [ ! -s $D/sb_heldout_runs.json ] && LADDER_ITS="$HITS" LADDER_OUT=sb_heldout_runs.json LADDER_LAPS=2 \
  LADDER_PLANS="mocap_peanut_b0_free mocap_oval165_b0_free_a40 mocap_stadT_b0_free mocap_figfast_b0_free" LADDER_CARS="$TC" F1T_PROCS=$P \
  taskset -c $CPUS nice -n 5 $PY -u scoring/ladder_eval.py --runs $D >> logs/camp/$(basename $D).heldout.log 2>&1
echo "$(date +%m-%d_%H:%M) anchor-test done $TAG $NET $SEED $( [ -s $D/sb_practised_runs.json ] && echo OK || echo FAILED) heldout=$( [ -s $D/sb_heldout_runs.json ] && echo OK || echo -)" >> logs/camp/progress.txt
