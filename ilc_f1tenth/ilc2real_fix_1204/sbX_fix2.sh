#!/bin/bash
# sbX_fix2.sh (2026-11-10 19:20; = sbX_fix.sh, only the start rule differs: seed 1 starts when freePPON 2 is done, seed 2 when rmaN 2 is done,
# so ube keeps two stages running) -- original header: sbX_fix.sh (2026-11-10 14:45): the 8-iteration tier stage for the RETRAINED DistILC (no DR) seeds 1 and 2. sbX_one.sh copies the published
# run's args, but SB_tier_ours_s{1,2}_ss9001 never ran for the retrained network (only _preJ = the 11-07 network exists; fig 2's staged
# ours-tier runs were those _preJ runs). Args = the _preJ run's args.json with policy -> runs/fig1/ours_s<seed>/policy_final.npz (exactly
# sbJ_one.sh's retrain rule), iters 8, out _x8. Waits for sbX_sched.sh (logs/sbX/DONE), then both seeds in parallel (8 cores each).
cd "$(dirname "$(readlink -f "$0")")"; source env_tight.sh >/dev/null 2>&1
export F1T_MU=0.6 F1T_PLANS=$PWD/plans_nom06 F1T_DEV_TIME=1 F1T_SPIN_RHO=3 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu FADA_JIT=1
PY=~/miniconda3/envs/f1t/bin/python
one() { SEED=$1; OLD=runs/screen/SB_tier_ours_s${SEED}_ss9001_preJ; D=runs/screen/SB_tier_ours_s${SEED}_ss9001_x8
  ARGS=$($PY - $OLD/args.json runs/fig1/ours_s${SEED}/policy_final.npz $D <<'PYEOF'
import json, sys, shlex
a = json.load(open(sys.argv[1])); a["policy"] = sys.argv[2]; a["out"] = sys.argv[3]; a["iters"] = 8
out = []
for k, v in a.items():
    if v is None: continue
    f = "--" + k.replace("_", "-")
    if isinstance(v, list): out += [f] + [str(x) for x in v]
    else: out += [f, str(v)]
print(" ".join(shlex.quote(x) for x in out))
PYEOF
)
  [ -f $D/summary.json ] || eval F1T_PROCS=8 taskset -c 0-29 $PY -u hw_stage.py $ARGS > logs/sbX/$(basename $D).log 2>&1
  TC=$($PY -c "import mb_car as m; print(\"|\".join(sorted(k for k in m.REAL_CARS if k[:5] in (\"tiera\",\"tierb\",\"tierc\"))))" 2>/dev/null)
  [ -f $D/summary.json ] && [ ! -s $D/sb_practised.json ] && LADDER_ITS="0 1 2 3 4 5 6 7 8" LADDER_OUT=sb_practised.json LADDER_LAPS=5 \
    LADDER_PLANS=mocap_square2fast_b0_free LADDER_CARS="$TC" F1T_PROCS=8 taskset -c 0-29 nice -n 5 $PY -u ladder_eval.py $D >> logs/sbX/$(basename $D).eval.log 2>&1
  echo "$(date +%H:%M) done ours $SEED (fix) $( [ -s $D/sb_practised.json ] && echo OK || echo FAILED)" >> logs/sbX/progress.txt; }
( until grep -q "done freePPON 2" logs/sbX/progress.txt; do sleep 60; done; one 1 ) &
( until grep -q "done rmaN 2" logs/sbX/progress.txt; do sleep 60; done; one 2 ) &
wait
date > logs/sbX/DONE_fix
