#!/bin/bash
# box_smoke_1204.sh OUT "EXTRA ARGS" (2026-12-04): smoke test of the box-constrained GN step (--box): the fig-2 SB stage's exact args
# (runs/screen/SB_tier_freePPON_s0_ss9001/summary.json) on 3 tier cars, 2 iterations, plus EXTRA ARGS.
cd "$(dirname "$(readlink -f "$0")")"; source env_tight.sh >/dev/null 2>&1
export F1T_MU=0.6 F1T_PLANS=$PWD/plans_nom06 F1T_DEV_TIME=1 F1T_SPIN_RHO=3 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu FADA_JIT=1
PY=~/miniconda3/envs/f1t/bin/python; mkdir -p logs/box
OUT=$1; EXTRA=$2
ARGS=$($PY - runs/screen/SB_tier_freePPON_s0_ss9001_x8/summary.json $OUT <<'PYEOF'
import json, sys, shlex
a = json.load(open(sys.argv[1]))["args"]; a["out"] = sys.argv[2]; a["iters"] = 2
a["cars"] = ["tierb_doff_hi", "tierb_mu_lo", "tierc_front_lo"]
out = []
for k, v in a.items():
    if v is None: continue
    f = "--" + k.replace("_", "-")
    if isinstance(v, list): out += [f] + [str(x) for x in v]
    else: out += [f, str(v)]
print(" ".join(shlex.quote(x) for x in out))
PYEOF
)
eval F1T_PROCS=3 $PY -u hw_stage.py $ARGS $EXTRA > logs/box/$(basename $OUT).log 2>&1
echo "exit $?" >> logs/box/$(basename $OUT).log
