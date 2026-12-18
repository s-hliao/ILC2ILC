#!/bin/bash
# sbJ_one.sh "PANEL NET SEED" CPUSET (2026-11-09 ~01:30, user: "run the new network, regenerate the figures"): figure 2's SB stage for the
# RETRAINED DistILC / DistILC+DR (screen-J settings, runs/fig1/<net>_s<seed>, published ones in runs/fig1_preJ) with EXACTLY the
# published run's arguments (runs/screen/SB_<panel>_<net>_s<seed>_ss9001_preJ/args.json; only policy/out change), then the practised
# scorer of rescore_fig2.sh (ladder_eval.py, its 0-4, seed 701, 4 starts, 5 laps -> sb_practised.json).
cd "$(dirname "$(readlink -f "$0")")"; source env_tight.sh >/dev/null 2>&1
export F1T_MU=0.6 F1T_PLANS=$PWD/plans_nom06 F1T_DEV_TIME=1 F1T_SPIN_RHO=3 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu FADA_JIT=1
PY=~/miniconda3/envs/f1t/bin/python; mkdir -p logs/sbJ
read PANEL NET SEED <<< "$1"; CPUS=$2; P=8; [ $PANEL = rubber ] && P=2
OLD=runs/screen/SB_${PANEL}_${NET}_s${SEED}_ss9001_preJ; D=runs/screen/SB_${PANEL}_${NET}_s${SEED}_ss9001
ARGS=$($PY - $OLD/args.json runs/fig1/${NET}_s${SEED}/policy_final.npz $D <<'PYEOF'
import json, sys, shlex
a = json.load(open(sys.argv[1])); a['policy'] = sys.argv[2]; a['out'] = sys.argv[3]
out = []
for k, v in a.items():
    if v is None: continue
    f = '--' + k.replace('_', '-')
    if isinstance(v, list): out += [f] + [str(x) for x in v]
    else: out += [f, str(v)]
print(' '.join(shlex.quote(x) for x in out))
PYEOF
)
if [ ! -f $D/summary.json ]; then
  eval F1T_PROCS=$P taskset -c $CPUS $PY -u hw_stage.py $ARGS > logs/sbJ/$(basename $D).log 2>&1
fi
PC='n04_real_nom|n04_real_mass|n04_real_mu|n04_real_act|n04_real_lag|n04_harsh_combo|n04_harsh_steer|n04_harsh_sense|n04_harsh_drift|ax:mu=0.6000|ax:mu=0.4667|ax:mu=0.4000'
RC='ax:mu=1.667|ax:mu=1.833,mass=1.1'
TC=$($PY -c "import mb_car as m; print('|'.join(sorted(k for k in m.REAL_CARS if k[:5] in ('tiera','tierb','tierc'))))" 2>/dev/null)
declare -A G=([plastic]=mocap_square2fast_b0_free_a45 [rubber]=mocap_fig8R100_b0_free_x120 [tier]=mocap_square2fast_b0_free)
declare -A C=([plastic]="$PC" [rubber]="$RC" [tier]="$TC")
[ -f $D/summary.json ] && [ ! -s $D/sb_practised.json ] && LADDER_ITS="0 1 2 3 4" LADDER_OUT=sb_practised.json LADDER_LAPS=5 LADDER_PLANS=${G[$PANEL]} \
  LADDER_CARS="${C[$PANEL]}" F1T_PROCS=$P taskset -c $CPUS nice -n 5 $PY -u ladder_eval.py $D >> logs/sbJ/$(basename $D).eval.log 2>&1
echo "$(date +%H:%M) done $1 $( [ -s $D/sb_practised.json ] && echo OK || echo FAILED)" >> logs/sbJ/progress.txt
