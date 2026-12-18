#!/bin/bash
# rescore_comb_1204.sh CPUS PROCS DIR... (2026-12-04, user: "rescore, it should be combined"): the figure-2 tier x8 runs re-scored with
# ladder_eval.py --runs (per-run records + score_comb), EXACTLY sbX_one.sh's practised scorer settings -> sb_practised_runs.json.
cd "$(dirname "$(readlink -f "$0")")"; source env_tight.sh >/dev/null 2>&1
export F1T_MU=0.6 F1T_PLANS=$PWD/plans_nom06 F1T_DEV_TIME=1 F1T_SPIN_RHO=3 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu FADA_JIT=1
PY=${PY:-~/miniconda3/envs/f1t_ube/bin/python}; CPUS=$1; P=$2; shift 2
TC=$($PY -c "import distilc_paths, mb_car as m; print('|'.join(sorted(k for k in m.REAL_CARS if k[:5] in ('tiera','tierb','tierc'))))" 2>/dev/null)
LADDER_ITS="0 1 2 3 4 5 6 7 8" LADDER_OUT=sb_practised_runs.json LADDER_LAPS=5 LADDER_PLANS=mocap_square2fast_b0_free LADDER_CARS="$TC" \
  F1T_PROCS=$P taskset -c $CPUS nice -n 5 $PY -u scoring/ladder_eval.py --runs "$@" >> logs/rescore_comb_1204.log 2>&1
echo "$(date +%H:%M) EXIT $? $*" >> logs/rescore_comb_1204.progress
