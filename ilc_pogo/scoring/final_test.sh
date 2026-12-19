#!/bin/bash
# final_test.sh 1301 | 2301 | 3301: a frozen test pass (POGO_EVAL_SET=test; goals and drops from that seed). Every arm was chosen on the
# validation goals before its pass ran; each arm's frozen networks are re-flown by reeval.py. A seed is spent once looked at: a NEW claim
# needs a new seed and its own list below. (2026-12-18: one file from final_test.sh, final_test_2301.sh, final_test_3301.sh.)
#   1301 (2026-10-17)  the round's arms -> <arm>/summary_test.json, results/results_table_test.txt. The two arms without saved networks
#                      (per-goal ILC: feedforwards; the RMA oracle: the true z) are rerun in test mode into runs/v3test/
#   2301 (2026-10-18)  ours + DR started from the nominal sim network (drNomInit; chosen on validation: 94.3 vs drLK20's 91.1 % at 36
#                      trials) with the headline arms on the same seed -> summary_test2301.json, results_table_test2301.txt
#   3301 (2026-10-18)  the hardware stage trains from perturbed drops (--train-pert 1.0) drawn once per goal (--pert-fixed 1), chosen on
#                      validation (NOTES, "Perturbed training starts"; 36 trials: ours + DR 99.5, PPO+DR + stage 98.8, ours nominal 95.3, RMA
#                      zero-shot 99.8). Pre-registered headline: that one protocol (PF: 3 s trials, 6 x 6 = 36) for every arm that uses our
#                      stage; the old-protocol arms (curve/it6) are secondary rows -> summary_test3301.json, results_table_test3301.txt
SEED=$1; CODE=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd); cd "${POGO_ROOT:-$CODE}"
export POGO_EVAL_SET=test OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=${PY:-~/miniconda3/envs/pogo/bin/python}; V=runs/v3; JOBS=8
case $SEED in
1301) ARMS=($V/expert_zs $V/rma_s0_zs); TAG=
  for s in 0 1 2; do
    ARMS+=($V/nom_s${s}_zs $V/drLK20_s${s}_zs $V/ppo_dr_s${s}_zs $V/rmaR1_s${s}_zs $V/fadaF2_s${s}_zs $V/fadaF2_s${s}_hw24)
    for arm in nom drLK20 ppo_dr; do for it in 2 4 6 8; do ARMS+=($V/${arm}_s${s}_curve/it$it); done; done
    for ep in 24 48 96 192 384; do ARMS+=($V/ppo_s${s}_ep${ep}); done
  done;;
2301) ARMS=($V/expert_zs); TAG=2301; JOBS=6
  for s in 0 1 2; do
    for n in drNomInit nom drLK20 ppo_dr; do ARMS+=($V/${n}_s${s}_zs $V/${n}_s${s}_curve/it6); done
    ARMS+=($V/rmaR1_s${s}_zs $V/fadaF2_s${s}_zs $V/fadaF2_s${s}_hw24 $V/ppo_s${s}_ep48 $V/ppo_s${s}_ep384)
  done;;
3301) ARMS=($V/expert_zs); TAG=3301
  for s in 0 1 2; do
    for n in drNomInit nom ppo_dr; do ARMS+=($V/${n}_s${s}_zs $V/${n}_s${s}_PF $V/${n}_s${s}_curve/it6); done
    ARMS+=($V/drLK20_s${s}_curve/it6 $V/rmaR1_s${s}_zs $V/fadaF2_s${s}_zs $V/fadaF2_s${s}_hw24 $V/ppo_s${s}_ep48 $V/ppo_s${s}_ep384)
  done;;
*) sed -n 2,4p "$0"; exit 1;;
esac
[ -n "$TAG" ] && export POGO_TEST_SEED=$TAG POGO_EVAL_TAG=$TAG
mkdir -p logs results; LOG=logs/final_test${TAG:+_$TAG}; OUT=results/results_table_test$TAG.txt
echo "$(date '+%F %T') test pass $SEED start" >> $LOG.log
printf '%s\n' "${ARMS[@]}" | xargs -P $JOBS -n 1 $PY $CODE/scoring/reeval.py >> $LOG.log 2>&1
if [ $SEED = 1301 ]; then
  mkdir -p runs/v3test
  $PY -u $CODE/baselines/goal_ilc.py --out runs/v3test/goalilc --gpu 2 >> ${LOG}_goalilc.log 2>&1
  $PY -u $CODE/baselines/ppo_real.py --mode rma_oracle --seed 0 --checkpoints 24 --out runs/v3test --tag _s0 >> ${LOG}_oracle.log 2>&1
  for d in runs/v3test/*/; do [ -f "$d/summary.json" ] && cp "$d/summary.json" "$d/summary_test.json"; done
fi
$PY $CODE/scoring/tables.py seeds --file summary_test$TAG.json > $OUT
[ $SEED = 1301 ] && $PY $CODE/scoring/tables.py seeds --root runs/v3test --file summary_test.json >> $OUT
echo "$(date '+%F %T') TEST_${SEED}_DONE" >> $LOG.log
