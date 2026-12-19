#!/bin/bash
# 2026-11-26: RMA teacher with RESAMPLED robots. Measured: the first teacher (rmaT_A3, 8192 robots drawn once, brax DR wrapper) falls
# 4/8 on the fitted foam even with the TRUE z (A3 0/8) and reaches 6/8 nominal goals (A3 8/8); held-out brax eval reward 23.8 vs 25.4.
# Likely cause (inferred): z identifies each of the 8192 fixed training robots, so the teacher fits them instead of generalizing.
# RMA resamples the parameters every episode; here: 12 chunks x 50M steps, each chunk a NEW draw of 8192 robots (seed 100 + c),
# params carried over (normalizer, policy, value). Same axes / cones / total steps (600M) / warm start (vel2_s0 padded) as rmaT_A3.
# usage: run_rma_chunks.sh <gpu> <out>
cd "$(dirname "$0")/.."
mkdir -p $2
G=$1; OUT=$2; PREV=runs/goalwalk/vel2_s0/params.pkl; PAD=1
for c in $(seq 0 11); do
  D=$OUT/chunk$c
  if [ ! -f $D/params.pkl ]; then
    CUDA_VISIBLE_DEVICES=$G ~/venvs/pg0c/bin/python baselines/train_goalwalker_rma.py --axes playground,foam,motors --steps 50000000 --evals 4 \
      --seed $((100 + c)) --restore $PREV --restore-padded $PAD --out $D 2>&1 | grep --line-buffered -v -e "solver iterations" -e "warn_overflow" -e "iterations limit" > $D.log
  fi
  [ -f $D/params.pkl ] || { echo "chunk $c failed" > $OUT.failed; exit 1; }
  PREV=$D/params.pkl; PAD=0
done
cp $PREV $OUT/params.pkl; echo DONE > $OUT.done
