#!/bin/bash
# eval_grades2_1207.sh ROOT PY NS GPUS CORE0 "NETS" (2026-12-07) = eval_grades_1207.sh with the network subset, stream count and devices as
# arguments (split across Lambda and matcha; the 4-stream version ran ~7 min per network x case). Same cases / settings / output names.
cd $1; PY=$2; NS=$3; GPUS=($4); C0=$5; NETS="$6"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
F() { grep --line-buffered -v -e "limit reached" -e "solver iter" -e "warn_overflow" -e "iterations limit"; }
G=runs/goalwalk; O=results/grades_zs_1207; mkdir -p $O
CASES=$($PY -c "import json; print(' '.join('foamE:%g,%g,%g,%g' % (r[0], r[3], r[1], r[2]) for r in json.load(open('results/foam_grades_real_1207.json'))['test']))")
CASES="nominal foamE:0.1,0.05,2.0 $CASES"
J=$O/jobs_$(hostname).txt; : > $J
for nv in $NETS; do n=${nv%%:*}; p=${nv#*:}; X=""; [ $n = rmaS ] && X="--rma-mode student --rma-adapt $G/rmaT2_A3/adapt.pkl"
  for c in $CASES; do echo "$PY scripts/reeval_goalwalk.py --params $p --case $c --cone elliptic --dist 1.0 --bearings 24 $X --out $O/${n}__${c//[:,]/_}.json" >> $J; done; done
for s in $(seq 0 $((NS-1))); do
  ( i=0; while read -r cmd; do [ $((i % NS)) -eq $s ] && { out=${cmd##*--out }; [ -s $out ] || CUDA_VISIBLE_DEVICES=${GPUS[$((s % ${#GPUS[@]}))]} taskset -c $((C0 + 2*s))-$((C0 + 1 + 2*s)) bash -c "$cmd" < /dev/null 2>&1 | F > /dev/null; }; i=$((i+1)); done < $J ) &
done; wait
echo "$(date +%m-%d_%H:%M) DONE $(ls $O/*.json | wc -l)" > $O/done_$(hostname)
