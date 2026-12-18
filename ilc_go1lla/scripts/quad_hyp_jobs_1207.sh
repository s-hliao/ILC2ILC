#!/bin/bash
# quad_hyp_jobs_1207.sh OUTFILE (2026-12-07; user: "extensive runs for all three hypotheses ... car, pogo, and quadruped"; "keep anchor off").
# Generates gpu_queue.sh job lines for the Go1 goal walker, ALL stage runs with --anchor-w 0, 40 practice walks (5 its x 8, the hardware
# budget), chained walks inside the play area (--room: foam square for foam cases, the whole mocap room for the payload), progress rows.
# Deployment cases (held-out realistic grades, results/foam_grades_real_1207.json 'test'; never trained on by G1/G2):
#   soft = foamE:0.06,0.05,2,0.5 (5.45 cm sink), mid = foamE:0.1,0.02,1,0.5 (3.68 cm; nominal 9/24 falls zero-shot), pay = payload2RE (2.27 kg).
# H1: nets nominal, cheap DR ck026, RMA student, G2 (grade DR from nominal) x 3 cases x 3 seeds, constrained step (--box 1);
#     + the OLD step (--box 0) for nominal and ck026 (settles the walker step question with the anchor off).
#     PPO_deploy baseline: scripts/ppo_deploy_walker.py from nominal and ck026 on soft and mid, short (~380 walks) and long (~38k walks).
# H2: every H1 run re-scored at it 4 on 48 held-out bearings at 1.0 m (practised distance), 1.5 m and 2.0 m (outside), and with a 0.5 m/s
#     sideways shove at 1 s (reeval_goalwalk_push.py), zero-shot vs staged.
# H3: stage from A3's training checkpoints 13M / 79M / 315M steps (ck026 = 26M, final A3 = 616M) on soft and mid, 3 seeds, constrained step.
O=$1; : > $O
PY=~/venvs/pg0c/bin/python; [ -x $PY ] || PY=~/venvs/pg0/bin/python
G=runs/goalwalk; R=runs/qhyp; SQ="-2.19 0.69 -1.65 1.15"; ROOM="-2.39 1.92 -2.56 2.50"
F='2>&1 | grep --line-buffered -v -e "limit reached" -e "solver iter" -e warn_overflow -e "Module " > /dev/null'
X="XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=@G@ taskset -c @C@"
declare -A CASE=([soft]=foamE:0.06,0.05,2,0.5 [mid]=foamE:0.1,0.02,1,0.5 [pay]=payload2RE)
declare -A NET=([nom]=$G/L_vel2_s0/params.pkl [ck026]=$G/A3ck/s00026214400/params.pkl [rmaS]=$G/rmaT2_A3/params.pkl [G2]=$G/grades_nom_s0/params.pkl \
                [ck013]=$G/A3ck/s00013107200/params.pkl [ck079]=$G/A3ck/s00078643200/params.pkl [ck315]=$G/A3ck/s00314572800/params.pkl [A3]=$G/L_ax_A3_motors/params.pkl)
rma() { [ $1 = rmaS ] && echo "--rma-mode student --rma-adapt $G/rmaT2_A3/adapt.pkl"; }
job() {   # net case step seed
  local n=$1 c=$2 b=$3 s=$4 room=$SQ; [ $c = pay ] && room=$ROOM
  local d=$R/${n}_${c}_b${b}_s$s
  echo "mkdir -p $R; [ -s $d/progress.jsonl ] && grep -q done $d/progress.jsonl || $X $PY scripts/stage_goalwalk.py --params ${NET[$n]} --variant vel2 --case ${CASE[$c]} --rows progress --dist 1.0 --iters 5 --practice 8 --eval-walks 24 --eval-every 5 --practice-fixed 0 --rollback 1e9 --anchor-w 0 --box $b --room $room --seed $s $(rma $n) --out $d $F; for D in 1.0 1.5 2.0; do [ -s $d.reeval_d\$D.json ] || $X $PY scripts/reeval_goalwalk.py --params ${NET[$n]} --case ${CASE[$c]} --runs $d --it 4 --bearings 48 --dist \$D $(rma $n) --out $d.reeval_d\$D.json $F; done; [ -s $d.push05.json ] || $X $PY scripts/reeval_goalwalk_push.py --params ${NET[$n]} --case ${CASE[$c]} --runs $d --it 4 --bearings 48 --dist 1.0 --dvy 0.5 $(rma $n) --out $d.push05.json $F" >> $O
}
for s in 0 1 2; do for c in soft mid pay; do for n in nom ck026 rmaS G2; do job $n $c 1 $s; done; done; done
for s in 0 1 2; do for c in soft mid pay; do for n in nom ck026; do job $n $c 0 $s; done; done; done
for s in 0 1 2; do for c in soft mid; do for n in ck013 ck079 ck315 A3; do job $n $c 1 $s; done; done; done
for n in nom ck026; do for c in soft mid; do
  echo "mkdir -p runs/ppodep; [ -s runs/ppodep/${n}_${c}_short/params.pkl ] || $X $PY scripts/ppo_deploy_walker.py --case ${CASE[$c]} --restore ${NET[$n]} --steps 102400 --evals 41 --out runs/ppodep/${n}_${c}_short $F" >> $O
  echo "mkdir -p runs/ppodep; [ -s runs/ppodep/${n}_${c}_long/params.pkl ] || $X $PY scripts/ppo_deploy_walker.py --case ${CASE[$c]} --restore ${NET[$n]} --steps 10240000 --evals 41 --out runs/ppodep/${n}_${c}_long $F" >> $O
done; done
wc -l < $O
