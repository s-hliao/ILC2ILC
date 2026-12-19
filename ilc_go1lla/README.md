# DistILC on the Go1 goal walker

A walking network for the Unitree Go1, trained in MuJoCo Playground, then corrected with a few walks on a changed robot
(payload, foam, weak leg) or on the real Go1. Run everything from this folder.

## Folders

| Folder | What is in it |
|---|---|
| `ilc_go1lla/` | the library: environments (`walkenv.py`, `goalwalk.py`), simulated robot and task rows (`goalstage.py`), correction models (`srb.py` single rigid body, `fullbody.py` full MuJoCo model), constrained step (`boxgn.py`), RMA policy (`rmasim.py`), robot changes (`zeroshot_cases.py`) |
| `training/` | PPO training: `train_goalwalker.py`, `train_goalwalker_axes.py` (domain randomization per axis), `train_goalwalker_dr.py`; the older velocity-command walker: `train_walker*.py` |
| `stages/` | our method in simulation: `stage_continuous.py` (goal after goal, **current**), `stage_goalwalk.py` (one goal per walk); older velocity-command walker: `stage.py`, `stage_v.py`, `stage_goal.py`, `stage_goal_nv.py` |
| `baselines/` | RMA (`train_goalwalker_rma.py`, then `rma_adapt_goalwalker.py`) and PPO on the changed robot (`ppo_deploy_walker.py`) |
| `scoring/` | `course_eval_multi.py` (repeated courses, **current**), `course_eval.py`, `reeval_goalwalk.py` (held-out goals, optional shove), `make_course.py`, older scores |
| `diagnostics/` | checks of falls (`inspect_falls.py`), model accuracy (`positivity.py`, `kdrift_walker.py`) and foam (`foam_ladder.py`, `foam_grades.py`); `diag_1215/` is the 12-15 investigation |
| `figures/` | videos and plots |
| `jobs/` | `gpu_queue.sh` (runs a job file on several GPUs), `run_rma_chunks.sh` (trains the RMA baseline) |
| `hw/` | the real robot, copied as one flat folder to `~/go1_walk/hw` on the workstation: ROS nodes (`walker_node*.py`), controller (`walker_core*.py`), hardware stages (`stage_*_hw.py`), tests, `policies/`, runbook |
| `courses/`, `results/`, `videos/` | goal courses, saved results and reports, rendered videos |

`hw/walker_core_m1121.py` is a deliberately frozen copy of `walker_core.py` that the goal walker uses. Do not merge them.

## Running

The training machines use `~/venvs/pg0/bin/python`.

```bash
python stages/stage_continuous.py --params P --case fricE:0.6,1.8,0.4,0.10 --room -2.39 1.92 -2.56 2.50 \
    --kernel 1 --fall-rows 1 --tilt-stop 15 --cross 25 --seed 0 --out runs/cont/X
python scoring/course_eval_multi.py --params P --case C --course courses/room_c0.json --runs runs/cont/X --it 4 --out X.json
python hw/stage_continuous_hw.py --params P --backend files --bounds XLO XHI YLO YHI --cross 25 --out runs/hw/X --remote HOST:DIR
```

## Old names (merged 2026-12-18)

The options of each version are off unless you pass them. Reports and saved job scripts in `results/` use the old names.

| Old | New |
|---|---|
| `stage_goalwalk_cont.py` | `stages/stage_continuous.py --model srb` |
| `stage_goalwalk_fb.py`, `fb2` to `fb6`, `fb8`, `fb9` | `stages/stage_continuous.py`, same options (`fb3 --cross 25` is the hardware pick) |
| `stage_goalwalk_fb10.py` | `stages/stage_continuous.py`, same options (`--model srb --cp 1 --cross K`) |
| `stage_goalwalk_tilt.py`, `stage_goalwalk_pb.py` | `stages/stage_goalwalk.py`, same options |
| `hw/stage_goalwalk_fb_hw.py` to `fb4_hw.py` | `hw/stage_continuous_hw.py`, same options |
| `hw/stage_goalwalk_cont_hw.py` | `hw/stage_continuous_hw.py --model srb` (now gives the model the network that flew, see the file header) |
| `course_eval_cont.py` | `scoring/course_eval_multi.py --reps 1 --jitter 0 0` |
| `reeval_goalwalk_push.py` | `scoring/reeval_goalwalk.py --dvx V --dvy V` |
| `train_goalwalker_run.py` | `training/train_goalwalker.py --variant run` |
| `train_goalwalker_smooth.py`, `_cont.py` | `training/train_goalwalker_axes.py`, same options |
| `train_goalwalker_grades.py` | `training/train_goalwalker_axes.py --grades results/foam_grades_real_1207.json --payload-max 2.5` |
| `train_walker_fulldr5.py`, `4`, `3` | `training/train_walker_fulldr.py` (`--restore ''` for version 3) |
| `inspect_quad_falls_1207.py`, `inspect_quad_rma_1208.py` | `diagnostics/inspect_falls.py` |
| `kdrift_walker_lin.py` | `diagnostics/kdrift_walker.py` |
| `fullbody2.py` to `fullbody5.py`, `srb2.py` | `ilc_go1lla/fullbody.py`, `ilc_go1lla/srb.py` |

Deleted 2026-12-18: the `.bak` copies, finished job scripts and one-off checks (`contact_check.py` with `srbc.py`, `diag_*.py`, `quad_fall_tests_1207.py`, ...).
Any old file: `git show 3b2111ca:ilc_go1lla/scripts/NAME`.
