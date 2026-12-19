# ilc_f1tenth: DistILC on the F1TENTH car

| folder | what |
|---|---|
| `distilc/` | **the live code** (was `ilc2real/`): drift plans, PPO training, the ILC stage, the simulated "real" cars, baselines (RMA, FADA, GPS), runs. Lab notebook: `docs/NOTES.md` |
| `tracks/tight/` | the tracks in use (`F1T_TRACKS`, set by `distilc/env_tight.sh`) |
| `tracks/raw/` | the original mocap tracks the tight ones are made from |
| `tracks/*.csv`, `*.png` | centre lines in room coordinates and pictures, for laying out the tape on the floor |
| `docs/` | lab notebook and hardware runbooks |
| `results/` | result tables and summaries |
| `videos/` | clips of the car's learning stages (November 2026) |
| `archive/` | superseded code, see `archive/README.md`. Nothing live imports from it |

## Merged on 2026-12-18

`distilc/` combines `ilc2real`, `ilc2real_ubefix` and `ilc2real_fix_1204`. The December changes are opt-in:

| option | effect |
|---|---|
| `training/hw_stage.py --box 1 1` | ILC step constrained to the steering and current limits |
| `F1T_MB_SLIDEFIX=1` | simulator fix for cars sliding sideways or backwards |
| `F1T_SIM_NOEND=1` | simulated runs do not end at walls, spins or stalls |
| `F1T_TRAIN_NO_END=1` | the same for training |

Simulated "real" cars no longer stop when they leave the track; the time spent more than `F1T_SAFETY_EY` off the path is reported
as `dev_time`. `F1T_DEV_TIME=0` brings the old stop back, which older results run without `F1T_DEV_TIME=1` need. The physical car
still stops at its limit, and so does its stand-in, `hardware/car_session_sim.py`.

## What is in `distilc/`

| folder | what |
|---|---|
| `sim/` | car models, constants and tracks; the training simulator (`sim_jax.py`), the simulated "real" cars (`mb_car.py`, `real_car.py`), the FADA network |
| `planning/` | tracks, drift plans and their LQR gains |
| `training/` | training in simulation, the ILC stage on a "real" car |
| `baselines/` | the methods we compare against |
| `scoring/` | success rates |
| `hardware/` | everything that only serves the physical car |
| `checks/` | tests |
| `figures/` | every figure, table and video, and the scripts that record runs for them |

Run every script from `distilc/`, with its folder: `python training/hw_stage.py ...`. Plans, `runs/`, `logs/` and `trajectories/` are
directly in `distilc/`, and so is `env_tight.sh`, which the car's startup scripts load from that exact place.
Dated notes give script names without the folder.

| to do this | run |
|---|---|
| make a track | `planning/make_tracks.py` (`--help` lists the kinds) |
| plan trajectories | `planning/gen_free_plans.sh`, `planning/trajopt_drift.py` |
| train in simulation | `training/sim_train.py` (DistILC), `baselines/ppo_dr.py` (PPO + DR, also DistILC's usual starting network) |
| adapt on a "real" car | `training/hw_stage.py` |
| run a baseline | `baselines/`, see below |
| score networks | `scoring/ladder_eval.py`, `scoring/reeval.py`, `scoring/fig1_eval.py` |
| queue and score flights on the car | `hardware/hw_eval_requests.py` |
| rerun figure 2, the December campaign or the anchor test | `training/camp_one.sh` (its first lines explain the options) |

Scripts import each other by plain name (`import car_model`). A new script in one of the folders needs these lines first; copy them
from any script there:

```python
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import distilc_paths
```

### `distilc/baselines/`

For example `python baselines/ppo_dr.py ...`, from `distilc/`.

| method | train in simulation | adapt on a "real" car |
|---|---|---|
| PPO + DR | `ppo_dr.py` | `ppo_real_car.py` |
| RMA | `ppo_dr.py --mode rma` | adapts by itself; `rma_oracle_car.py` gives it the true car parameters |
| FADA | `fada_car_tf.py` | `fada_real_car_tf.py` |
| GPS | | `hw_stage_gps4.py` (uses `gps_core4.py`) |
| LOTF | | `lotf_stage.py` |

Checks: `fada_tf_tests.py`, `gps_tests4.py`. The FADA network itself, `fada_tf.py`, is in `sim/`: the simulated car, the
physical car's controller and the Go1 code load it too.

Merged scripts, for commands in dated notes:

| old | now |
|---|---|
| `make_tight_tracks.py`, `make_extra_tracks.py`, `make_heldout_track.py` | `make_tracks.py tight`, `extra`, `heldout` |
| `make_big_tracks.py`, with `PEANUTS=1` | `make_tracks.py big`, `big --peanuts` |
| `make_fig8_track.py NAME ...` | `make_tracks.py fig8 NAME ...` |
| `make_orca_track.py FILE ...` | `make_tracks.py scaled FILE ...` |
| `ladder_eval_runs.py`, `ladder_eval_launch.py` | `ladder_eval.py --runs`, `--launch` |
| `fig1_eval_prac.py` | `fig1_eval.py --practised` |
| `eval_zs_1208.py --out DIR --plans PLAN ... --nets NAME=PATH ...` | `fig1_eval.py OUT.json PATH ... --no-end PLAN ...` |
| `sbX_one.sh "NET SEED" CPUSET` | `camp_one.sh --fig2 NET SEED CPUSET` |
| `camp_anchor.sh ... ITERS ANCHOR_W BOX_OUT HELDOUT` | `ITERS=.. HELDOUT=1 camp_one.sh ... "--anchor-w .. --box-out .."` |
| `rescore_comb_1204.sh` | `ladder_eval.py --runs` |
| `diagram_car_1207.py` | `diagram_car_1208.py` |

On 2026-12-18 about 280 one-off and superseded scripts were deleted. To get one back:
`git log --all --diff-filter=A --name-only --oneline -- '*/NAME'` lists the commit and path; then
`git show COMMIT:PATH > NAME`.

## Updating a machine that has the old layout

1. Stop running jobs and commit or copy any local edits, then pull.
2. Git moves only tracked files. Plans, logs and runs it ignores (`plans_nom06`, `plans_mu02_tight_m374`, ...) stay in the old folder. Copy them over:
   `rsync -a --ignore-existing ilc_f1tenth/ilc2real/ ilc_f1tenth/distilc/`
3. On the car, startup scripts must set `DISTILC_DIR` (was `ILC2REAL_DIR`) to `.../ilc_f1tenth/distilc`, and `ilc_f1tenth_hw` must be rebuilt.
   Pull `distilc/` and `ilc_f1tenth_hw/` together: the car's node finds the new folders through `distilc_paths.py`.

Dated notes, hand-offs and saved results still say `ilc2real`; read it as `distilc`. A few sync scripts also keep the old folder names, because they point at folders on other machines.
