# ilc_f1tenth: DistILC on the F1TENTH car

| folder | what |
|---|---|
| `distilc/` | **the live code** (was `ilc2real/`): drift plans, PPO training, the ILC stage, the simulated "real" cars, baselines (RMA, FADA, GPS), runs. Lab notebook: `distilc/NOTES.md` |
| `tracks/tight/` | the tracks in use (`F1T_TRACKS`, set by `distilc/env_tight.sh`) |
| `tracks/raw/` | the original mocap tracks the tight ones are made from |
| `videos/` | clips of the car's learning stages (November 2026) |
| `archive/` | superseded code, see `archive/README.md`. Nothing live imports from it |

## Merged on 2026-12-18

`distilc/` combines `ilc2real`, `ilc2real_ubefix` and `ilc2real_fix_1204`. The December changes are opt-in:

| option | effect |
|---|---|
| `hw_stage.py --box 1 1` | ILC step constrained to the steering and current limits |
| `F1T_MB_SLIDEFIX=1` | simulator fix for cars sliding sideways or backwards |
| `F1T_SIM_NOEND=1` | simulated runs do not end at walls, spins or stalls |
| `F1T_TRAIN_NO_END=1` | the same for training |

## Updating a machine that has the old layout

1. Stop running jobs and commit or copy any local edits, then pull.
2. Git moves only tracked files. Plans, logs and runs it ignores (`plans_nom06`, `plans_mu02_tight_m374`, ...) stay in the old folder. Copy them over:
   `rsync -a --ignore-existing ilc_f1tenth/ilc2real/ ilc_f1tenth/distilc/`
3. On the car, startup scripts must set `DISTILC_DIR` (was `ILC2REAL_DIR`) to `.../ilc_f1tenth/distilc`, and `ilc_f1tenth_hw` must be rebuilt.

Dated notes, hand-offs and saved results still say `ilc2real`; read it as `distilc`. A few sync scripts also keep the old folder names, because they point at folders on other machines.
