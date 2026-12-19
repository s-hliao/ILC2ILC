# DistILC on a 2-D pogo stick

The toy study: a network trained in a nominal simulation, then corrected with a few trials on each "real" pogo stick
(a second simulator with different dynamics). Design and results: [docs/NOTES.md](docs/NOTES.md).

## Folders

| Folder | What is in it |
|---|---|
| `sim/` | the model and task (`common.py`), the GPU simulator (`pogo_jax.py`), the "real" sticks (`real_pogo.py`), policy loading (`policies.py`, `rma_np.py`, `fada_np.py`) |
| `training/` | our method: `sim_train.py` (sim stage), `sim_validate.py` (picks the snapshot, sim only), `hw_stage.py` (hardware stage) |
| `baselines/` | `ppo_dr.py` (PPO + DR, and RMA with `--mode rma`), `fada.py`, `goal_ilc.py` (classical ILC per goal), `ppo_real.py` (RL on the real sticks) |
| `scoring/` | `tables.py` (all result tables), `reeval.py` (re-fly frozen networks), `final_test.sh` (frozen test passes), `budget.py`, `grid_eval.py`, `ci.py` (confidence intervals) |
| `figures/` | `figures.py`, `figures_v3.py` (frozen-test figures), `animate_pogo.py` (GIFs) |
| `experiments/` | `scheduler.py` (runs a job list) and the job lists `scheduler_*.py` |
| `docs/`, `results/` | notes and plan; saved result tables |
| `runs/`, `logs/` | trained networks and evaluations; job logs (`logs/` is made by the scheduler). The old logs and the first-version arms (`archive_v1/`) were deleted 2026-12-18: `git checkout 3b2111ca -- ilc_pogo/archive_v1` |

`pogo_paths.py` lets scripts in different folders import each other.

## Running

Use the pogo environment (`~/miniconda3/envs/pogo/bin/python`), from this folder:

```bash
export POGO_LEG=instant                          # needed for everything in runs/ (see below)
python scoring/tables.py hw                      # first-round table
python scoring/tables.py seeds --file summary_test.json
python figures/figures.py
python training/hw_stage.py --policy runs/nom_s0/policy_pick.npz --out runs/hw/new
python experiments/scheduler.py --print          # list the jobs; without --print it runs the missing ones
python experiments/scheduler.py --jobs scheduler_fix --print
```

| Variable | Meaning |
|---|---|
| `POGO_LEG` | `servo` (default): the leg is moved by a hip servo. `instant`: the leg jumps to its command. **Every network in `runs/` was trained with `instant`.** The paper's frozen results use `servo` and are in `log/pogo_servo/`. |
| `POGO_ROOT` | the folder that holds `runs/` and `logs/`; default: the started script's folder if it has `runs/`, else this folder |
| `POGO_EVAL_SET`, `POGO_TEST_SEED`, `POGO_EVAL_TAG` | which goals are scored: `val` (default) or `test`, the test seed, and the name added to the summary file |
| `POGO_STATE`, `POGO_GPUS`, `POGO_GPU_JOBS`, `POGO_CPU_JOBS` | the scheduler's log name, GPUs and job limits |

## The links in this folder

The `.py` files directly in this folder are links to the scripts in the folders above, under the names they had before
2026-12-18. `log/pogo_servo/` on the other machines holds links to those names, so it keeps working after a pull. A script
started through a link in a folder with its own `runs/` (such as `log/pogo_servo/`) uses that folder's `runs/` and `logs/`.

To get rid of them, point the links in `log/pogo_servo/` at the new places on every machine that has it, then delete them here:

```bash
cd ~/ilc_ws/log/pogo_servo && for f in $(find . -maxdepth 1 -type l -name '*.py'); do ln -sfn "$(readlink -f $f)" $f; done
cd ~/ilc_ws/src/ilc_pogo && find . -maxdepth 1 -type l -delete
```

The old table names still work with their old options. The three old test scripts have no link, because the new one takes the seed:

| Old | New |
|---|---|
| `table.py` | `scoring/tables.py hw` |
| `table_v3.py` | `scoring/tables.py seeds` |
| `table_unmod.py` | `scoring/tables.py unmodelled` |
| `tr_table.py` | `scoring/tables.py trust` |
| `compare_test.py` | `scoring/tables.py compare` |
| `final_test.sh`, `final_test_2301.sh`, `final_test_3301.sh` | `scoring/final_test.sh 1301`, `2301`, `3301` |
