# DistILC on the F1TENTH: continuous drift on the LLA-MPC car

## RMA + our ladder: the missing row (2026-10-18; `car_redo_rma.sh`, `car_redo_test3701.sh`, run on matcha)

**What changed in the code** (hw_stage.py could only fly an RMA network zero-shot):
- `hw_stage.py` trains an RMA network's ACTOR pi(o, z_hat) with the unchanged ILC step + distillation; the adaptation
  module phi(last 40 [obs[:8], a_{t-1}]) -> z_hat stays frozen and runs in every trial and evaluation.
  - z_hat per step is recomputed from each lap's measured history (`rma_zhat`; reproduces the flown actions to 1e-15).
  - The ILC targets and the trust-region anchor pool are at (o_t, z_hat_t) (the pool flies the deployed RMA loop in the
    nominal sim).
  - The per-car networks are saved with `mode=rma` and `rma_adapt.npz` is copied next to them, so reeval /
    policy_runtime load them as RMA. The manual (real-car) backend refuses RMA (not needed).
- `ilc_core.make_gn(..., nz)`: an optional per-step context appended to the observation and held fixed in K.
- **Choice: z_hat is a measured, frozen input; K = d pi / d o at the measured z_hat.**
  - Why: it is how the stage already treats everything measured (the GN step linearizes around the measured lap), and the
    distillation target is a function of (o, z_hat).
  - The exact closed-loop sensitivity would need the 400-dim history in the linearized state.
  - Size of what is dropped, at measured states (3 RMA seeds, 2 cars, both b25 plans):
    - the instantaneous path o_t -> z_hat_t -> a_t is 1.3–1.8 % of the direct K (median);
    - summed over all 40 history slots (the delayed path through the next 40 z_hat's, 1 s) it is about 0.7 of the
      direct K. That is an upper bound (norms added), and the path is slow and delayed.
  - So the RMA arm's ILC runs on a less exact Jacobian than ours / PPO's. Its fit realizes the steps as well as
    PPO+DR's (median 0.65–0.71 vs 0.60–0.70).
- **Checks.**
  - Existing kinds are unchanged:
    - `make_gn` on an MLP is bit-identical to the old code (step, J, J_pred: max |Δ| 0.0);
    - `v3drBtL_s0` zero-shot through the new hw_stage: all 704 summary cells match the old `v3drBtL_s0_zs8`, identical
      success / crash / laps (only ~1e-13 float noise in the RMS values on the translated b25 plans).
  - The RMA path really uses phi:
    - a no-op stage (`runs/hw/rmaL_task_s0_lr0check`, lr 0) saved + reloaded reproduces `rmaL_task_s0_zs8` on seed 301
      exactly;
    - the RMA zero-shot validation arm re-scored now matches validation exactly (`car_redo_test3701.sh` check);
    - the three new arms load as {actor, adapt, hist}.

**Validation (seed 301, tag `_val`; `runs/hw/redo_val_table.txt`).** The recipe is identical to ours and PPO+DR
(`ladR_lap10`: 5 trials × 2 laps, goals = the two b25 plans, ladder `_mu80,_mu60`, band trigger, revert, worst-first).
It was run once, with nothing tuned. The other rows are unchanged from the section below.

| arm | b25 success | crash | all plans | nom | mass | mu | act | lag | ×0.9 | ×0.7 | ×0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **ours + 10-lap ladder** | **89.9 ± 14.2** | **1.9** | **94.9** | 100 | 86 | 83 | 99 | 83 | 100 | 81 | 88 |
| PPO+DR (task) + our ladder | 85.9 ± 1.1 | 7.5 | 86.2 | 100 | 96 | 89 | 89 | 96 | 100 | 68 | 50 |
| RMA (task) zero-shot | 39.1 ± 3.5 | 31.6 | 52.1 | 50 | 51 | 38 | 74 | 50 | 50 | 0 | 0 |
| RMA (task) on our rungs | 72.0 ± 2.3 | 11.8 | 84.4 | 65 | 51 | 67 | 74 | 99 | 83 | 88 | 50 |
| **RMA (task) + our ladder** (new) | 75.2 ± 4.5 | 10.8 | 79.5 | 83 | 100 | 96 | 96 | 94 | 81 | 51 | 0 |

- RMA + our ladder per seed: 69.8 / 75.0 / 80.7 % b25.
- Paired b25 differences (`table_redo.py`, pogo-style: cluster = car × b25 plan, seeds pooled, both arms resampled on the
  same 16 clusters, 95 % bootstrap):

| comparison | Δ b25 (pp) | 95 % CI | clusters better / worse |
|---|---|---|---|
| ours + ladder − RMA + ladder | +14.8 | [−1.4, +32.5] | 8 / 3 |
| ours + ladder − PPO+DR + ladder | +4.0 | [−6.8, +16.7] | 5 / 3 |
| PPO+DR + ladder − RMA + ladder | +10.8 | [−1.0, +25.9] | 5 / 4 |
| RMA + ladder − RMA on our rungs | +3.1 | [−18.8, +25.0] | 4 / 6 |
| RMA + ladder − RMA zero-shot | +36.1 | [+18.1, +54.9] | 9 / 0 |

- **Where RMA + ladder loses: the ×0.6 car (0 % on all 3 seeds) and ×0.7 (51 %).**
  - On ×0.6, its square2fast trial on the `_mu80` rung lands just inside the ladder's e_y band (RMS e_y 0.093–0.096 m,
    band 0.10). So the ladder stops there.
  - The evaluation then fails it on pace (0.88–0.89 < 0.9). PPO+DR's trial on the same rung was 0.101 (just outside the
    band): it descended to `_mu60` and succeeds there on square2fast.
  - The figfast goal crashes on b25 and `_mu80` (2 of the car's 5 trials rolled back). After a single `_mu60` trial,
    the evaluation crashes in 83–100 % of runs.
  - A threshold effect of the ladder's e_y-only trigger, consistent across seeds. Not changed here: the recipe stays
    frozen.

**Frozen test pass (seed 3701, 2026-10-18 19:16 – 10-19 00:18; `car_redo_test3701.sh`, `runs/hw/redo_test3701_table.txt`).**
- The script header (what is frozen) was written before launch. Every headline arm × 3 seeds was re-evaluated once on a
  fresh reeval seed; nothing was selected on it. Spent seeds: 1701, 301, 2701, and now 3701.
- Checks first, both passed:
  - plan-translation invariance: `v3drBtL_s0_ladR_lap10` and `rmaL_task_s0_zs8` re-scored on seed 301 give max
    |Δ success| 0.0;
  - the new arms load as RMA.

| arm | b25 success | crash | all plans | ×0.7 | ×0.6 |
|---|---|---|---|---|---|
| ours zero-shot | 40.5 ± 4.0 | 45.1 | 49.8 | 0 | 0 |
| **ours + 10-lap ladder** | **90.1 ± 13.6** (seeds 100.0 / 70.8 / 99.5) | **1.6** | **95.3** | 82 | 90 |
| PPO+DR (task) zero-shot | 49.7 ± 7.3 | 27.6 | 55.5 | 0 | 0 |
| PPO+DR (task) on our rungs | 81.1 ± 10.5 | 7.6 | 87.5 | 86 | 50 |
| PPO+DR (task) + our ladder | 85.6 ± 2.6 (seeds 84.9 / 89.1 / 82.8) | 6.9 | 85.8 | 69 | 50 |
| RMA (task) zero-shot | 37.3 ± 2.8 | 32.6 | 52.1 | 0 | 0 |
| RMA (task) on our rungs | 71.9 ± 2.4 | 12.3 | 84.5 | 89 | 50 |
| **RMA (task) + our ladder** (new) | 75.3 ± 4.3 (seeds 71.4 / 73.4 / 81.2) | 10.2 | 78.9 | 50 | 0 |

| paired comparison (test 3701) | Δ b25 (pp) | 95 % CI | clusters better / worse |
|---|---|---|---|
| ours + ladder − RMA + ladder | +14.8 | [−2.1, +33.3] | 9 / 3 |
| ours + ladder − PPO+DR + ladder | +4.5 | [−8.0, +18.6] | 6 / 3 |
| PPO+DR + ladder − RMA + ladder | +10.2 | [−1.6, +25.2] | 6 / 4 |
| RMA + ladder − RMA on our rungs | +3.5 | [−18.4, +25.7] | 5 / 5 |
| RMA + ladder − RMA zero-shot | +38.0 | [+19.8, +56.9] | 9 / 0 |

**Reading.**
- **Test 3701 reproduces validation and test 2701 within about 2 points on every row** (ours + ladder 89.9 / 91.1 /
  90.1; PPO+DR + ladder 85.9 / 85.9 / 85.6; RMA + ladder 75.2 val / 75.3 test). The car comparison is stable across
  reeval seeds.
- **Our ladder stage also works on an RMA network.** It lifts RMA from 37 to 75 % b25 (+38 pp, CI [+20, +57]; better on
  9 of 16 clusters, worse on none). That makes 3 of 3 network families where the stage turns a ~40 % zero-shot network
  into a 75–90 % one.
- **RMA + ladder is the weakest ladder arm** (75 vs PPO+DR 86 vs ours 90) and is only +3.5 pp over RMA given our rungs
  for free, CI [−18, +26]. Its gain comes from the rungs, not from the ILC updates; for PPO+DR the updates added about
  5 pp.
  - It does better on the friction / actuator / mass cars (92–99 %).
  - It fails the ×0.6 car on every seed (0 %) and ×0.7 at 50 %.
  - The cause is the ladder's e_y-only band trigger (above): its trials there sit just inside the band, too slow to pass
    the pace test.
- **Ours + ladder vs RMA + ladder: +14.8 pp on both validation and test.** The 95 % CIs just include 0 ([−1.4, +32.5]
  and [−2.1, +33.3]); 9 clusters favour ours, 3 favour RMA. Honest claim: ours + ladder is better than RMA + ladder on
  the mean and on most clusters, but at 3 seeds × 16 clusters this is not significant at 95 %. The same holds vs PPO+DR
  + ladder (+4.5, CI [−8, +19]).
- **Caveats.**
  - The RMA arm's ILC uses a less exact closed-loop Jacobian (the z_hat feedback is dropped; see above). A stage that
    modelled the history might do better for RMA. Not tried: it needs the 400-dim history in the linearization.
  - The three RMA seeds fail the same way on ×0.6. The spread (sd 4.3) understates the risk of a design-level threshold
    effect.
  - The seed spread of ours (s1 70.8 %) is unchanged and remains its weakness.

## Car comparison redone with the task objective (validation, 2026-10-17)

**Protocol.**
- `car_redo.sh` builds the arms; `table_redo.py` makes the table (`runs/hw/redo_val_table.txt`).
- Baselines use OUR objective (`ppo_dr.py --reward task`: e_y + pace) and the SAME plan bank as the headline network
  (PL8 + `_mu80` / `_mu60`, 24 plans). RMA's phase 2 is fixed: on-policy, a_{t-1} history, H 40, action matching.
- 3 seeds per arm; 8 cars: the 5 plus friction ×0.9 / 0.7 / 0.6.
- Scored by `reeval.py` (12 runs × 5 chained laps) on the VALIDATION seed 301 (tag `_val`). Seed 1701 (every earlier
  number) is spent.
- "on our rungs" = the baseline flies and is scored on the plan rungs our ladder settled on per car
  (`--rungs-from v3drBtL_s<k>_ladR_lap10`): the idealized reference, with no real laps of its own.

**Results** (b25 = both 25° drift plans; mean ± sd over seeds; the last 8 columns are per-car b25 success, %):

| arm | b25 success | crash | all plans | nom | mass | mu | act | lag | ×0.9 | ×0.7 | ×0.6 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours zero-shot | 40.8 ± 4.0 | 45.8 | 49.9 | 58 | 90 | 0 | 78 | 50 | 50 | 0 | 0 |
| **ours + 10-lap ladder** | **89.9 ± 14.2** | **1.9** | **94.9** | 100 | 86 | 83 | 99 | 83 | 100 | 81 | 88 |
| PPO+DR (task) zero-shot | 49.8 ± 9.3 | 28.1 | 55.3 | 67 | 69 | 46 | 92 | 64 | 61 | 0 | 0 |
| PPO+DR (task) on our rungs | 79.5 ± 10.0 | 8.3 | 87.0 | 83 | 69 | 81 | 92 | 100 | 78 | 83 | 50 |
| PPO+DR (task) + our ladder | 85.9 ± 1.1 | 7.5 | 86.2 | 100 | 96 | 89 | 89 | 96 | 100 | 68 | 50 |
| RMA (task) zero-shot | 39.1 ± 3.5 | 31.6 | 52.1 | 50 | 51 | 38 | 74 | 50 | 50 | 0 | 0 |
| RMA (task) on our rungs | 72.0 ± 2.3 | 11.8 | 84.4 | 65 | 51 | 67 | 74 | 99 | 83 | 88 | 50 |

- Ours + ladder per seed: 100 / 69.8 / 100 % b25 (s1 is the known weak sim seed).
- PPO+DR + our ladder per seed: 84.4 / 86.5 / 87.0 %.
- The validation numbers reproduce the earlier seed-1701 ones for our ladder arms (100 / 70.8 / 99.5 %).

**What it shows.**
- **On the 8-car set, nobody succeeds zero-shot** (39–50 % b25). No method flies the ×0.7 / ×0.6 cars without a
  re-planned reference. The earlier 5-car zero-shot result (task RMA 77.5 % vs ours 70 %) does not carry over to the
  harder set with the bigger 24-plan bank.
- **The ladder stage is what makes the low-friction cars work, for any network.** It takes ours 40.8 → 89.9 % and
  PPO+DR 49.8 → 85.9 %.
- **Ours + ladder vs the best baseline.**
  - On 2 of 3 seeds ours reaches 100 % b25 with 0 crashes, which no baseline arm reaches on any seed (best 87 %).
  - The 3-seed means overlap: 89.9 ± 14.2 vs PPO+DR + our ladder 85.9 ± 1.1.
  - Ours crashes less (1.9 vs 7.5 %) and does better on all plans (94.9 vs 86.2 %).
- **The baselines given our rungs for free (no real laps): 72–80 %.** They are below ours + ladder, and below PPO+DR +
  our ladder. Our ILC updates add on top of the rung choice: PPO+DR on our rungs 79.5 → with our ladder stage 85.9.
- **The ×0.6 car is the hardest for the baselines** (50 % with rungs or ladder; ours 88 %).
- **Honest claim (validation):** our ladder stage generalizes across networks. Ours + ladder is the best arm on 2 of
  3 seeds and matches the best baseline + our ladder on the 3-seed mean, with fewer crashes. The seed spread (s1)
  remains the weakness.

**Frozen test pass (seed 2701, 2026-10-18 02:36; `car_redo_test.sh`, `runs/hw/redo_test_table.txt`).** Every arm
and seed as above, re-evaluated once on a fresh reeval seed; nothing was selected on it.

| arm | b25 success | crash | all plans | ×0.6 car |
|---|---|---|---|---|
| ours zero-shot | 40.1 ± 4.2 | 45.5 | 49.7 | 0 |
| **ours + 10-lap ladder** | **91.1 ± 12.5** (seeds 100.0 / 73.4 / 100.0) | **0.5** | **95.1** | 96 |
| PPO+DR (task) zero-shot | 48.6 ± 6.9 | 29.7 | 55.3 | 0 |
| PPO+DR (task) on our rungs | 80.0 ± 9.3 | 8.9 | 87.3 | 50 |
| PPO+DR (task) + our ladder | 85.9 ± 1.5 (seeds 84.4 / 88.0 / 85.4) | 7.8 | 86.0 | 51 |
| RMA (task) zero-shot | 38.5 ± 3.5 | 33.7 | 52.2 | 0 |
| RMA (task) on our rungs | 71.2 ± 2.1 | 11.5 | 84.5 | 51 |

- **The test pass reproduces validation within about 2 points on every row**, unlike the pogo's two test seeds, which
  differed by about 7 points. The car comparison is stable.
- **The claims hold on test:**
  - nobody succeeds zero-shot on the 8 cars;
  - our ladder stage makes the low-friction cars work for any network;
  - ours + ladder is the best arm: 100 % on 2 of 3 sim seeds, 91.1 % mean, 0.5 % crashes, 95 % on all plans;
  - PPO+DR + our ladder is at 85.9 % with 7.8 % crashes;
  - baselines given our rungs for free reach 71–80 %;
  - the ×0.6 car separates the methods (ours 96 %, the baselines 50–51 %).
- **The weakness stays the sim seed spread** (s1).
- **Protocol note:**
  - The b25 plan files were translated for the lab room (commit 7b5d9a6: +0.25 m x; figfast also +0.3 m y) after the
    validation pass.
  - The test script first re-scored one validation arm with the translated plans. It reproduced validation exactly
    (max |Δ success| 0.0): the car's errors are plan-relative.
  - The first launch of the test pass had started on the translated plans before this check existed. It was killed
    seconds in, and its partial outputs were deleted unread.

## Baseline diagnosis: the reward was the problem (2026-10-17; `car_baseline_fix.sh`, run on matcha)

**Finding.** PPO+DR and RMA were rewarded on the plan's full drift state (`sim_jax.ERR_SCALE`: e_y, e_psi, vx, vy, r).
Our headline network `v3drBt` optimizes e_y and pace only (`TASK_SCALE`).
- On the multi-body cars the figfast_b25 drift plan cannot be tracked in full state.
- Every full-state tracker crashes there on every car, the unperturbed one included, and the plan's own LQR as well.
- RMA also had two smaller bugs: phase 2 was off-policy, and its history was one period ahead of deployment (a_t vs
  a_{t-1}).

**Zero-shot, 5 cars** (b25 success (crash rate); all base plans):

| arm | square b25 | figfast b25 | all plans | crashes |
|---|---|---|---|---|
| ours `v3drBt_s0` | 80 % (0) | 60 % (0) | 80 % | 0 % |
| PPO+DR, track reward (old) | 55 % (30) | 0 % (100) | 54 % | 31 % |
| **PPO+DR, task reward** (`--reward task`) | 100 % (0) | 40 % (45) | 79 % | 6 % |
| RMA, track reward (old) | 90 % (5) | 0 % (100) | 64 % | 23 % |
| RMA, track reward + phase-2 fix (on-policy, H 40) | 90 % (0) | 10 % (85) | 65 % | 22 % |
| **RMA, task reward + phase-2 fix** | 80 % (0) | 75 % (0) | **81 %** | **1 %** |
| plan LQR | 80 % (0) | 0 % (90) | 52 % | 27 % |

**What this changes.**
- With the same objective as ours, the RL baselines are no longer broken.
  - RMA zero-shot is level with our network zero-shot (81 vs 80 %, 1 vs 0 % crashes).
  - PPO+DR is close (79 %), but still crashes on figfast.
- The RMA estimator fix alone is worth about 1 point here; the objective was the problem.
- **Every car comparison from before this section used the mis-specified baselines and must be redone with the task
  reward:** the RMA / PPO zero-shot rows, the data-matching study (ppo_real_car / exact oracles) and the coverage
  suite. The claim that ours beats the RL baselines zero-shot on the car does not survive. What remains to test is
  our hardware stage vs these fixed baselines at the real budget.

## LM trust region (2026-10-17, machine ube; `car_tr.sh`, runs/tr)

**Question.** Can one adaptive step rule replace the ladder recipe's hand-set step knobs (beta 0.5, delta 0.05, cap
0.05, trust region toward the old network w 1, progress rollback)?

**The rule** (`hw_stage.py --tr 1`):
- the full GN step (beta 1, no anchor) inside an LM trust radius;
- rho = measured / predicted reduction of the ILC cost J, per goal against that goal's last kept trial (goals cycle);
- the prediction is for the realized change: J(f) = J − (2f − f²)(J − J_pred);
- rho < 0.25 halves the radius; rho < 0 or a new crash rejects the step; rho > 0.75 doubles it (max 0.4);
- the newest trials are refit to convergence.

**Setup.**
- The 10-lap ladder recipe (`car_ladder.sh` + revert): 8 cars, the 3 ladder sim seeds.
- Scored rung-aware, as reeval.py: each car on the plan rung it settled on.
- Plans regenerated on ube (`gen_plans.sh`; `_mu60` by analogy with `_mu80`: `--mu-plan 0.6`).
- **ube reproduces matcha:** the recipe gives b25 100 / 67 / 100 % (s0 / s1 / s2), against matcha's 100 / 65.6–74 /
  99.5 %.

| arm | b25 success | all plans | crashes | rollbacks / run | rho (median) |
|---|---|---|---|---|---|
| `lad` (recipe) s0 / s1 / s2 | **100 / 67 / 100** | 100 / 88 / 100 | 0 / 6 / 0 | 5 / 10 / 4 | – |
| `lad_tr` (radius from 0.05) | 66 / 61 / 56 | 52 / 68 / 63 | 33 / 18 / 21 | 12 / 15 / 15 | −3 / −15 / −11 |
| `lad_tr_r20` (radius from 0.20) s0 / s2 | 50 / 61 | 63 / 54 | 19 / 24 | 16 / 16 | (1 sample each) |

(lad_tr_r20 s1 hung in its worker pool at iteration 3 twice and was abandoned; the pool hang is not debugged.)

**The trust region on top of the recipe's damping** (`car_trd.sh`: beta 0.5, delta 0.05, anchor 1, the fixed refit;
only the radius adapts, replacing the fixed cap and the progress rollback):

| arm | b25 success | all plans | crashes | rollbacks / run | rho (median) |
|---|---|---|---|---|---|
| `lad` (recipe, fixed cap 0.05) s0 / s1 / s2 | 100 / 67 / 100 | 100 / 88 / 100 | 0 / 6 / 0 | 5 / 10 / 4 | – |
| `lad_trd` (radius from 0.05) | 98 / 64 / 98 | 99.5 / 84 / 99.5 | 0 / 6.5 / 0 | 9 / 13 / 11 | 0.61 / 0.02 / −0.31 |
| `lad_trd_r20` (radius from 0.20) | 100 / 75 / 94 | 100 / 89 / 94 | 0 / 2 / 0 | 9 / 13 / 13 | 0.55 / −1.2 / −1.0 |

**Reading.**
- **On the car the full GN step is harmful, and the trust region cannot save it.**
  - With beta 1 and no anchor, steps that the nominal Jacobians predict to help crash the car (rho −3 to −15).
  - Each rejection costs a crash, out of a 10-lap budget, and pushes the ladder down a rung: even the unperturbed car
    ends on `_mu60` plans.
  - The radius halves after each crash, but too late. The real budget has no room for the trial-and-error the trust
    region needs.
- **The recipe's beta 0.5 and the trust region toward the old network are doing real work on the car.** The pogo's
  conclusion (with beta 1, the step size is not a knob) does not transfer.
- **The honest statement:**
  - one LM rule with textbook constants does NOT replace the car's step settings;
  - a conservative gain (beta 0.5 plus the anchor) is needed because the model's predicted cost change is wrong in
    sign for many full steps.
- **With the damping kept, the trust region does replace the fixed cap.**
  - It is level with the recipe on every seed, within one or two runs.
  - It is insensitive to where the radius starts: 0.05 and 0.20 give the same results.
  - It rejects more steps (9-13 vs 4-10 rollbacks): it pays for its own size estimate in trials.
- **The car's knobs, after this:**
  - beta 0.5 and the anchor are needed, because the model's sign is unreliable for full steps (small positivity margin,
    theory remark rem:posdomains);
  - the cap is not a tuned number: an adaptive radius from either start gives the same car.

## Baseline diagnosis: the RL baselines optimized a different objective (2026-10-17)

**Finding.**
- PPO+DR and RMA were rewarded on the plan's full drift state: `sim_jax.ERR_SCALE`, which weights e_y, e_psi, vx, vy
  and r.
- The headline network `v3drBt` is trained on the task objective `TASK_SCALE`: e_y and pace only.
- On the multi-body cars the figfast b25 plan cannot be tracked in full state. Every full-state tracker crashes there
  on every car, the plan LQR included, while ours flies it. The baselines were handicapped by their objective, not by
  RL.

**Other causes ruled out or found.**
- Not the training horizon: in the training sim, PPO+DR runs 27 s (5 laps) with 0 % (nominal) / 2 % (DR) failures
  and a smaller e_y than ours.
- RMA phase 2 had two bugs:
  - it was trained off-policy (teacher rollouts);
  - its history held a_t where the deployed buffer holds a_{t-1}.

  Fixed in `ppo_dr.py` (`--p2-onpolicy 1`, a_prev histories, `--hist 40`). This is worth only +5 points alone: the
  teacher with the true z reached only 53 %.

**Zero-shot on the 5 cars** (`car_baseline_fix.sh`, `runs/hw/*_zs`; 12-run evals; b25 = both drift plans at 25°):

| arm | b25 success | b25 crash | all plans |
|---|---|---|---|
| plan LQR | 40.0 % | 45.0 % | 52.5 % |
| PPO+DR, track reward (old) | 27.5 % | 65.0 % | 54.4 % |
| **PPO+DR, task reward** | 70.0 % | 22.5 % | 78.8 % |
| RMA, track reward (old) | 45.0 % | 52.5 % | 63.8 % |
| RMA, old teacher + fixed phase 2 | 50.0 % | 42.5 % | 65.0 % |
| **RMA, task reward + fixed phase 2** | **77.5 %** | **0.0 %** | **80.6 %** |
| ours `v3drBt_s0`, zero-shot | 70.0 % | 0.0 % | 80.0 % |

- **With the same objective, RMA zero-shot is level with (b25 77.5 vs 70 %) our zero-shot network.** Both have 0
  crashes, and both fail only on the friction ×0.8 car (`real_mu`).
- **PPO+DR with the task reward** still crashes figfast b25 on the nominal, mass and friction cars (22.5 % crashes).
- **Consequence for the paper.** Every car baseline number before this section used the track reward and understates
  RL. The comparisons to redo with the task reward:
  - zero-shot;
  - with our hardware stage;
  - the low-friction ladder (`_mu80` / `_mu60` bank);
  - the data matching (PPO / RMA on the cars).

  Ours after the 10-lap ladder is 100 % b25 on all 8 cars, so the open question is whether a task-reward RMA plus
  ladder rungs matches that zero-shot.
- **Single seed.** s1 / s2 of the task-reward baselines are needed.

## Exact-dynamics oracles: RL matches ours under idealized conditions (2026-10-12)

User: show that RL can transfer under idealized conditions, so the baselines cannot be dismissed as implemented wrong
(`log/dilc/plane/match/EXACT_ORACLES_RUNBOOK.md`).

**Setup** (`car_exact_oracles.sh`):
- PPO with a privileged critic (true state + z) on each multi-body car itself, with the exact code path and cars of the
  evaluation (`real_car.exact_check`; C0 reproduces `rma_real_ep0`: 52.5 vs 53.3 %);
- the idealized reference: `--rungs-from v3drBtL_s0_lad1_lap10`, i.e. each car flies and is scored on the plan rungs our
  method settled on;
- the RMA teacher with its true latent, up to 10k laps per car.

| arm (12 runs; the 5 cars) | b25 | all plans | crashes | b25 e_y | laps / car |
|---|---|---|---|---|---|
| **ours** `v3drBtL_s0_lad1_lap10` | 100 % | 100 % | 0 % | 4.8 cm | 9 |
| RMA exact, 0 / 384 laps | 60.8 / 62.5 % | 77.7 / 78.8 % | 8.8 / 8.5 % | 8.1 / 7.9 cm | 0 / 382 |
| RMA exact, 1,536 | 81.7 % | 92.1 % | 3.5 % | 7.1 cm | 1,533 |
| RMA exact, 3,072 | 100 % | 97.5 % | 0 % | 4.2 cm | 3,095 |
| **RMA exact, 5,000** | **100 %** | **100 %** | **0 %** | 2.4 cm | 5,159 |
| RMA exact, 10,000 | 100 % | 100 % | 0 % | 1.4 cm | 10,293 |

RL with exact dynamics matches our success at ~5,000 laps per car (b25 at ~3,000), about 550x our 9 laps, and tracks
tighter with more data.

**PPO+DR exact** (`ppo_exact`; the non-privileged actor, privileged critic, same rungs):

| laps / car | 0 | 1,536 | 3,072 | 5,000 | 10,000 |
|---|---|---|---|---|---|
| b25 / all / crash | 39.2 / 61.5 / 26.7 | 47.5 / 73.1 / 20.2 | 84.2 / 94.6 / 4.0 | **100 / 100 / 0** | 100 / 100 / 0 |

It also matches at ~5,000 laps.

**FADA exact fails** (`fada_exact`, `fada_exact2`). Setup: per-car IDMs from each car's own 6,000 episodes (`fada_collect_car.py`,
privileged relabelling, trunk target dims 0-4, H = 4), the oracle planner from our best arm, the same rungs.

Result: 7-8 % b25 zero-shot, and adaptation makes it worse (0-7 % at 2,016 laps, ~80 % crashes). Its own crash-heavy flights
are its adaptation data.

**Bug found and fixed** (`real_car.py`): the oracle planner looked its target deviation up 1 plan index (5 mm) ahead instead of
H control periods ahead (~7 indices per period at the measured speed). Every car FADA-oracle run before 2026-10-12 04:30 flew
that bug. The fix (`fada_exact2`) does not rescue FADA: 8.3 % -> 0 %.

**Without walls** (`fada_nowall`, `car_fada_nowall.sh`; the user's "what if you disable crashes?"): adapted with the room's walls off (`F1T_SAFETY_EY=10`: whole laps instead of crash-truncated ones; spin-outs still end a trial), evaluated with them (0.3 m). b25 success / b25 crashes at 0 / 24 / 96 / 384 / 1,536 / 2,016 laps: 8.3 / 85.8, 5.0 / 92.5, 1.7 / 98.3, 0.0 / 100.0, 0.0 / 91.7, 0.0 / 97.5. The walls are not what stops FADA.

On the car the inverse-dynamics route fails even with exact dynamics and an oracle planner; RL does not. PPO+DR (`ppo_exact`) and FADA (`fada_exact`, per-car IDMs from each car's own transitions,
`fada_collect_car.py`) follow in `car_exact_oracles.sh` / `car_exact_more.sh`.

## Low-friction fix: the reference ladder (2026-10-11 night / 10-12)

User: "fix our method for the car on low-grip scenarios, keep going until it is fixed". Criterion: a STABLE trajectory, grip
or drift, whichever the car settles into; slower is fine. Success as before: on track over 5 chained laps, RMS e_y ≤ 10 cm,
pace ≥ 90 % of the plan flown.

**Diagnosis**
- **Not the network.** The headline network (`v3drBt_s0`) failed the friction ×0.8 car (0 % on every drift plan, e_y 13-17 cm,
  no crashes) because the nominal plans ask for more grip than that car has. Zero-shot on plans re-solved for 0.8×
  friction (`_mu80`), the same network flies all six at 100 % (e_y 0.7-7.6 cm; a 4-run probe, `runs/hw/probe_v3drBt_mu80`).
- **Not the speed.** Slowing the nominal plans to 0.9 / 0.8 / 0.7× (`trajopt_drift --vscale`, `scheduler_slow.py`) changes
  nothing: the friction car stays at 0 % on b25 (e_y 13.6-17.0 cm), retrained on the slow bank or not. The reference has to be re-planned for less grip,
  not just slowed.

**Method: the hardware stage picks the reference by outcome** (`hw_stage --fallback-suffix _mu80,_mu60 --fallback-on band
--fallback-after 1`). The fallback ladder:
- a goal whose real trial misses the success band (a crash, or RMS e_y > 10 cm) steps one rung down: the same track and
  sideslip re-planned for 0.8×, then 0.6× friction;
- it uses outcomes only, with no parameter estimation;
- the evaluation flies each car on the rung it settled on, per track (`summary['rungs']`, `reeval.py`).

The network has to know the rungs' plans: `v3drBtL_s0` = the headline recipe (DR (B) sim stage, task objective) with the bank
PL8 plus its `_mu80` / `_mu60` variants. The sim stays nominal.

**Result (12 runs, `reeval.py`; b25 success / crash, all plans)**
- `v3drBtL_s0_lad1_lap10` (10 real laps):
  - **b25: 100 % / 0 % on all 8 cars**: the 5, plus ax:mu=0.9 / 0.7 / 0.6;
  - all plans: 100 % on the 5 and ×0.9; 99 % on ×0.7 and ×0.6 (figfast b0 at `_mu60`: 11 / 12);
  - friction ×0.8 (real_mu): `_mu80` on both tracks, b25 e_y 1.2 cm (square) / 5.2 cm (figfast).
- Rungs settled on: real_mu `_mu80` (both tracks), real_lag figfast `_mu80`, ×0.9 figfast `_mu80`, ×0.7 and ×0.6 `_mu60`.
  The other cars stay on the nominal plans.
- **The rungs' price in speed:** `_mu80` plans run at 90 % of the nominal plan's speed, `_mu60` at 78 % (mean |V|, b0 and
  b25, both tracks).
- **The budget matters.** At 4 laps, or with `--fallback-after 2`, the ×0.7 / ×0.6 cars cannot descend two rungs: b25 0 %,
  and the lag car's b25 58-62 %.
- The first version, on `v3drBt_s0` (whose bank has no `_mu60` plans), got 100 % except figfast b0 `_mu60` on ×0.7 / ×0.6
  (0 %: the plan LQR flies it, the network never saw a `_mu60` plan). That is what the bank extension fixes.
- Zero-shot, the bigger bank costs the nominal cars (b25 50-88 %). The hardware stage recovers them fully.
- **Seed spread (12 runs, 8 cars; b25 success / all-plans success / crashes over all plans; friction x0.8 b25)**

  | sim seed, hardware stage | b25 | all plans | crashes | real_mu b25 |
  |---|---|---|---|---|
  | s0, ladder (10 laps) | 100 % | 99.7 % | 0.3 % | 100 % |
  | s0, + revert + worst-goal order | 100 % | 99.7 % | 0.1 % | 100 % |
  | s0, sim-only stopping rule pick (it20) + revert | 100 % | 99.3 % | 0.4 % | 100 % |
  | **s2, + revert + worst-goal order** | **99.5 %** | **99.5 %** | **0.4 %** | **100 %** |
  | s1, ladder | 65.6 % | 80.6 % | 11.8 % | 50 % |
  | s1, + revert + worst-goal order | 70.8 % | 85.0 % | 4.0 % | 50 % |
  | s1, same at 16 laps | 71.9 % | 85.7 % | 6.1 % | 79 % |
  | s1, + stronger steps (cap .10, beta .8), 10 laps | 74.0 % | 88.9 % | 3.8 % | 54 % |
  | s1, stronger steps, 16 laps | 72.9 % | 84.4 % | 9.4 % | 96 % (but mass / act cars b25 4 / 50 %, crashes 79 / 50 %) |

  - **2 of 3 sim seeds** give the fully working low-friction car with the 10-lap recipe.
  - **Seed 1 is the outlier.** Its sim network crashes figfast `_mu80` on real_mu zero-shot (s0: 83 % success), settles on
    `_mu60`, and misses there by 0.3-1.8 cm.
  - **The sim-only stopping rule cannot tell s1 apart** (sim score 83.3 vs s0's 82.9).
  - `--fallback-revert 1` (a rung worse than the one above -> back up, locked) fixes the lag car's over-descent
    (crashes 50 -> 4 %) and costs nothing on s0. `--goal-order worst`: neutral.

**What to claim.**
- The reference ladder fixes the low-friction car. With the 10-lap hardware stage it reaches 99.5-100 % b25, 0-0.4 %
  crashes, on all 8 cars (frictions ×0.9 / 0.8 / 0.7 / 0.6) for 2 of 3 sim-stage seeds (s0, s2), at a speed price of
  10 % (`_mu80`) or 22 % (`_mu60`).
- Seed 1 is the outlier, 65.6-74 % b25: a weaker sim network crashes figfast `_mu80` on real_mu and settles one rung
  lower, with 0.3-1.8 cm near-misses. The sim-only stopping rule does not flag it.
- Slowing the plans alone does nothing for the friction car; re-planning for less grip does.
- Exact-dynamics RL matches ours on the car: privileged PPO on each exact multi-body car with our rungs, RMA (true latent)
  and PPO+DR alike, reach 100 % b25 / 100 % all plans / 0 crashes at ~5,000 laps per car vs our 9 (~550×).
- FADA fails even with exact dynamics, per-car exact IDMs and an oracle planner (≤ 8 % b25, ~80-100 % b25 crashes), and also when adapted without walls.

Code:
- `hw_stage.py`: `--fallback-suffix` ladder (comma-separated), `--fallback-on band`, `--fallback-ey`, per-car per-track
  rungs in the summary;
- `reeval.py`: ladder arms;
- `trajopt_drift.py --vscale`;
- plans `plans_mu02_tight/*_mu60` and b14 / b21 `_mu80`;
- `car_ladder.sh`.

## Tight tracks + 0.3 m envelope (the room), 2026-10-09 15:00 – 2026-10-10 00:16

This is the current result (μ 0.2). The μ 0.2 wide-track results below are archived in `archive_mu02_wide/`.

### Setup
Figures and videos live in `src/paper/car/` (moved out of this package 2026-10-10); the 24-lap figure set is in
`src/paper/car/figures/old_24lap/`.
- **Tracks** (`make_tracks.py tight`, `tracks/tight/`; plans `plans_mu02_tight/`): square2fast's straights cut 0.5 m
  per end (1 m each); figfast scaled uniformly in y by 0.886 (0.25 m per end: the 0.5 m cut failed for every
  controller). **Safety envelope 0.3 m** (`F1T_SAFETY_EY`): |e_y| > 0.3 m is a wall crash. `source env_tight.sh`.
- **Hardware stage: 2 chained laps per trial** (`--trial-laps 2`, the user's choice; iterations halved for the same
  24 / 48 / 96-lap budgets). Crashes roll back (`--crash-rollback 1`). The 1-lap arms are in `runs_1lap/`.
- Evaluation as before: `reeval.py`, 5 cars × 8 plans × 12 runs × 5 chained laps (`results_table.txt`). Success =
  on track, RMS e_y ≤ 10 cm, pace ≥ 90 %. Numbers below: β-25 plans, success / crash.

### Main result (`src/paper/car/figures/fig1_methods.png` … `fig7_plans.png`)
| | zero-shot | + 24 real laps |
|---|---|---|
| ours + DR (B, task objective) `v3drBt_s0` | 72.5 / 0.8 | **80.0 / 0.0** |
| ours + DR (B) `v3drB_s0` (s1) | 68.3 / 7.5 (68.3) | **78.3 / 0.8** (67.5) |
| ours + DR (A) `v3drA_s0` (s1) | 75.0 (49.2) | 50.0 / 35.8 (40.8) |
| ours, nominal sim `v3nom_s0` (s1, s2) | 51.7 (40.8, 40.0) | 40.0 / 44.2 (40.0, 40.0) |
| PPO+DR (+ our stage) | 36.7 / 54.2 | 47.5 / 50.8 |
| RMA | 46.7 / 50.8 | – |
| FADA | 0 / 100 | 0 / 100 |
| plan LQR | 40.0 / 47.5 | – |

- **80 % is the ceiling for every network of ours: the friction ×0.8 car fails** (4 of 5 cars at 100 %). It runs at
  e_y 10.5–12.5 cm and 90–92 % pace, just outside the success band.
- **On the tight tracks the hardware stage helps only the DR (B) networks.** It lowers the nominal-sim learner
  (52 → 40 %) and DR (A) (75 → 50 %). Their 40–50 % rows are square passing and figfast crashing on every run: the
  stage's chained laps on figfast push them into the wall. The no-trust-region (`_noTR`, 59 %) and open-loop-G
  (`_openG`, 58 %) variants do better than the default here.
- **Chained vs 1-lap trials** (`src/paper/car/figures/old_24lap/fig9_chained.png`, same 24 laps): DR (B) 65 → 73 % and crashes 18 → 7 % (seeds
  pooled); the nominal learner 57 → 40 %, DR (A) 62 → 45 %, no-exploration 49 → 13 %. Chaining suits a network that
  already holds the path; for a weaker one, the second lap starts from the first lap's error and drags the update.

### Lap budget (`src/paper/car/figures/old_24lap/fig4_lap_budget.png`; now fig3_budget; β 25, success / crash)
| laps per car | 2 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|
| ours + DR (B, task) | 70.0 | **80.0** | 80.0 | 80.0 | 80.0 |
| ours + DR (B) | 71.7 | **80.0** | 77.5 | 61.7 | 65.0 |
| ours, nominal sim (s0) | 53.3 | 40.0 | 41.7 | 45.8 | 45.8 |
| PPO+DR + our stage | 40.8 | 36.7 | 48.3 | 36.7 | 48.3 |
| per-track ILC (laps per plan × 2) | 58.3 | 57.5 | 57.5 | 69.2 | 80.0 |

4 laps per car is enough for the DR (B) networks. The task-objective one (`v3drBt`) holds 80 % to 10 laps; plain
DR (B) degrades after 6 (the mass and lag cars drop). The per-track ILC reaches 80 % at 10 laps, but only on the
two plans it flew: it has nothing for the held-out plans.

### Low-friction car (`scheduler_lowmu.py`)
Lower GLOBAL pace targets (`--pace-target 0.90 / 0.92`; the user rejected a local, curvature-based target) at 2–10
laps on both DR (B) networks. **real_mu stays at 0 % for every arm except plain DR (B) at 10 laps**: 42 % (pt92) and
50 % (pt90), and those arms lose the nominal and mass cars (50–92 %): 58–60 % overall. The lower target narrows
real_mu's e_y (12.5 → 9.4–10.3 cm) but the pace stays at 89–93 %: it moves the car towards the band edge, not into it.
The task-objective network is unchanged at 80 % for every target and budget. Best real_mu model so far: none.

### Data matching (`src/paper/car/figures/fig8_data_matching.png`; `ppo_real_car.py`, `fada_real_car.py`)
Baselines trained ON the five cars with privileged data, from their sim networks, up to 2,016 episodes (laps) per car:
- **PPO+DR, privileged critic**: 25 % → 47 % at 768 → **78 % at 1,536** → 90 % at 2,016 laps per car. It passes ours
  + DR (78–80 %) between 1,536 and 2,016 laps, and it gets the friction car to 50 %.
- **RMA teacher with each car's TRUE latent**: 53 % → 68 % at 768 → **83 % at 1,536** → 82 %.
- **FADA**, planner gain 0.5 / 0.8 / 0.95: 0 % at every checkpoint; with the oracle planner (refit on our real laps)
  18 % at 24, then 0–10 %.
- **Cost**: ours spends 0 crashes per car in its 24 laps; PPO 230, RMA 55, FADA 1,000–1,900 crashes per car by 2,016.
- So the baselines need **~60–80× our real data** (1,536 vs 24 laps) and hundreds of wall crashes to match.

### Perturbation suite (`src/paper/car/figures/fig10_axes.png` .. `fig12_matrix.png` once the 10-lap suite lands, 24-lap versions in `old_24lap/`; `runs/axes/*.json`)
β 25 success, networks adapted on each car WITHOUT the perturbation unless noted:
- **Single axes** (mass, friction, tire stiffness, motor constant, steering time constant, steering / current
  delays, steering offset; 22 cars), mean: ours + DR (B) adapted 87.9 %, zero-shot 71.6 %; ours nominal 56.1 %;
  PPO+DR + stage 48.9 %, zero-shot 29.5 %; RMA 42.0 %; LQR 45.5 %. Friction ×0.7 fails for everyone; at ×0.9 ours + DR (B)
  adapted reaches 83 %, every other network ≤ 50 %. A 2-period steering delay halves ours (92 → 50 %).
- **Sensing** (bad mocap, latency ×2, low rate, EKF lag, noise ×3, on all five cars): ours + DR (B) 56.7 %, zero-shot
  48.7 %; PPO+DR + stage 40.7 %; LQR 40.0 %; RMA 22.7 %. Bad mocap is ours' worst sensing case (40 %: figfast fails).
- **Starts**: a slow rolling start at 0.6 m/s hands over badly for every network (≤ 30 %; LQR best); a launch to
  1 m/s first restores ours + DR (B) to 65 % (PPO+DR 40 %).
- **Held-out track** (`mocap_squareH`, never trained or adapted on): too easy to separate methods. Every network passes
  4 cars; the baselines also pass the friction car there (PPO / RMA 95–100 %, ours 80 %).
- **Trained × tested matrix** (the hardware stage run ON a perturbed car, 9 × 9): no row beats the nominal-adapted
  network by much. Every row keeps 75–100 % on the nominal / mass / tire columns. The steering-delay, bad-mocap and
  latency columns are 50 % in EVERY row, including the row adapted on that very car (figfast still fails), and no row
  fixes friction ×0.7 (0 %). Adapting under a perturbation does not overfit to it, but it does not fix the timing
  ones either.

### Per-track ablation (`src/paper/car/figures/fig15_pertrack.png`; `scheduler_pertrack.py`, `merge_pertrack.py`)
One network PER TRACK (its own BC / sim stage / hardware stage on that track's plans) against the method's ONE
network for both tracks, at equal real laps per car (0 / 4 / 8), seeds 0-1 pooled, beta 25, success / completion:
- ours + DR (B): shared 68-74 % / 86-97 %; per track 40 % / 50-53 %. Square is identical (80 / 100 %); on figfast
  the per-track network crashes almost every run (0 % / 1-7 %) where the shared one completes 72-93 %. Training on
  both tracks HELPS the figfast network.
- ours, nominal sim: per track slightly better on success (45-54 % vs 40-46 %, from figfast 11-28 % vs 0-12 %),
  completion the same (55-64 % vs 53-70 %).
- => the one-network design holds; the cross-track interference suspected for the nominal learner is small.

### Stopping rule for the sim stage (`stop_analysis.py`; `runs/stopping/stop_analysis.md`, `src/paper/car/figures/fig13_stopping.png`)
Two sim stages run to 90 iterations, every 5th snapshot scored by sim-only validation (`sim_validate.py`: held-out
plans × nominal / perturbed starts / delay / disturbance / DR / wide DR) and by zero-shot transfer to the 5 cars.
- **The nominal-sim score is flat at 100 % and cannot choose.** Its argmax picks iteration 0–5: regret 12–15 points.
- **DR-family held-out scores track transfer**: Spearman +0.58 to +0.78 (DR / wide DR success), +0.57 / +0.83 (mean
  of the 5 non-nominal conditions); held-out e_y under DR up to +0.93. Perturbed starts anti-correlate (−0.35 / −0.68).
- **Rule: take the snapshot with the best mean held-out success over the non-nominal conditions** → iterations
  40 / 70, regret 3.3 / 0.4 points (SE per snapshot ~5). The pipeline's fixed 30 iterations: regret 6.7 / 7.9.
  Early stopping on that score needs a long patience (30 iterations): with 15 it stops the nominal run at
  iteration 5, before the DR scores start to rise.
- Same finding as the quadruped's snapsel (DR / perturbed scores predict transfer, the nominal score does not).
  Caveat: the target here is zero-shot transfer, not transfer after the hardware stage.

### Files
- Figures: `car_figures.py` (fig1–7; Wilson intervals now use each eval's stored run count),
  `car_study_figs.py` (fig8–12), `stop_analysis.py` (fig13), `car_traj_figs.py` (traj_*), videos via
  `make_car_videos.py` (`src/paper/car/videos/`).
- Schedulers (all finished): `scheduler.py`, `scheduler_laps.py`, `scheduler_match.py`, `scheduler_mu.py`,
  `scheduler_axes.py`, `scheduler_stop.py`, `scheduler_lowmu.py`; `regen_tight.sh` rebuilt the tables / figures / videos.

## μ 0.2 rerun (plastic tires), 2026-10-09 11:46–13:46

This is the current result. The μ 0.6 rerun from this morning is kept below; its files are in `archive_mu06/`.
The overnight RWD / Pacejka run is in `archive_rwd_mf/`.

### What changed from the μ 0.6 rerun
- **μ 0.2 everywhere** (`F1T_MU=0.2`), for plastic tires. This covers the Fiala TO, the Fiala nominal sim and the
  multi-body cars, whose real_mu variant is ×0.8, i.e. 0.16. The plans were re-solved in `plans_mu02/`; the speed
  target scales with μ (A_LAT = 5.5·μ/0.6), and the `_mu80` fallback plans are re-solved too.
- **Objective (per the user: "the network should be able to converge for EITHER drifting or gripping").** The sim
  stage still tracks the whole plan (ERR_SCALE). The hardware stage and the per-track ILC use the **task objective**
  (TASK_SCALE): path e_y plus pace |V| against the plan, with sideslip free. Success = on track, RMS e_y ≤ 10 cm and
  pace ≥ 90 % of the plan's. |β| is reported, not scored. The μ 0.6 table scored drift success on sideslip, so its
  0 % column is not directly comparable. Its grip column, and its e_y of 20–30 cm, are.
- **Lap-budget ablation** (`scheduler_laps.py`): 2–10 laps per car on the two β-25 plans, for ours (sim seeds 0 and
  1) and PPO+DR, plus per-track ILC at 1–5 laps per plan.
- Same pipeline otherwise: lifted-time G, no state lifting, nominal Fiala sim, and perturbations only on the
  multi-body cars. Evaluation: `reeval.py`, 5 cars × 8 plans × 12 runs × 5 chained laps.
  - `results_table.txt`, `figs/lap_budget.png` (`fig_laps.py`), `figs/budget.png`, `figs/methods.png`.
  - 20-lap chains: `logs/long_*.log`.

### Result: the drift plans now transfer, at partial sideslip
Full-drift plans (β 25°, both tracks). 5 cars × 2 plans × 12 runs per row.

| Arm | b25 success | fail | e_y (cm) | pace | \|β\| flown | held-out ok | grip ok |
|---|---|---|---|---|---|---|---|
| Plan LQR, zero-shot | 62 % | 22 % | 7.4 | 98 % | 13.2° | 74 % | 80 % |
| Ours (seed 0), zero-shot | 78 % | 4 % | 7.0 | 96 % | 13.3° | 79 % | 90 % |
| Ours (seed 0) + 2 laps | 79 % | 3 % | 6.2 | 96 % | 13.4° | 79 % | 90 % |
| Ours (seed 0) + 10 laps | 79 % | 8 % | 4.5 | 96 % | 13.6° | 79 % | 88 % |
| Ours (seed 0) + 24 laps | 79 % | 11 % | 4.1 | 97 % | 13.5° | 79 % | 79 % |
| Ours (seed 0) + 48 / 96 laps | 79 / 45 % | 11 / 28 % | 3.5 / 9.9 | 98 / 94 % | 13.6 / 12.8° | 78 / 43 % | 32 / 18 % |
| Ours (seed 1), zero-shot → + 24 laps | 70 → 70 % | 17 → 18 % | 8.3 → 5.6 | 96 % | 13.4–13.9° | 69 → 75 % | 81 → 88 % |
| Our learner + DR, A / B, zero-shot (seed 0) | 79 / 80 % | 3 / 0 % | 6.5 / 5.7 | 96 % | 13.0–13.3° | 79 / 80 % | 100 % |
| Our learner + DR, A / B, + 24 laps (seed 0) | 76 / 70 % | 13 / 10 % | 4.0 / 4.6 | 97 % | 13.8–13.9° | 79 / 73 % | 90 / 80 % |
| PPO+DR, zero-shot | 73 % | 2 % | 7.3 | 97 % | 14.4° | 92 % | 100 % |
| PPO+DR + 2 laps of our hardware stage | **96 %** | 0 % | 5.7 | 97 % | 14.8° | 91 % | 90 % |
| PPO+DR + 4 / 6 / 8 / 10 laps | 86 / 78 / 87 / 79 % | 0–4 % | 5.4–5.9 | 97 % | 14.5–14.9° | 84–91 % | 80–90 % |
| PPO+DR + 24 / 48 laps (2 / 3 seeds) | 83–84 / 56–84 % | 4–28 % | 4.5–7.8 | 95–98 % | 14.5–17.2° | 78–95 % | 80–100 % |
| RMA, zero-shot | 60 % | 2 % | 9.5 | 98 % | 14.5° | 85 % | 90 % |
| FADA-style, + 24 laps | 0 % | 100 % | — | — | — | 0 % | 0 % |
| Per-track ILC, 1 → 5 laps per plan | 69 → 77 % | 21 → 4 % | 5.8 → 5.6 | 97–98 % | 13.5–14.0° | 80 % | 99–100 % |
| Per-track ILC, 12 laps per plan | 80 % | 0 % | 5.5 | 97 % | 14.7° | 80 % | 97 % |

**Pattern.**
- **Every working method converges to a partial drift.** Mean |β| is 13–15° against the plan's 25°, at 96–98 % pace,
  on every arm. The task objective leaves sideslip free, and the cars settle between grip and the planned slide. The
  20-lap chains hold it with no drift-off:
  - ours + 24 laps covers about 19–20 laps per chain at e_y 0.9–3.4 cm and |β| 10–16° on real_nom, mass, act and lag;
  - the e_y slope is about 0 cm per 10 laps.
- **real_mu (μ 0.16) is the ceiling.** It caps the ILC-trained networks at 80 %: the other 4 cars are at 92–100 %,
  and real_mu at **0 %** for every budget. That holds for ours, for our learner + DR, and for the per-track ILC.
  - On real_mu the networks run wide (e_y 13–20 cm) or slide out (|β| 18–31°).
  - PPO+DR is the only family that handles real_mu: 83 % zero-shot and after 2 laps, at e_y 9.3 cm. Its DR covers μ.
  - Our hardware stage then trades real_mu away with more laps: 46 % at 24 laps, 38 % at 48.
  - RMA reaches 46 % on real_mu.
- **The hardware stage fixes PPO+DR's nominal-car gap in 2 laps.** PPO+DR zero-shot gets 50 % on real_nom and 54 % on
  real_mass; after 2 laps those reach 96 % and 100 %. That is the best arm here, 96 % b25 success, against 73 %
  zero-shot. With more laps it falls back toward 80–87 %, and 48 laps is noisy across seeds (56–84 %).
- **Ours (nominal sim) is already at the 4-car ceiling zero-shot.** Laps buy accuracy rather than success: e_y goes
  7.0 → 6.2 → 4.5 → 4.1 → 3.5 cm at 0 / 2 / 10 / 24 / 48 laps.

### Lap budget (`figs/lap_budget.png`)
Success, e_y and |β| against real laps per car on the β-25 plans: 0 = `_zs`, 2–10 = `_lapN`, 24 / 48 / 96 = `_hw*`.
Per-track ILC at b laps per plan is plotted at 2b; it spends the same again on the 6 other plans.
- **4–10 laps is enough.** Ours reaches its best success by 2 laps and half its e_y gain by 10. The rest of the gain
  (to 3.5 cm) costs 48 laps.
- **Past about 48 laps the stage over-fits the drift plans.** Grip-plan success drops 88 → 32 → 18 % at
  10 → 48 → 96 laps, with failures rising to 27–36 %. At 96 laps b25 success falls to 45 %, and a constant trust
  region (`_cTR`) only partly helps (59 %). Those cars are being pushed to drift a gripping plan.
- **Seed 1** starts lower (70 %) and stays at 68–76 %; e_y drops 8.3 → 4.7 cm by 10 laps.
- **Variants at the same budget** (seed 0):
  - 6 goals × 1 iteration (`lap6g6`) instead of 2 goals × 3: same success, worse e_y (6.5 against 5.7 cm).
  - Larger steps (`lap6big` / `lap10big`): same b25 success. Grip-plan success drops to 80 / 50 %, and held-out
    failures rise to 9–12 %.
  - Big steps don't help.
- **Per-track ILC** needs 10 laps on the β-25 plans to reach 77 %, and 96 laps to reach 80 %. It also fails real_mu
  at every budget, and gets 50 % on real_lag up to 4 laps per plan.

### Controls and ablations (seed 0, + 24 laps unless noted)
- **Sim stage:**
  - The sim-stage exploration matters: without it (`v3noexp`) zero-shot success is 21 %, against 78 %.
  - The open-loop-G sim stage (`v3olG`) is as good as ours: 78 % zero-shot, 80 % after 24 laps.
  - The lifted closed-loop G is not what carries the sim stage on this car.
- **Hardware-stage Jacobian:**
  - flipped G: 51 % and e_y 12 cm, so the direction matters;
  - open G: 79 % at e_y 6.2 cm;
  - no trust region / no rollback: 78 % / 79 %, so neither is needed at 24 laps.
- **Goal fallback to the `_mu80` plans** (`v6*fb`): 48–52 %, worse than without it (58 %). On the 20-lap chain the
  conservative plans do run real_mu clean (e_y 2.4–5.6 cm, |β| 20–25°), but against the nominal plan's pace that
  isn't a success.
- **RL warm-started from our sim stage** (`v5ppoNom` / `v5ppoDR`, zero-shot): 42 %.
- **FADA:** 0 %. The LoRA adaptation spins every car out.

### Compared with the earlier runs
- **μ 0.6 (`archive_mu06/`):**
  - No arm drifted the multi-body cars (0 % drift success). Grip transferred at 80–100 %, but the drift runs gripped
    up at e_y 20–30 cm.
  - At μ 0.2 the same pipeline tracks the drift plans at e_y 4–7 cm and holds 13–15° of sideslip.
  - The open-diff load-transfer problem behind μ 0.6 shrinks with μ: lateral load transfer scales with the lateral
    acceleration, about μ·g.
- **RWD / Pacejka overnight run (`archive_rwd_mf/`):** a different car (made-up driveline, μ 1.05); not comparable.

### From a fresh clone
Versioned:
- the μ 0.2 plans (`plans_mu02/*.npz`; missing LQR gains are recomputed and cached on first load);
- every sim stage's final network (`runs/<net>/policy_final.npz`);
- the per-car networks of the end-product videos (`runs/hw/{v3nom_s0_hw24,ppo_dr_lap2}/real_*_policy.npz`);
- the two tracks (`../tracks/raw/`).

Example, from `src/ilc_f1tenth/distilc` with the f1t env:

```bash
F1T_MU=0.2 F1T_PLANS=$PWD/plans_mu02 JAX_PLATFORMS=cpu python animate_drift.py --plan mocap_figfast_b25 --laps 4 \
    --compare ours@nom=runs/hw/v3nom_s0_hw24/real_nom_policy.npz@real_nom lqr@nom=lqr@real_nom --out fig.mp4
```

### Open
- **real_mu:** the nominal-sim ILC networks never handle a 20 % lower μ on the drift plans, while DR over μ does.
  Our learner + DR used the same DR family and still got 0 %, so its DR range or weighting needs checking.
- **96-lap over-fitting:** stop the hardware stage by budget (≤ 10–24 laps), or anchor the grip plans.


## μ 0.6 rerun, 2026-10-09 09:05–10:17 (superseded by the μ 0.2 rerun above)

This supersedes the overnight run. That run used a car I had made up: RWD, Pacejka tires, the gym's μ 1.05, and
double the real motor constant. Its notes, results, GIFs and code snapshot are in `archive_rwd_mf/`.

### Setup (per the user, 2026-10-09 morning)

- **The car:** LLA-MPC's model, `LLA-MPC-online` `origin/current`, `llampc/llampc/nmpc_gen_fiala_fixed.py`
  (`export_model`, exact=False), with the NMPC's mean tire model from `llampc_fiala_fixed.fiala_setup`:
  - single track, Fiala/brush tires with combined slip, Cf 250 and Cr 225 N/rad, μ 0.6, static axle loads;
  - **one wheel speed driving both axles** (front axle driven);
  - 4.6 kg; torque constant 11.82 · 1.5 · 2 · 0.000726 N·m/A;
  - current −25…50 A at 300 A/s, steering ±0.34 rad at 3.2 rad/s.

  `car_model.py` matches LLA's equations to 3e-16, verified against `ilc_f1tenth/dynamics.py`, which is the same
  code. The network acts through set points for steering and current; the servo and current loop are first
  order, rate limited, and clamped by a softplus (identity inside the range).
- **Fiala for both** (the user's instruction): the initial TO (IPOPT, `trajopt_drift.py`) and the nominal sim and
  linearization (`sim_jax.py`), with the **lifted-time** ILC G and **no state lifting**. The Fiala state is the
  multi-body car's planar projection [X, Y, ψ, vx, vy, r, ω_w, I, δ], so the Fiala Jacobians are taken directly at
  measured states.
- **"Real" cars:** the f1tenth_gym fork's multi-body model (`mb_fiala.py`, first generated from the
  fork's `multi_body.py` with only the tire block replaced by LLA's Fiala tire on each corner). Calibrated to the
  LLA car: mass, inertias, steering, per-tire stiffness Cf/2 and Cr/2, μ 0.6 on each wheel's own load.
  - Driveline: a locked centre shaft (motor inertia) into **open front and rear diffs**, the stock Traxxas 4x4
    setup (`mb_car.py`; viscous LSD coupling `LSD = 0`).
  - Five variants, as last night: real_nom, real_mass (+25 %), real_mu (×0.8), real_act, real_lag.
- **Drift plans:** IPOPT, Radau in arc length, periodic, homotopy in β_d. Speed target is
  min(design, √(5.5 m/s² / |κ|)). At β 25°:
  - square2fast 3.15 m/s, 3.55 s lap, β 16–25°, e_y ≤ 6.6 cm;
  - figfast 2.61 m/s, 5.84 s lap, β ±26–29°.

  On this car a drift is a **power slide**: all four wheels spin (slip 0.2–0.3), the current runs up to 50 A,
  and the steering points *into* the turn. The equilibria (β −10…−35°) are at V ≈ 2.1 / 2.4 / 2.95 m/s for
  R 0.75 / 1 / 1.5 m. At R 0.75 m only drift works; grip is steering-limited there. Conservative `_mu80` plans
  (solved for μ ×0.8) are about 10 % slower.
- **Scheduler:** `scheduler.py`, 80 jobs, the whole of last night's matrix. All done, none failed. Final
  evaluation: `reeval.py`, 5 cars × 8 plans × 12 runs × 5 chained laps (`results_table.txt`).

### Result: no method drifts the multi-body cars

| Arm | Drift success | Spin-outs | e_y (cm) | Sideslip error (°) | Grip success |
|---|---|---|---|---|---|
| Plan LQR, zero-shot | 0 % | 21 % | 30 | 17 | 80 % |
| Ours (nominal Fiala sim), zero-shot, 3 seeds | 0 % | 4–11 % | 21–24 | 17 | 80 % |
| Ours + 24 laps (3 seeds) | 0 % | 6–13 % | 22–23 | 17 | 80–87 % |
| Ours + 48 / 96 laps (96 also with a constant trust region) | 0 % | 10–16 % | 22–23 | 16–17 | 80 % |
| DR-A / DR-B, + 24 laps (2 seeds each) | 0 % | 5–53 % | 21–26 | 15–17 | 90 % |
| PPO+DR, zero-shot | 0 % | 56 % | 15 | 15 | 100 % |
| PPO+DR + our hardware stage, 24 / 48 / 96 laps | 0 % | 58–69 % | 14–19 | 14–15 | 100 % |
| RMA, zero-shot | 0 % | 63 % | 11 | 15 | 100 % |
| FADA-style | 0 % | 100 % | — | — | 0–60 % |
| Per-track ILC, 3 / 4 / 12 laps per plan | 0 % | 21–34 % | 29–30 | 16–17 | 85–90 % |
| Goal fallback (`_mu80`), 24 / 48 laps | 0 % | 4–11 % | 24 | 17 | 80–90 % |

**Pattern.**
- The ILC-trained networks stay on track by **gripping**. |β| is about 3–11° against the planned 22°, the car runs
  wide (e_y 20–30 cm), and it rarely spins out.
- The RL policies keep more sideslip but **spin out in 55–70 %** of the drift runs.
- Grip transfers for every method (80–100 %).
- The 20-lap chains (`long_eval.py`) agree. Ours + 24 laps covers 17–18 laps on real_nom without spinning out, but
  at |β| 3–10° and e_y 19–22 cm. PPO+DR + 48 laps completes square2fast on real_nom at |β| 11°, but spins out on
  figfast and on real_mu within half a lap.
- The flipped and open-loop controls show nothing: there is no drift progress to destroy.

**Why the hardware-stage ILC does not converge to the drift.**
- Lap costs stay flat over iterations. On square2fast 25°, real_nom: 2224 → 2264 → 2293 → 2255, sideslip error
  steady at 14°, while each Gauss–Newton step predicts about 5 % improvement.
- An aggressive diagnostic (`runs/diag/aggr_nom`: 6× the step cap, full GN step, no trust region, 8 laps per plan)
  lowered the square2fast cost noisily (2249 → 1583) without changing the sideslip error (13–15°). Figfast did not
  move.
- The Fiala linearization does not point toward a drift the multi-body car can hold. In the multi-body car the
  planned power slide breaks down in about 0.3 s:
  - **open diffs:** the unloaded wheels spin up (128 against 78 rad/s), the drive force is capped by them, the yaw
    rate collapses, and the car grips up;
  - **viscous LSD (0.01–1 N·m·s/rad) or locked axles:** left/right scrub gives an understeer yaw moment and the car
    departs (`t_lsd` sweep this morning).
- LLA's single-track model has one wheel speed for all four wheels and no left/right load or speed difference.
  The drift it plans depends on exactly that.

**Unsettled: can the multi-body car drift at all?** If it cannot, these drift numbers measure a plant with no
reachable drift rather than the methods. The next step, not done: optimize a steady drift directly on the multi-body
car. A JAX twin was built and matched numba to 1e-15 (`mb_car_jax.py`, `mb_jax.py`; deleted 2026-12-18, in git; it predates the
U_FLOOR and SLIDEFIX changes). Do this across diff
setups (open, LSD, locked) and decide which setup represents the real car, or plan with a model that has the
track-width effects.

Grip-only conclusions are not affected. `figs/` holds the summary plots of this rerun; no GIFs were made for it.

### Files added this morning
- `car_model.py`: rewritten to LLA's Fiala car.
- `mb_fiala.py`: the multi-body model with per-corner Fiala tires (edited by hand since; its generator was deleted 2026-12-18).
- `mb_car.py`: rewritten. LLA calibration, driveline, `LSD` coupling.
- `mb_jax.py` / `make_mb_jax.py`, `mb_car_jax.py`, `check_mb_jax.py`: the JAX multi-body twin. Not used in this
  rerun; deleted 2026-12-18.
- `scheduler.py`, `cache_lqr.py`.
- The rest of the pipeline was ported to the 9-state layout and offset-centred actions. `check_real_vs_sim.py`
  still matches (observation 6e-6).

## 2026-10-11 evening: budgets, final rows, perturbation suite on the stopping-rule network
- Real-lap budgets (src/paper/baselines.json 'budgets', select_baselines.py): LOW = 10 laps (the user's cap on our method),
  ASYM = 48 (car_budget.sh on v3drBt_stop: success 82.5 % at 0-24 laps, 84.2 / 84.4 % at 48 / 96; mean RMS e_y of the four
  non-friction cars 4.41 -> 4.11 (10) -> 3.82 (24) -> 3.53 (48) -> 3.54 cm (96): plateau at 48; 10 laps = ~1/3 of that gain).
- 48-lap arms for the other rows (car_asym.sh): more laps HURT every non-stopping-rule network -- DR (B) v3drB_s0 64 -> 50 %
  success (fails 2 -> 15 %), s1 61 -> 46; DR (A), nominal, PPO+DR flat within noise. The stopping-rule network holds (82.5 ->
  84.2, 0 fails).
- RMA / FADA rows = only the best non-oracle / best oracle of each (baselines.json): RMA zs 62.7 %, RMA true latent 82.1 % at
  1,536 laps, FADA v2-IDM zs 50.0 %, FADA v2-IDM + oracle planner (our 10-lap arm) 75.4 % at 0 laps (it DECLINES with its own
  adaptation: 71.7 @24, 45.8 @96, ~15 @2,016).
- Perturbation suite redone on the stopping-rule network + the picks (car_stop_axes.sh -> runs/axes/*_l10s.json; per-car
  adapted arms ax_*_drBtS_lap10; tp_matrix_l10s). Single-axis sweep (22 cars, beta 25): ours + 10 laps 91.7 %, zs 88.7, RMA
  oracle 83.8, FADA oracle 68.2, RMA 42.2, FADA 41.7. Friction x0.7: 0 % for everyone. Bad mocap / EKF lag: ours 32-40 %.
- Recordings / videos / traj figures re-made for these rows (record_final.sh; old videos in ~/ilc_ws/archive/car_videos_v3drBt_s0).
