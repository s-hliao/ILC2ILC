# Car experiments rerun for the paper (2026-12-06; plan and rules written BEFORE any result)

**User, 12-06:**
- "get this all done tonight and let's run on more complex tracks"
- "run ablations as well, rerun all the car experiments as necessary for the paper"

**Context:** the update law is now the box-constrained Gauss–Newton step (`--box 1 1`, CONSTRAINED_GN_1206.md).

**Code:**
- matcha `~/ilc_ws/src/ilc_f1tenth/ilc2real_fix_1204` (copy of ube's `ilc2real_fix`, plus `--box`, `lotf_stage.py`, `camp_one.sh`);
- ube `~/ilc_ws/src/ilc_f1tenth/ilc2real_box_1206` (same code);
- Lambda `~/ilc_ws/src/ilc_f1tenth/ilc2real` (baselines).

## What needs rerunning, and why

| paper item | rerun? | reason |
|---|---|---|
| Fig. car_sim, DistILC_deploy arms (PPO+DR, RMA, DistILC_train, DistILC_train+DR; 3 seeds; square2fast; 36 tier cars) | **yes** | the step changed |
| Fig. car_sim baselines (PPO_deploy, GPS, FADA NP/NR) | no | they do not use the step; their runs and the combined-score rescoring (12-04) stand |
| LOTF-style baseline (new) | **new**, 3 seeds from PPO+DR | user 12-05 |
| hardware (Fig. car_hw) | cannot rerun from here | flown with the old step; the text must say so, or the new step must be flown |
| complex tracks | **new**: ETHZ (`ethzmobil43_b0_free_a33`) and `mocap_fig8R165_b0_free`, every arm | user: "more complex tracks" |
| ablations | **new** (below) | user |

**Why these tracks** (MEASURED 12-06: PPO+DR zero-shot, 12 tier cars, 2 laps):

| track | length | rms e_y | at steering lock | pace |
|---|---|---|---|---|
| ETHZ_a33 | 55 m, 20 s lap | 0.053 m | 9 % | 0.96 |
| fig8R165 | 21 m, both turn directions | 0.080 m | 13 % | 0.94 |
| square2fast (published) | — | 0.018 m | 3 % | — |

Both new tracks leave 3–4× the room to improve, and both reach the lock often enough that the constrained step matters.

**Rejected:**
- orca43: its 35 s lap makes G too large per trial;
- oval / bean: these never reach the lock and are not complex.

## Protocol (all arms, every track)

**Stage:**
- 36 tier cars, 8 iterations of one 2-lap trial from the start line (about 20 laps);
- the published SB args;
- anchor plans [track, figfast] on the new tracks.

**Evaluation:**
- `ladder_eval_runs.py`, its 0–8, seed 701, 4 starts at the quarter points;
- 5 laps, except 2 on ETHZ (20 s lap);
- combined score rms(e_y)/0.1 + max(0, 1 − pace)/0.1, spin-out = 5.

**Selection rule (as published):** each arm's curve stops at the iteration with the lowest pooled score (its × 36 cars × seeds); iteration 8 is reported beside it.

**Baselines:** the published fig-2 settings, with only the goal changed:

| baseline | settings | budget |
|---|---|---|
| PPO_deploy | `ppo_real_car.py` | checkpoints 8 / 24 / 96 / 384 episodes |
| GPS | `hw_stage_gps4.py --gps-n0 1` | 24 iterations |
| FADA NP / NR | `fada_real_car_tf.py`, LoRA | budgets 8 / 24 / 96 / 384 |
| LOTF | `lotf_stage.py` (from PPO+DR) | our trials and lap budget |

## LOTF-style baseline (`lotf_stage.py`; settings fixed once, before any result)

**Per trial:**
1. Fit a residual-acceleration ensemble on (vx, vy, r) to the measured transitions of all trials so far: 3 MLPs, 2×64 tanh, 1500 Adam steps at 1e-3, warm-started.
2. Train the policy by BPTT through the nominal model (RK4, 10 substeps) plus the ensemble-mean residual, with the residual treated as a constant as in LOTF.
   - horizon 20 periods (0.5 s), from measured trial states, 64 per step;
   - 25 Adam steps at 1e-4 per trial. First set to 300; changed by the one allowed sanity check (3 cars, before any campaign result):
     - 300 steps with the residual crashed all 3 smoke cars;
     - without the residual, the model loss falls with every step while the real rms e_y rises: 10 → 0.033, 25 → 0.029–0.032, 50 → 0.045–0.057, 300 → 0.073–0.095 (base 0.022–0.029);
     - 25 is the least harmful. On this car, BPTT through the nominal model exploits the model.
   - loss = our task error (e_y / 0.1, speed / 0.24).

**Limits:**
- PPO+DR networks only; RMA would need BPTT through its adaptation history.
- Not tuned; if it diverges, that is reported as-is, with one sanity check of the step count.

## Ablations

**Setup:** square2fast, PPO+DR × 3 seeds, the fig-2 protocol; each run changes ONE component of the new default.

| id | change | flag | question |
|---|---|---|---|
| A0 | the old unconstrained step | the existing published `_x8` runs | does the constraint help? |
| A1 | open-loop sensitivity (K = 0 in G) | `--jac open` | does the policy's feedback in G matter (closed-loop lifted G vs feedforward ILC's)? |
| A2 | full step | `--beta 1` | the step size |
| A3 | fixed RMS cap instead of the trust region | `--tr 0 --cap 0.4` | the trust region |
| A4 | no anchor | `--anchor-w 0` | the output-space anchor |
| A5 | last trial's targets only | `--age-decay 0` | the replay of all trials |

**Report per ablation:** best-iteration pooled combined score as % of its own zero-shot, against the default (box) run of the same seed; paired per (seed, car) sign test; spin-outs; time at lock.

**Rule:** an ablation "matters" if it changes the pooled % by more than 5 points with a sign-test p < 0.05. Otherwise "no measurable effect at this budget".

## Machines (resource limits: matcha load ≤ 34, ube ≤ 34 of 36 CPUs, Lambda ≤ 46 of 48 cores)

| machine | runs |
|---|---|
| ube | box main runs: PPO+DR / RMA (running since 02:39), then DistILC_train / +DR × 3 |
| matcha | ablations A1–A5 (15 runs), then complex-track DistILC arms (PPO+DR / RMA × 3 × 2 tracks = 12) |
| Lambda | complex-track baselines (PPO_deploy, GPS, FADA NP / NR × 3 × 2 tracks), LOTF on all 3 tracks × 3 seeds |

## Log

**2026-12-06 04:45: Lambda PPO_deploy on fig8R165 failed at launch.**
- Cause: `ppo_real_car.py` was not on Lambda (the published PPO ran on ube). `lambda_camp.sh` then wrote empty evaluations and logged them "OK".
  - Its progress lines also print "384" instead of the job kind: a bash loop variable is shadowed. Cosmetic.
- Fix:
  - copied the file (identical to ube's fig-2 version);
  - deleted the bogus `runs/camp/ppo_mocap_fig8R165_s*`;
  - rerunning them with `lambda_ppo_redo.sh` (cores 43–45, sequential).
- The ETHZ PPO jobs, still queued, will find the file.

**LOTF trial errors (MEASURED, last trial, `lotf_*.log`):**

| track | zero-shot trial e_y | last trial e_y |
|---|---|---|
| square2fast | ~0.03 m | 0.10–0.11 m |
| fig8R165 | — | 0.13–0.14 m |

The 25-step BPTT updates still degrade the policy over 8 trials. The ladder evaluation will give the scored numbers.

**2026-12-06 08:44: box screen done (ube, 6 runs). Scored with `scratchpad/box_compare.py`, per the rule in `sbBOX_one.sh`.**

Pooled combined score: mean over 36 cars × 3 seeds at the best iteration, as % of zero-shot (MEASURED).

| network | zero-shot | old step (`_x8`) | box step (`_x8box`) | paired sign test, per (seed, car) | spin-outs |
|---|---|---|---|---|---|
| PPO+DR | 1.055 | 0.891 (−15.6 %, it 7) | 0.859 (−18.6 %, it 8) | box better 74 / worse 34, p = 1.5e-4 | 0 / 0 |
| RMA | 0.806 | 0.600 (−25.6 %, it 8) | 0.614 (−23.9 %, it 6) | box better 43 / worse 65, p = 0.043 | 0 / 0 |
| both, pooled | | −19.9 % | −20.9 % | | |

**Decision:** ADOPT. The box step is not worse by more than 5 points pooled and has no extra spin-outs.
- PPO+DR is 3 points better.
- RMA is 1.7 points worse; the sign test is borderline.
- The RMA box curve is flat from iteration 4 on (0.615 → 0.614), while the old step kept creeping down (0.616 → 0.600).

**Commanded steering at the bound** (`mu_lock`, the network's mean steering action ≥ 0.98 of the lock, during stage trials; box runs only, because the old runs did not log it):

| network | iteration 0 | iteration 7 |
|---|---|---|
| PPO+DR | 13 % | 22 % |
| RMA | 25 % | 36 % |

With the box, the targets are feasible by construction, so "at lock" here means on the bound: the constrained optimum, not a request past it.

**2026-12-06 13:33: 8 complex-track jobs moved from matcha to Lambda.**
- Lambda's baseline queue finished at 13:32: all 33 runs, including the PPO redo, every one with a non-empty evaluation.
- On matcha, the next free index of `matcha_queue.sh` (`logs/camp/.qi`) was set from 19 to 27 under its flock, so matcha skips these jobs.
  - The script itself was not edited.
  - Matcha keeps the fig8R165 PPO+DR s0–2 and RMA s0 runs already started.
- Lambda (`ilc2real_fix_1204`, an rsync copy of the same code) runs, 8 × 5 cores, via `lambda_trk.sh` → the same `camp_one.sh`:
  - fig8R165 RMA s1, s2;
  - ETHZ_a33 PPO+DR / RMA × 3.
- The simulator and track files are md5-identical (`mb_sim/*.py`, tracks).
- First trials look sane: ETHZ PPO+DR s1 zero-shot e_y 0.056 m (audit: 0.053).
- The results will be rsynced back to matcha `runs/camp/` for scoring.

**2026-12-06 15:40: square2fast scored (box, 'move' version). MEASURED, `scratchpad/score_arms.py` + `score_sq.py`.**

Pooled combined score at the best iteration, as % of own zero-shot; 3 seeds × 36 cars; no spin-outs in any arm.

**Ablations** (PPO+DR; the reference is the box default, −18.6 %):

| ablation | result | vs default | paired sign test (better / worse), p | verdict (rule: > 5 points and p < 0.05) |
|---|---|---|---|---|
| A0 old unconstrained step | −15.6 % | +3.0 | 34 / 74, p = 1.5e-4 | no measurable effect (< 5 points) |
| A1 open-loop G | −3.2 % | +15.4 | 9 / 99, p = 3e-20 | **matters**: the feedback in G is needed |
| A2 β = 1 | −16.0 % | +2.7 | p = 0.33 | no effect |
| A3 fixed cap 0.4 | −23.2 % | −4.5 | 71 / 37, p = 0.0014 | no measurable effect (< 5 points), though the fixed cap is slightly better |
| A4 no anchor | **−30.5 %** | **−11.9** | 101 / 7, p = 2e-22 | **matters: removing the anchor HELPS here** (it contradicts the 11-07 ablation on the old simulator / plastic protocol) |
| A5 last trial only | −16.9 % | +1.8 | p = 0.067 | no effect |
| LOTF (baseline) | −0.4 % pooled (−8.5 % per car) | | 37 / 71 | worse than every DistILC variant |

**DistILC_train / +DR with the box step:**
- Selected (best) iteration: DistILC_train −2.7 % at iteration 2; DistILC_train+DR 0 % at iteration 0.
- At iteration 8 both are **+13.6 % / +12.9 % worse**.
- The old step was flat (0 % / −0.7 %).

**Cause** (MEASURED, F1T_GN_DUMP, `scratchpad/fix_check.py`):
- These sim-trained networks command past the limits a lot: |u| up to 1.8, 24 % of steering samples > 1.
- Their closed-loop G has columns up to 4e6, so λ makes the QP step about 0.
- The 'move' version therefore only did the forced move of over-limit rows onto the box. Its linear prediction |G d0| = 1.3e4 against |e| = 10 gave J_pred ~ 1e16, and the forced move retrained the saturated outputs.
- PPO+DR and RMA are not affected:
  - J_pred/J ≤ 0.97 in every trial of their box runs;
  - dumped steps: |G d0| = 0.1, and the step agrees with the fixed one (cos 1.000).

**Fix:** `--box-out hold` in ilc_core / hw_stage. The default stays 'move', so the finished runs reproduce. A row already past the limit is left there; the step may move it inward, never further out.
- Real dumps: DistILC_train J_pred/J = 0.98; PPO+DR / RMA step cos(move, hold) = 0.972 / 0.9985.
- Running on ube: `ube_queue3.sh`. Round 1 is DistILC_train / +DR ×3. Round 2 is PPO+DR / RMA ×3 with hold; its rule is in the script header: within 2 points, the 'move' PPO+DR / RMA runs (ablations, new tracks) stand.

## Anchor test (written 2026-12-06 ~20:00, BEFORE any of these runs; user: "do some extensive testing before we drop it")

Why: A4 (no anchor, PPO+DR, square2fast, box 'move') scored -30.5 % vs -18.6 % with the anchor (p = 2e-22). The anchor's job is to keep the
network's outputs on the nominal plans (square2fast + figfast), i.e. to protect what was NOT practised; A4 only scored the practised track.
Scripts: ilc2real_fix_1204/camp_anchor.sh (= camp_one.sh + --iters/--anchor-w/--box-out + held-out scoring), anchor_queue.sh, jobs_anchor_{ube,lambda,matcha}.txt.

Arms (anchor-w 20 = published vs 0), 3 seeds each, published SB args otherwise, constrained step:
1. square2fast, PPO+DR, 16 iterations, both arms, hold (ube anc16 / noanc16): practised its 0-16 and held-out its 0 2 4 6 8 12 16.
2. square2fast, RMA, 8 iterations, hold: anchor = mainhold_rmaN (queue3), no anchor = noanc_rmaN (matcha); both scored held-out.
3. New tracks, 8 iterations, both networks: anchor = trk_* (box 'move'), no anchor = noanctrk_* with the same 'move' step (practised only).
Held-out tracks (2 laps, 36 tier cars, seed 701, 4 starts): peanut, oval165_a40, stadT, figfast (figfast is an anchor plan itself).

DECISION RULE: drop the anchor only if ALL hold, for BOTH networks:
(a) practised, best-iteration rule within its 0-8: no anchor better by > 5 points pooled with sign test p < 0.05 on at least 2 of the 3 tracks,
    and worse by > 5 points on none;
(b) held-out, pooled over the 4 tracks, at the iteration (a) picks: no anchor not worse than anchor by > 5 points of the anchor arm's own
    held-out zero-shot, and no more spin-out runs;
(c) 16 iterations (PPO+DR): no-anchor's practised score at it 16 within 10 % of its best, and no more spin-outs than the anchor arm at it 16.
If (a) holds but (b) or (c) fails: keep the anchor and report the trade-off (practised gain vs held-out / long-run cost).
Also checked: anc16 its 0-8 vs mainhold_freePPON (same config, 8 its) — run-to-run reproducibility.

## 12-06 ~21:00 results (MEASURED)
- Hold step, ours / ours+DR (sim-trained): it8 +1.6 % / -0.3 % (move version +13.6 % / +12.9 %); flat, as with the old step.
- Queue3 rule, PPO+DR: hold -19.5 % vs move -18.6 % pooled best (it 8 both), diff 0.9 pts < 2, sign test 60/47 p = 0.25 -> the 'move'
  PPO+DR runs (ablations, new tracks) stand. RMA pending (~23:30).
- Stopping rule: the published fig-2 best iteration = the last (8) for PPO+DR and RMA, so a deployable "fly the latest" rule gives the
  same headline numbers. (Pogo: not so — RMA + stage last iteration is worse than RMA zero-shot on tiers A/B: 0.127 -> 0.295, 0.201 -> 0.369.)
- 22:10 Queue3 rule, RMA (MEASURED): hold -26.5 % (best it 8) vs move -23.9 % (best it 6; it8 -23.8 %), diff 2.6 pts > 2,
  sign test hold better 89 / worse 19, p = 5e-12, spin-outs 0/0/0 both. RULE FAILS for RMA -> report both and flag:
  the 'move' RMA runs (ablations, new tracks) may understate RMA + stage by ~2.6 pts. PPO+DR passes (0.9 pts, p = 0.25).
  Anchor test arm 2 (RMA) already uses hold on both sides; arm 3 (new tracks) uses 'move' on both sides, so each comparison is like-for-like.
- 23:30 New tracks (MEASURED; box 'move', anchor on, 8 its, 3 seeds x 36 tier cars x 4 starts = 432 runs; last-iteration per-car sign test vs own zero-shot):
  ethzmobil43   PPO+DR -20.6 % (best = last it 8; better 106 / worse 0, p = 3e-32; spin-outs zs/last 4/1)
  ethzmobil43   RMA     -9.1 % (best = last it 8; 90 / 11, p = 1e-16; spin-outs 1/0)
  fig8R165      PPO+DR -30.2 % best it 7, -26.1 % at it 8 (101 / 7, p = 2e-22; spin-outs 0 -> 2-3)
  fig8R165      RMA    -49.8 % (best = last it 8; 105 / 3, p = 1e-27; spin-outs 0/0)
  RMA numbers used the 'move' step; per the queue3 flag they may understate RMA + stage by ~2-3 pts.

## 12-07 ~07:30 Anchor test result (MEASURED; rule above; script ilc2real_fix_1204/anchor_rule_1207.py) -> KEEP THE ANCHOR
(a) practised, best it in 0-8, no-anchor minus anchor (pts of own zero-shot):
  PPO+DR: square2fast -13.7 (102/6, p 1e-23), ethz -16.1 (99/8, p 4e-21), fig8R165 +3.6 (61/47, p 0.21) -> (a) HOLDS
  RMA:    square2fast -0.4 (p 0.63), ethz -12.8 (79/24, p 5e-8), fig8R165 -0.8 (p 0.067) -> (a) FAILS (1/3)
(b) held-out (peanut, oval165_a40, stadT, figfast; 2 laps; it 8): score diff within 5 pts for both (+2.3 / +0.8), but spin-outs
  PPO+DR 35 (no anchor) vs 10 (anchor), RMA 3 vs 2 -> FAILS for both. No-anchor PPO+DR spin-outs are all on figfast (5 -> 34).
(c) PPO+DR 16 its: no anchor it16 -34.5 % (= its best), spin 0; anchor -22.8 %, spin 0 -> HOLDS.
Repro: anc16 its 0-8 = -19.5 % at it 8 = mainhold_freePPON -19.5 %.
Held-out per track at it 8 vs zero-shot (cars better/worse):
  PPO+DR anchor: peanut -1.5 %, oval +0.2 %, stadT -1.6 %, figfast +15.8 % (spin 5 -> 10)
  PPO+DR no anc: peanut -8.9 %, oval -29.5 %, stadT +5.3 %, figfast +35.0 % (spin 5 -> 34)
  RMA anchor:    peanut +29.0 % (11/97), oval +10.9 %, stadT +3.4 %, figfast +16.8 %
  RMA no anc:    peanut +9.6 %, oval -0.3 %, stadT +8.8 %, figfast +27.7 %
FLAG: in sim the stage practised on square2fast makes held-out tracks WORSE on average for both networks with the anchor
(+3.0 % PPO+DR, +11.2 % RMA; RMA peanut +29 %). Not inspected yet (which cars, which laps, what changes in the driving).

## 12-07 13:05 H2, nearby goals (MEASURED; near_eval_1207.sh on Lambda; anchored arms anc16 PPO+DR / mainhold RMA, it 8 vs 0, 2 laps, 36 cars x 4 starts x 3 seeds)
practised square2fast: PPO+DR -19.5 % (e_y 2.4 -> 3.2 cm, pace 0.919 -> 0.947), RMA -26.5 % (e_y 2.6 -> 2.6, pace 0.947 -> 0.967)
never practised:         PPO+DR                          RMA
  x0.8 speed             -4.3 % (79/28, p 8e-7)          -1.9 % (70/38, p 0.003)
  x1.1 speed             -3.7 % (90/17, p 4e-13)         +2.0 % (n.s.)
  x1.2 speed             +6.4 % (n.s.; spin 0 -> 2)      +11.4 % (5/103, p 7e-25)
  mirror square2fastM    +4.0 % (41/66, p 0.02)          +13.8 % (32/76, p 3e-5)
  squareH                +10.0 % (31/76, p 2e-5)         +6.5 % (n.s.)
e_y grows on every near goal (e.g. RMA x1.2 6.4 -> 11.4 cm); pace rises slightly. With ONE practised goal, H2 ("near the practised goals")
is not supported on the car. Proper H2 test launched: multi_queue_1207.sh (practise x0.8 + x1.2 alternating, same 16 laps; score inside
x1.0 / x1.1, outside x0.6 / x1.35; single-goal control scored on the same plans).

## 12-07 22:30 anchor-0 ube queue (jobs_car0_ube.txt) scored (MEASURED; scratchpad score_car0.py; square2fast practised its 0-8, held-out 4 tracks)
| start | practised zs -> it8 | held-out zs -> it8 (spin-outs /1728) |
| DistILC (BC) base | 0.929 -> 0.943 (+1.5 %) | 6.303 -> 6.336 (24 -> 23) |
| DistILC + DR base | 0.762 -> 0.760 (-0.4 %) | 3.725 -> 3.713 (11 -> 13) |
| H3 BC-pretrained PPO | 0.861 -> 0.727 (-15.5 %) | 1.985 -> 2.151 (36 -> 37) |
| H3 PPO+DR it 100 | 0.842 -> 0.677 (-19.6 %) | 1.830 -> 1.945 (7 -> 19) |
| H3 PPO+DR it 200 | 0.908 -> 0.664 (-26.8 %) | 1.910 -> 2.004 (3 -> 24) |
| PPO+DR full (noanc16, it16) | 1.055 -> 0.692 (-34.5 %) | 1.978 -> 2.108 (5 -> 33) |
DistILC base nets: the GN step itself predicts only 1-8 % (J -> Jp) vs 24-60 % for PPO+DR, weights move 0.1-0.3 % vs 3-13 %; same with anchor 20
(hold +1.6 / -0.3 %, move +13 / +13 %) -> not an anchor-off effect; cause not yet inspected. Held-out with anchor 0: every start +5..+8 %, spins up.
