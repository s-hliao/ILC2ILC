# DistILC hyperparameters and how they were set (2026-12-04, for Maitham's comment)

Every value below is MEASURED: read from the `args` stored with the runs behind the paper figures, not from script defaults.
The tuning history comes from the notes named in each row. Where I found no record of a sweep, the row says so.

## 1. DistILC_deploy (the figures' fine-tuning stage)

Run configs:
- Pogo: `log/pogo_servo/runs/{v3,tierab,tierc}/<net>_s<k>_PF/args.json`. All 4 starting networks × 3 tiers × 3 seeds use one identical config.
- Car: `paper_final_1203/car_sim/fig2_src_x8/ube/SB_tier_*_x8/summary.json`. All 4 networks × 3 seeds are identical, except that RMA adds `z_path 1`.

| paper symbol / knob | pogo | car | how it was set |
|---|---|---|---|
| step size β | 1.0 | 0.5 | Pogo: validation goals (seed 301), gentle v1 step vs full step; full step adopted (val. success 46 → 94 %). Car: the full step crashes the car (33 % crashes, 10-17 trust-region study), so the recipe's 0.5 was kept |
| damping ξ (λ = ξ tr(GᵀQG)/(Hm)) | 0.005 | 0.05 | Pogo: validation, 0.005 vs the v1 value (part of the 46 → 94 % change). Car: set once in the recipe; no sweep record found |
| error scales (Q = diag of 1/scale²) | apex 2 cm, speed 0.10 m/s | e_y 0.10 m, speed 0.24 m/s; other rows off | Set to the task tolerances; not tuned |
| RMS cap s_max | 0.1 (fixed) | trust-region radius r0 = 0.4 (= max) | Pogo: caps 0.05–0.20 give identical runs; only 0.025 binds. Car: 11-06 step screen (rule written first), cap 0.1 vs 0.4 vs 0.4 + full refit; the last ("SB") adopted, user-approved |
| adaptive trust region | off | on: ρ < 0.25 halves r, ρ < 0 rejects the step, ρ > 0.75 doubles r (max 0.4) | Textbook Levenberg–Marquardt constants (Nocedal & Wright 4.1), not tuned. Car 10-17: insensitive to r0 |
| rollback | yes: a new fall, or cost > J_last / 0.7, reverts and halves the cap | a crash reverts and halves r (`crash_rollback 1`) | Set once; no sweep record found |
| anchor ρ | 0 (off) | 20, toward the pre-update network on **nominal-sim states of two anchor plans** (not the buffer states), decayed by n0/(n0 + #trials), n0 = 6 | Pogo: validation, without the anchor converges fastest. Car: weight 1 / 5 / 20 (10-30, old simulator); weight 1 drifted the other plan, so 20 adopted. 11-07 ablation (rule written first): no anchor gives −5.5 % vs −31.9 %, far worse; 80 is slightly better (−4.2 pts) but **not adopted** |
| slope anchor (keeps the network's ∂π/∂x at the trial states) | none | weight 1 (`slope_w 1`) | Added 10-30 with the user's OK (the refit changed the feedback gains 2.4×); no sweep record found |
| replay / age weighting | every trial, weight 0.5^age | same | Pogo: age 0 + refit-to-convergence −8 to −12 pts. Car 11-07: age 0 / 0.25 / 1 → +6.9 n.s. / +3.2 n.s. / −2.8 pts (1 slightly better, **not adopted**) |
| refit | 800 Adam steps, lr 1e-4 | Adam lr 1e-4, batch 2048, **until 90 % of the GN step is realized or 8000 steps** | Pogo: 800 vs 3000 steps, lr 1e-4 vs 3e-4: unchanged. Car: the "SB" screen above; 11-07 "3000 steps, lr 3e-4" arm n.s. |
| goals per iteration J | 6 fixed training goals | 1 practised track | Pogo: the goal count sets the ceiling (2–3 goals plateau lower). Car: the protocol |
| trial length H | 3 s (300 steps, ~6 hops) | 2 laps chained without reset (2.05 lap times), from the start line | Pogo: 1.5 s trials worse at 48. Car: 2 laps so the trial includes the lap-to-lap transition the evaluation tests |
| training starts | perturbed drops, drawn once per goal (`pert_fixed 1`, `train_pert 1.0`) | start line, ±0.1 state jitter | Pogo: 10-18 validation (unperturbed training missed the perturbed-start failures) |
| iterations / budget | 6 iterations = 36 rollouts | 8 iterations (~20 laps), best iteration pooled over the 36 cars | Pogo: smallest budget within 2 pts of the plateau (instant leg; the servo leg plateaus at 12). Car: selection rule written before any result (sbX_one.sh header) |
| launch mask | — | trial counted from the first sample with \|V − V_plan\| < 0.5 m/s | Hardware launch protocol, approved 11-02 |
| RMA only | frozen adaptation module | same, plus `z_path 1`: G includes the adaptation module's path | Car: 11-06 RMA sensitivity study, adopted with the user's OK |

### Which data tuned what (MEASURED from the notes)
- **Pogo:**
  - Every choice was made on the validation goals (seed 301).
  - The paper's numbers are one frozen test pass on seed 4301.
  - Caveat in the notes: the full-step advantage was first seen on test seed 1301. It was re-checked on validation before adoption, and that seed was retired.
- **Car:**
  - The screens ran on other cells: the plastic held-out protocol (12 plastic cars, held-out peanut) and rubber ETHZ.
  - They did not use the 36 tier cars of Fig. car_sim.
  - The figure's evaluation seed (701) also differs from the stage seeds.

## 2. DistILC_train (simulation; pogo `runs/nom_s0/args.json`)

| knob | value | how set |
|---|---|---|
| init | BC of the Raibert controller (8 iterations) | — |
| iterations | 40, then a **sim-only stopping rule** picks the snapshot (iteration 15 nominal; 20 / 20 / 40 for + DR) | Rule: best mean success under DR draws over 20 s on the validation goals |
| rollouts per iteration (J) | 256 lanes × 3 s | not swept (no record found) |
| β, ξ, cap | 0.5, 0.02, 0.08 | no sweep record found |
| replay | last R = 4 iterations | no sweep record found |
| anchor ρ | 1 | no sweep record found |
| refit | 400 Adam steps, minibatch 4096, lr 3e-4 → 1e-4, 128 hidden units | no sweep record found |
| exploration | 70 % of lanes perturbed (drop pert 1.0, smooth action offsets rms 0.15); 30 % chained from the last batch's end states | no sweep record found |

## 3. Baselines (as run)
- **PPO_deploy:**
  - Pogo (`ppo_real.py`): 48 trials per iteration, 4 epochs, minibatch 4096, lr 3e-5, γ 0.98, λ 0.95, clip 0.2, KL-stop 0.02, log-std −2.3.
  - Car (`ppo_real_car.py`): 8 episodes per iteration, 8 epochs, minibatch 1024, lr 1e-4 actor / 1e-3 critic, critic warm-up 300, γ 0.98, λ 0.95, clip 0.2, std 0.049 / 0.046, privileged critic.
  - Tuning record: not found.
- **GPS (MDGPS):**
  - Car (`hw_stage_gps4.py`): the released code's defaults (5 samples per condition, KL step 0.2, code η / step rules, 5000-step S-step), dynamics prior n0 = 1 (the code's value, "no outcome tuning"), 24 iterations.
  - Pogo: **tuned on validation** (`gps_tune_1111.sh`: KL 0.2, prior n0 10, T 300), because the untuned run diverged.
- **FADA:**
  - Car figure-1 IDMs: horizon 4, λ 0.8.
  - The no-teacher fadaNP / fadaNR settings are not re-checked here.
- **Pretraining of PPO+DR / RMA:** not gathered in this pass.

## 4. Where the paper's method text differs from the code (fix the text or report the difference)
1. **Replay buffer:**
   - The text says "targets from the last R iterations".
   - That is true for DistILC_train (R = 4). DistILC_deploy keeps every trial, weighted 0.5^age.
2. **Anchor:**
   - The text says the anchor is pointwise at the buffer states, so the step shrinks by 1/(1+ρ).
   - Pogo deploy has no anchor. The car anchors at nominal-sim states of separate plans, with a decaying weight, so the 1/(1+ρ) statement does not describe the car.
3. **Refit:**
   - The text says "a fixed number of Adam steps".
   - True for the pogo. The car refits until 90 % of the step is realized (max 8000 steps).
4. **Cap:**
   - The text says a fixed RMS cap.
   - The car uses the adaptive LM trust region (starting at, and capped by, 0.4).
   - Both domains roll back on a new fall or crash. The pogo also rolls back on a cost rise.
5. **Not in the text at all:**
   - the car's slope anchor (`slope_w 1`);
   - the launch mask;
   - RMA's `z_path`.
