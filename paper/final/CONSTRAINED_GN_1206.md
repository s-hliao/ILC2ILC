# The Gauss–Newton step under actuator limits (2026-12-06)

User, 12-04/06: "we have to deal with the issue of steering at lock", "change the update law in a principled way to account for actuation limits", "recalculate via constrained optimization the gauss-newton step given the actuator limits".

## 1. What goes wrong now (MEASURED)

**Applied steering at the lock** (PPO+DR s0, fig-2 run `SB_tier_freePPON_s0_ss9001_x8`):
- 12 tier cars, 2 laps from the start line, after handover.
- "At lock" means |δ_cmd| ≥ 0.98 × 0.34 rad.
- Script: `scratchpad/lock_check.py`.

| track | plan max \|δ\|/lock | at lock, zero-shot | at lock, after 8 iterations on square2fast |
|---|---|---|---|
| square2fast (practised) | 0.81 | 3 % | **25 %** |
| fig8R165 | 0.80 | 13 % | 17 % |
| oval165_a40 | 0.69 | 0 % | 0 % |
| fig8R120 | 1.00 | 52 % | 52 % |

**Steering targets the current step writes** (smoke test, 3 tier cars, iterations 0–1): 24–55 % are at or past the lock.

The cause is structural (INFERRED from the derivation, consistent with the above):
- G is a linearization at the measured actions.
- Inside the lock the clamp's slope is 1, so G cannot see a bound that is not active yet.
- The unconstrained step therefore extrapolates straight through it.
- The refit then trains the network on commands the car cannot apply.
- The next trial shows no gain from them, and the following step asks for still more.

## 2. The constrained step

**Feasible set.** Let 𝒰 = {u : u_min ≤ u ≤ u_max} be the actuator box:
- steering command within ±lock;
- motor current within [I_min, I_max].
- In normalized actions both channels are |u| ≤ 1.

**The step.** Take the Gauss–Newton step on the same regularized least-squares problem, restricted to actions the actuators can produce:

    Δu* = argmin_{Δu : u + Δu ∈ 𝒰}  ½‖e + G Δu‖² + (λ/2)‖Δu‖²,      u_opt = u + β Δu*.

- With no active bound this is exactly the current step, −(GᵀG + λI)⁻¹Gᵀe.
- It is a box-constrained least-squares problem, i.e. constrained (lifted) norm-optimal ILC.
- It is also the subproblem of projected Gauss–Newton / Levenberg–Marquardt.

**Properties** (exact unless tagged).
1. *Feasibility is kept by β and the trust region.*
   - 𝒰 is convex and u ∈ 𝒰, so u + tΔu* ∈ 𝒰 for every t ∈ [0, 1].
   - The step size β and the RMS cap / trust-region scaling only shrink t.
   - A measured command already past the box, which the plant clamps anyway, is first moved onto it. This is a free move for the plant, and the linear prediction carries it.
2. *It is a projection of the old step.*
   - The QP objective equals ½(Δu − Δu_unc)ᵀ(GᵀG + λI)(Δu − Δu_unc) plus a constant.
   - So Δu* is the projection of the unconstrained GN step onto the feasible set, in the metric of the damped Gauss–Newton Hessian.
3. *The stopping point is the constrained optimum.*
   - Δu* = 0 exactly when −Gᵀe ∈ N_𝒰(u), the normal cone of 𝒰 at u.
   - That is the first-order (KKT) condition for the real system's measured error over the actions the actuators can produce.
   - The old step stops only at Gᵀe = 0, which can be unreachable when the best feasible action sits on a bound.
4. *Convergence carries over* (INFERRED, local argument with the metric frozen).
   - Projection onto a convex set is nonexpansive in any fixed inner-product norm, so it does not break a contraction.
   - If the unconstrained trial iteration contracts in the (GᵀG + λI) norm, the projected one does too.
   - The rate is the same or better, toward the constrained fixed point.
5. *What the optimizer does instead.*
   - When the turn needs more steering than the lock, the only feasible way to reduce e is through the other actuator.
   - Through G it changes the current: braking earlier or carrying less speed.
   - That is the behaviour we want, rather than asking for steering that does not exist.

## 3. Implementation (`ilc2real_fix_1204/ilc_core.py`, flag `--box 1 1` in `hw_stage.py`; old path unchanged)

**Solver.**
- FISTA (projected accelerated gradient, step 1/L with L from power iteration), 600 iterations.
- Then a projected-Newton polish (Bertsekas 1982):
  - fix the active set (at a bound with the gradient pointing out);
  - solve the free block exactly;
  - clip;
  - repeat, 4 rounds.
- The point returned is whichever of FISTA and the polish has the smaller KKT residual, so the polish can never worsen the step.

**Verification** (MEASURED):
- *Real G's* from a stage trial:
  - 536 commands, 1608 error rows, cond(GᵀG + λI) 1.4–4.1e3;
  - the unconstrained step violates the box at 17–32 % of commands.
- *Against exact BVLS* (scipy `lsq_linear`):

  | solver | relative error | KKT residual |
  |---|---|---|
  | FISTA alone | 0.3–0.4 % | ~1e-3 |
  | polished, float64 | ≤2e-13 | ≤8e-14 |
  | polished, float32 (as the stage runs) | 1e-5 to 1e-4 | float32's limit |

- *Targets:* max |u + Δu| = 1.000, with 2–7 % of commands on the bound.
- *Old path:* with `box=None` the step equals the old formula to 1.7e-15.
- *Cost:* 37 ms per trial vs 4 ms unconstrained (one CPU), negligible next to the rollout.

**Not covered** (stated so the claim stays exact):
- *Servo rate limit* (3.2 rad/s):
  - It is a saturation of the servo state, not of the command.
  - f̂ models it, smoothly, so it already enters G through the derivatives.
  - Making it a hard constraint would need linearized state constraints (a general QP). Not done.
- *Steering offset:*
  - The plant clamps command + offset. The offset is unknown (no system ID); tier cars have up to 0.045 rad, 13 % of the lock.
  - The box is the actuator's specification on the command.
  - On a car with an offset, the true bound is shifted by that offset: on one side the step is slightly conservative; on the other it can still ask for up to 13 % past the true lock, which the next trial measures.

## 4. Paper text (drop-in for the step equation in Method; every symbol defined before use)

> The actuators bound the actions: u_k ∈ 𝒰 = {u : u_min ≤ u ≤ u_max}, for example the steering lock and the motor-current limits. The linearization at the measured actions cannot see a bound that is not yet active, so an unconstrained step would plan corrections past it, which the robot cannot apply and on which the policy would then be trained. We therefore take the step on the constrained problem,
>
> $$\Delta \mathbf u^\star = \arg\min_{\Delta \mathbf u:\ \mathbf u + \Delta \mathbf u \in \mathcal U^H} \tfrac12 \|\mathbf e + G \Delta \mathbf u\|^2 + \tfrac{\lambda}{2}\|\Delta \mathbf u\|^2, \qquad u^{\text{opt}}_k = u_k + \beta\, \Delta u^\star_k,$$
>
> a box-constrained least-squares problem (constrained norm-optimal ILC [Mishra 2011]). Without active bounds it reduces to the damped Gauss–Newton step −(GᵀG + λI)⁻¹Gᵀe, and since 𝒰 is convex, every β ∈ (0, 1] keeps the corrected actions feasible. The iteration now stops where no feasible change of the actions reduces the measured error according to the model's derivatives, −Gᵀe ∈ N_{𝒰^H}(𝐮), the first-order optimality condition of the real system's error over the actions the actuators can produce.

This replaces the old stopping sentence ("can only stop where Gᵀe = 0"). The convergence paragraph needs one added clause: the projection is nonexpansive, so the contraction argument holds for the constrained step (INFERRED; state it as a remark, not a theorem).

**Citations to add** (not yet in the bib; verify before use):
- Mishra, Topcu & Tomizuka, "Optimization-based constrained iterative learning control", IEEE TCST 2011.
- Bertsekas, "Projected Newton methods for optimization problems with simple constraints", SIAM J. Control Optim. 1982.
- Kanzow, Yamashita & Fukushima, "Levenberg–Marquardt methods with strong local convergence properties for solving nonlinear equations with convex constraints", JCAM 2004.

## 5. Screen (running on ube since 2026-12-06 02:39)

**Location:**
- directory `~/ilc_ws/src/ilc_f1tenth/ilc2real_box_1206`;
- `sbBOX_queue.sh` → `sbBOX_one.sh`;
- the rule is in the script header, written before launch.

**Arms:** PPO+DR and RMA × seeds 0–2, using the fig-2 SB args exactly, plus `--box 1 1`, out `..._x8box`.

**Scoring:**
- `ladder_eval_runs.py`: combined score, seed 701, 4 starts, 5 laps.
- Compared with the existing no-box `_x8` runs: same args, seeds and scorer.

**Rule:** adopt the box step unless it is worse by more than 5 points of zero-shot (pooled) or has more spin-outs. Also reported: the paired sign test and the at-lock fraction.
