# Is the task ILC-able? Pre-registered 2026-12-18 (before any result of these runs)

A task (network + nominal sim) and its "real" robot (perturbation) is ILC-able for DistILC if ALL hold:

| # | Criterion | Test | Pass |
|---|---|---|---|
| C1 | there is a gap to fix | zero-shot on the real robot vs on the nominal robot (course_eval_multi, 10 jittered runs, room_c0 + room_rev_c0) | real worse: falls/run or goals/min CI separated |
| C2 | a bounded fix exists | model-free search (CEM) for an action change on measured failing trials (diagnostics/diag_1218/preventable.py) | failures prevented at a bound <= 0.1 rms, starting >= 0.6 s ahead, in >= half the trials |
| C3 | classic ILC converges with the TRUE model | the stage on ONE fixed course repeated every iteration (--fixed-course), G from the true robot (--oracle-G 1), 8 iterations | falls on that course reduced by >= 50 % from iteration 0 to the best of iterations 5-7, on both courses |
| C4 | ... and with the NOMINAL model | as C3 with the nominal G | same as C3 |
| C5 | it generalizes | the deployed stage (random goals) on the held-out course | already measured (fb_1215): falls not reduced |

Reading: C2 fails -> no bounded fix exists (the task/actuation is the limit). C2 passes, C3 fails -> the GN step cannot find the fix
even with the exact model (nonsmooth / unpredictable response). C3 passes, C4 fails -> model mismatch. C4 passes, C5 fails ->
repetition works, generalization across goals does not.

Caps: each of C3/C4 at the stage cap 0.03 AND at 0.1 (C2 showed 0.03 is binding). Everything else = the XA settings
(--cross 25 --kernel 1 --model fb --fall-rows 0).

## Addendum 2026-12-19 ~05:05 (written BEFORE any C5 result of the function-space step)
Exploratory step (not the paper's): ilc_go1lla/ntkstep.py, the GN step in the network's function space (diagnostics/diag_1218/stage_ntk.py,
stage_pendulum_ntk.py). Its repeated-course C4 (nominal G) results are reported as measured (evalntk_*.json, peval_PN_*.json).
C5 (payload, fricE:0.6,1.8,0.4,0.10, nominal G): random-goal practice (8 goals per iteration, room, XA settings, cap 0.03), seeds 0/1/2,
the SAME runs with --step box (the paper's step) as the comparison. Eval = course_eval_multi on the HELD-OUT courses room_c0 and
room_rev_c0 (never practised), 10 jittered runs each, at it4 (5 iterations = the 40-walk hardware budget) and it7.
PASS: at it4, falls/run (mean over the 3 seeds) reduced >= 50 % vs zero-shot on EACH held-out course, goals/min not lower.
Fair-scoring note: C3/C4 above were first judged from single deterministic realizations; all verdicts now use the 10-run fair scores.

## Addendum 2026-12-19 ~05:35: PENDULUM (encoder zero +2 deg), written before any pendulum C5 result
Repeated-course result (function-space step, nominal = exact model here), pend_eval 10 jittered runs x 2 courses: stop hits/run
50.5 -> 20.0 / 12.8 (delta 0.1; practised c0 / rev), pole rms 4.3 -> 3.2 / 2.8 deg, goals/min 15.9 -> 28.4 / 25.2, BUT robot
falls/run 0.05 -> 0.25 / 0.35. The time-indexed step (PL_*, cap 0.03, 12 it): stop hits 46.5 -> 23-30, pole rms unchanged, falls 0.5-0.9.
Pendulum C5: random-goal practice (8 goals / iteration, 12 iterations), seeds 0/1/2, --ntk-delta 0.1, vs the same with --step box;
eval pend_eval (held-out room_c0 + room_rev_c0, never practised) at r8 (policy_it7) and r12.
PASS (at r8, mean over seeds): stop hits/run reduced >= 50 % vs zero-shot, pole rms lower, goals/min not lower, robot falls/run
<= zero-shot + 0.2.
