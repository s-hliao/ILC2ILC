# ILC-ability of the offset payload and the fore/aft pendulum: results, 2026-12-19

All numbers MEASURED, fair scores only (course_eval_multi / pend_eval: 10 jittered runs per course). Pass rules: PASS_RULE.md
(C1-C4 pre-registered 12-18; the C5 addenda written before any C5 result). "Real robot" = the sim stand-in:
- payload: fricE:0.6,1.8,0.4,0.10 (1.8 kg, 0.4 m left, 0.10 m up; friction = training 0.6, so the nominal-model mismatch is the payload only);
- pendulum: the trained pole, encoder zero +2 deg (the network sees theta + 2 deg; the stage measures the true angle).

## 1. Paper's step (time-indexed box-GN, XA settings, cap 0.03)

| task | C1 gap | C3 true G, repeated course | C4 nominal G, repeated course | C5 random goals -> held-out |
|---|---|---|---|---|
| payload 1.8 kg | yes (falls 1.8 / 2.9 vs 0 / 0) | PASS c0 2.0 -> 0.7, rev 2.9 -> 1.1 (it5) | FAIL best -12..-40 %, regresses by it7 (smooth / lag 50 / 14 it / trust: no fix) | FAIL: c0 1.83 -> 1.67, rev 2.93 -> 3.43 (it4, 3 seeds) |
| payload 1.4 kg | yes (1.0 / 2.4) | PASS c0 1.0 -> 0.3, rev 2.3 -> 0.8 | FAIL best -40 %, regresses by it7 | - |
| pendulum enc +2 | yes (stop hits 50.5 vs 9.2, gpm 15.9 vs 30.6) | (model exact: C3 = C4) | stop hits 46.5 -> 23-30, pole rms unchanged 4.2 deg, robot falls 0.1 -> 0.5-0.9 | FAIL: stop hits -47 %, pole rms 4.31 -> 4.23, robot falls 0.03 -> 0.57 (r8) |

## 2. Why (pendulum diagnostics, one deterministic walk per course)
- diagnostics/diag_1218/pend_step_decomp.py: the ideal correction du* = pi(true angle) - pi(seen angle), REFIT into the network, removes
  the fault (stop hits 50-71 -> 8-11, pole rms 2.0 deg). Its open-loop (time-indexed) replay makes the walk WORSE (J 0.20 -> 0.55) and
  the linear model agrees. The stage's step has cos 0.12-0.20 with du*. -> the fix is a state-feedback change; a time-indexed step
  cannot represent it once the gait phase drifts.
- pend_qfilter.py: a low-pass (Q-filter) basis does not help: du* projected on 5-step bases loses the fix (refit stop hits 18 -> 46).
- pend_ntk.py: the same GN problem solved over the NETWORK PARAMETERS (first order through the policy at the measured observations):
  cos(du, du*) 0.63-0.65 on room_c0, refit stop hits 47 -> 27-32.

## 3. Function-space step (EXPLORATORY, not the paper's step; needs the user's approval)
ilc_go1lla/ntkstep.py: du_k = dpi/dtheta(o_k) dtheta, min ||r + G du||^2 + lam ||dtheta||^2 (lam = delta tr(JJ')/rows), one solve over
all segments of the iteration, du scaled to rms <= cap (0.03), then the SAME targets a + du and refit. Same G (nominal full-body),
same rows, same cap / beta / refit as the paper's step. Wall time per iteration about the same. Stages: diagnostics/diag_1218/stage_ntk.py
(payload), stage_pendulum_ntk.py (pendulum); --step box in those files = the paper's step (the comparison arms).

| task | C4 nominal G, repeated course | C5 random goals -> held-out (pre-registered rule) |
|---|---|---|
| payload 1.8 kg (delta 1) | c0 1.8 -> 0.0, rev 2.7 -> 0.2 falls (it7); gpm 26.6 -> 36.5 / 24.6 -> 38.2 | **PASS** at it4: c0 1.67 -> 0.07 (-96 %), rev 2.97 -> 1.33 (-55 %), gpm 26.7 -> 34.8 / 25.0 -> 35.2; it7: 0.00 / 0.63 (all 3 seeds agree) |
| payload 1.4 kg (delta 1) | c0 1.1 -> 0.0, rev 2.7 -> 0.4 | - |
| pendulum enc +2 (delta 0.1) | stop hits 50.5 -> 20.0 / 12.8 (practised c0 / rev), pole rms 4.3 -> 3.2 / 2.8, gpm 15.9 -> 28.4 / 25.2, robot falls 0.05 -> 0.25 / 0.35 | **PASS** at r8 (3 seeds): stop hits 50.6 -> 21.4 (-58 %), pole rms 4.30 -> 3.08 deg, gpm 16.2 -> 25.9, robot falls 0.03 -> 0.18 (rule <= +0.2) |
| pendulum (delta 1.0) | slower: stop hits -46 % / -53 % at r12 | - |

Costs / caveats (measured):
- payload networks adapted with the payload, run WITHOUT it (nominal robot, it7, 3 seeds): c0 0 falls (zs 0), rev 0.2-0.3 (zs 0); gpm equal or higher.
- pendulum robot falls rise slightly with both steps (function-space 0.03 -> 0.18 at r8, 0.25 at r12; box 0.57 / 0.62); pole stop hits
  stay above the no-offset network (9.2).
- delta (the function-space regularizer) differs between the tasks (payload 1, pendulum 0.1); not tuned beyond {0.05, 0.1, 1, 10}.

Result files: evalntk_*.json, evalc5_*.json, evalc5nominal_*.json, peval_PN_*.json/log, peval_PC5_*.json/log, evalmild_*.json,
evalnom_*.json, gapscreen/, pend_step_decomp_*.json/log, pend_qfilter_*.json/log, pend_ntk_*.json/log.
Runs: runs/ilcability_1218/{NTK_*, C5_*, PN_* (Lambda), PC5_*, MILD_*, NOM_*}.
