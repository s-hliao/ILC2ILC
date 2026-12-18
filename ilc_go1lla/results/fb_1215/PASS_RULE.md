# Pre-registered pass rule (written 2026-12-15 00:50, before any results)
Case: lightF_s0 (run variant) + 2-book payload sim fricE:0.6,1.8,0.4,0.10 (1.8 kg, 0.4 m left, 0.1 m up).
Stage: full-body nominal G (ilc_go1lla/fullbody.py) + kernel task rows + fall rows ending where tilt first passes 15 deg
(fall weight on that last predictable window); box step, cap 0.03, beta 0.5; 5 iterations x 8 practice goals (= the 40-walk hw budget); seeds 0, 1, 2.
Eval: zero-shot vs policy_it4 on room_c0 (12), room_c36 (36), room_rev_c0 (12) = 60 goals per policy.
PASS (all must hold):
  1. total falls over the 3 courses drop by >= 40 % vs zero-shot for EVERY seed, and the 3-seed total drops by >= 50 %;
  2. no seed has more falls than zero-shot on any single course by more than 1;
  3. goals reached not lower than zero-shot - 1 per course; goals/min not lower than zero-shot by more than 10 %.
Comparison arms (same seeds/evals): the 12-14 stage (SRB G, kernel + old fall rows) = runs/cont/F_lF_rk2_dy04_s* (its it4).
If it fails: no hardware stage; report.

## Result of the registered test (02:20): FAIL. zero-shot 10 falls (c0 2 / c36 5 / rev 3); seeds 10 / 4 / 10 (0 / -60 / 0 %); speed +5..19 % all.
Inspection (scratchpad inspect_goal4.py): every stage net now brakes + reverses at the goal-behind switch (zero-shot keeps spinning the
old way at 1.2 m/s -> fast roll-over); remaining stage falls = SLOW roll toward the payload during the pivot (-13 deg at 0.3 s).

# Test 2, registered 2026-12-15 02:35 BEFORE results: --fall-stab 1 (fall weight on stability rows 3-7 only = "model falls through
tilt / roll"), everything else as test 1, same seeds 0-2, same evals, SAME PASS RULE. If it passes: confirm on seeds 3, 4, 5 with the
same rule (guards against picking a variant on the eval courses); hardware only if both pass.

## Test 2 (02:10): FAIL (zero-shot 11; 9 / 12 / 9). ORACLE-G diagnostic (true payload model): 11 / 8 / 6 -> the model is not the limit.
Diagnostics 02:38 (oracle G): cap 0.1 -> MORE falls; fixed-course REPETITION on room_c0 -> falls 2 -> 1 (it4) -> 0 (it7), speed +14 %.
=> fundamental issue: 40 random-goal walks give ~5 falls, each at a different reversal; no transfer to new reversals in that budget.

# Test 3, registered 2026-12-15 02:45 BEFORE results: classic ILC repetition with the DEPLOYABLE nominal full-body G.
Settings as test 1 (fb, kernel, fall rows, tilt-stop 15, cap 0.03), --fixed-course X, 12 goals x it; courses X = room_c0, room_rev_c0,
room_c36_tail (goals 24-35 of room_c36, start at goal 23). 8 iterations; eval at it4 (60 walks = the hw run) and it7.
PASS (hardware = fixed-course practice): at it4, falls on the PRACTISED course summed over the 3 courses drop >= 50 % vs zero-shot,
no course worse than zero-shot, goals/min not lower by > 10 %; held-out check (reported, not gating): room_c36 head (eval full c36).

## Test 3 (03:00): FAIL on its single-sample rule (practised-course falls 9 -> 8).
## Measurement fix (03:00): every earlier eval = ONE course run per policy (fixed start) -> fall at a goal = one coin flip.
New evaluator scripts/course_eval_multi.py: 10 runs per policy, start jitter +-3 cm / +-3 deg, falls/run mean +- 95 % CI.
Repeated-run room_c0 (results/fb_1215/multi/): zero-shot 1.8-2.0 falls/run; TEST-1 arm seeds 0/1/2 = 0.80/0.90/1.30 (all CIs below
zero-shot), speed +7-10 %; test2 1.1/1.9/1.2; rep 1.4; old SRB stage 2.1/1.2/1.4; oracle 1.8/1.0/1.1.

# Test 4 = CONFIRMATION, registered 2026-12-15 03:40 BEFORE results. Picked test-1 config AFTER seeing the above -> fresh seeds only.
Test-1 config exactly (fb, kernel 1, fall-rows 1, tilt-stop 15, cap 0.03, 5 iters x 8 random goals), seeds 3, 4, 5.
Eval: course_eval_multi.py, 10 jittered runs, room_c0 + room_c36 + room_rev_c0, it4 vs zero-shot.
PASS (the ORIGINAL thresholds, on mean falls per run summed over the 3 courses): every seed drops >= 40 %, the 3-seed mean drops >= 50 %;
no course worse than zero-shot by more than its CI; goals/min not lower by > 10 %. PASS -> hardware runbook; FAIL -> no payload stage.
Reported alongside (not gating): seeds 0-2 with the same evaluator on all 3 courses.

## Test 4 result (finished 04:42, 2026-12-15) -- FAIL
MEASURED, course_eval_multi 10 runs/policy, jitter 3 cm / 3 deg; falls/run mean +- 95 % CI; goals/min (gpm).

| policy | room_c0 | room_c36 | room_rev_c0 | sum | vs zs |
|---|---|---|---|---|---|
| zero-shot (CONF evals) | 2.00+-0.00 | 5.10+-0.20 | 3.00+-0.00 | 10.10 | - |
| FB_s3 (fresh) | 1.60+-0.32 | 5.10+-0.35 | 3.90+-0.35 | 10.60 | +5 % |
| FB_s4 (fresh) | 1.90+-0.20 | 5.60+-0.52 | 4.60+-0.43 | 12.10 | +20 % |
| FB_s5 (fresh) | 1.80+-0.26 | 4.50+-0.60 | 3.60+-0.67 | 9.90 | -2 % |
| 3-seed mean | | | | 10.87 | +8 % |

- Rule: every seed >= 40 % drop -> none; mean >= 50 % -> +8 % (worse). room_rev_c0 worse than zero-shot beyond CI on ALL three
  seeds (new falls at rev goal 5: 0 -> 0.8-1.0, goal 10: 0 -> 0.6). gpm: s3 +7..+15 %; s5 -8 % (c0), -13 % (c36, > 10 % limit), CI 2-4 gpm (unstable).
- Original seeds s0-s2 re-scored on the same three courses with repeated runs (A_room_c0 + REF_*): zero-shot 1.8+5.1+2.9 = 9.8;
  FB_s0 6.4 (-35 %), FB_s1 7.4 (-24 %), FB_s2 8.4 (-14 %) -> those ALSO miss the 40 % bar. The room_c0 -47 % was course-specific.
- VERDICT: FAIL. Per the pre-registered rule: NO hardware payload stage is prepared.

# Test 5 (user 12-15 ~15:45: "make it so that we expect falls to reduce"), registered 15:55 BEFORE results.
Change vs test 1: REVERSAL PRACTICE (--turn 110 180): every practice goal needs a 110-180 deg turn (random sign) vs the previous travel
direction. Reason (MEASURED on the eval course files): every sim/hw fall is at a >= 110 deg turn (c0 goals 4 = 132, 11 = 169; rev; c36 25-33),
random goals put only ~39 % of practice there. Practice courses are random (never the eval courses). Everything else = test-1 config.
Seeds 0-5 (6). Eval: course_eval_multi.py 10 jittered runs, room_c0 (= the hw course) + room_c36 + room_rev_c0, it4 vs zero-shot.
PASS (hardware flies this config): (a) room_c0: 6-seed mean falls/run <= 50 % of zero-shot AND >= 5 of 6 seeds below zero-shot by more
than their CI; (b) c36 + rev summed: 6-seed mean not above zero-shot; (c) goals/min not lower by > 10 % (6-seed mean, each course).
Bar check: the test-1 config over seeds 0-5 on room_c0 = 1.38 vs 1.95 (71 %) -> would FAIL (a).
# Test 5 CANCELLED 16:05 by the user (no reversal-specific practice); no results looked at.

# Test 6 = PROCESS SWEEP (user 12-15 ~17:00: "test everything"; hw evals start ~18:45), registered 16:50 BEFORE results.
Diagnosis (MEASURED, DIAG_* runs): falls are threshold events (same policy+course re-walked: fall count differs 9/20); fall rows act only
on walks that happened to fall (1 seg/iter, step ~0.015); the update does not remove the fall it learned from (10/17 replays fall at the
same goal, oracle G alike); every normal segment takes the full capped step -> policy drifts 0.04 -> 0.09 rms action from base.
Arms (full-body nominal G, kernel rows, cap 0.03, 5 x 8 random goals, seeds 0-2; scripts/stage_goalwalk_fb2.py):
  A  plain: stability rows only (--fall-rows 0, no tilt-stop)
  B  hinge: --hinge 10 (9th row on EVERY walk: sqrt5*sqrt(33.3/W)*max(0, sin tilt - sin 10deg); termination-as-cost), --fall-rows 0
  BF hinge + fall rows + tilt-stop 15
  C  test-1 (fall rows + tilt-stop 15) + --anchor-w 1 (drift control; anchor was OFF since 12-07 by user decision -> flagged)
  D  hinge + anchor-w 1
Already measured (not rerun): test-1 6 seeds; old SRB stage; oracle G.
Eval: course_eval_multi 10 jittered runs, room_c0 (the hw course) + room_rev_c0, it4. Zero-shot reference = the 6 earlier measurements
(c0 1.8-2.0 -> use 1.92 mean; rev 2.9-3.0 -> 2.95), not re-run.
PASS per arm: (a) room_c0 3-seed mean <= 50 % of zero-shot (<= 0.96) AND each seed below 1.92 by more than its CI; (b) rev 3-seed mean
<= 2.95; (c) goals/min 3-seed mean not lower than zero-shot by > 10 % on either course.
Hardware pick: the passing arm with the lowest c0+rev 3-seed mean falls. If NONE passes: fly the arm with the lowest c0+rev 3-seed mean,
and state the measured sim numbers as the expectation (no claim that falls will drop).

# Test 6 wave 2, registered 17:06 AFTER seeing A and BF on room_c0 only (A 1.3/0.9/1.2, BF 1.8/1.2/1.3) -> adaptive choice, flagged.
Arms = A (plain stability rows) + ONE process lever each, seeds 0-2, same eval, SAME pass rule and pick rule:
  E  A + --anchor-w 1      H  A + --age-decay 1.0 (no forgetting)      G  A + --cap 0.015 (half the per-segment step)

# Test 7 = ROOT-CAUSE FIX, registered 17:55 BEFORE results.
Mechanism (MEASURED, scratchpad inspect_fall.py / lateral_stats.py, payload sim, c0 + rev, 3 reps each): EVERY fall of every policy
(zero-shot 15/15, A_s2 14/15, C_s2 11/11, FB_s0 9/10, FB_s4 15/18) has the trunk moving SIDEWAYS at 0.7-1.05 m/s within 0.3 s before the
goal switch that it falls on (median walking |vy| 0.2-0.3); the next goal is on the other side, the robot rolls over in ~0.4 s with feet
slipping 1-3 m/s (mu 0.6 + payload). Stage nets move sideways more (|vy| > 0.5: 13 % -> 19-20 % of the time).
Cause in our process: each goal is a separate segment cut AT the switch -> the arrival state (sideways momentum) is never charged for
what the next goal needs; the tracking rows even reward fast sideways approach. Training reward has no such cut (continuous return).
Fix (--cross 25, scripts/stage_goalwalk_fb3.py + ilc_go1lla/fullbody2.py): every reached segment's objective continues 25 steps
(= max_lag, 0.5 s) into the next goal with the next goal's rows; actions after the switch fixed (du = 0); targets only before the switch.
Arms: XD = D (hinge 10 + anchor 1) + cross 25; XA = A (plain) + cross 25. Seeds 0-2, same eval, same pass rule (test 6), same pick rule
(lowest c0+rev among all test-6/7 arms; D = 4.00 is the current pick).
## Test 6 + 7 result (18:18): NO arm passes. c0 / rev 3-seed mean falls (zs 1.92 / 2.95): A 1.13/3.67, B 1.43/3.77, BF 1.43/3.73,
C 1.30/3.70, D 1.10/2.90, E 1.40/3.37, H 1.23/3.40, G 1.80/3.60, XD 1.37/3.53, XA 1.43/3.07. Cross fix (test 7) did NOT help (XD worse
than D). Pick rule (none passes) -> lowest c0+rev = D (4.00): hw driver STG_D_book2 already running D since 17:45.

# Test 8 = ARRIVAL-RISK ROW, registered 18:55 BEFORE results (user: "investigate further why it doesn't work").
Findings (MEASURED): (1) fall at a switch is ~deterministic given the arrival state: sideways speed AWAY from the new goal's side
(mean last 0.3 s) < 0.3 m/s -> 0 % falls (zs 49 switches, A 48, XA 45); >= 0.6 m/s -> 100 % / 87 % / 88 % (14-16 switches of 66 per
policy). Turn angle does NOT predict (turn <= 110: 38-42 % falls; > 110: 12-16 %). The stage never reduces the number of such arrivals.
(2) tracking rows = 79 % of J and ~80 % of every predicted step (SEGDIAG, XA, 24 segments); stability rows see tilt only, which is
normal before the switch -> no term in the stage objective sees the dangerous state; RL had termination (value) for it.
Fix (scripts/stage_goalwalk_fb4.py, ilc_go1lla/fullbody3.py): --arrive 0.4 2.45: on every REACHED segment, in the last 25 steps before
the switch, a row 2.45*max(0, |body vy| - 0.4). 0.4 = measured safe bound; 2.45 = w_lin 2 * sqrt(33.3/W) (termination horizon, as the
fall weight) * sqrt(0.5 next goal opposite * 0.9 P(fall)). The policy still sees only the current goal.
FLAG: the 0.4 m/s bound comes from the payload sim's fall statistics (the 'real' stand-in) -> on hw it must come from hw falls.
Arms: XV = XA + arrive; AV = A + arrive. Seeds 0-2; same eval + pass rule + pick rule as test 6.
# Test 8b (user 19:05: "propose fixes and run sims on all of them"), registered 19:10 BEFORE any test-8 results:
  AV2 = A + --arrive 0.3 4.9 (earlier + 2x weight);  AL = A + --arrive 0.4 2.45 --max-lag 50 (arrival window + credit 1 s);
  S   = DIAGNOSTIC: --no-track 1 --arrive 0.4 2.45 (stability + arrival rows only: is the tracking push what creates the risk?)
Same seeds/eval/pass rule/pick rule (S is diagnostic: it drops a training-reward term, so not eligible for hardware).
# Test 8c (user 19:12: desired behavior = catch itself, then walk the other way stably), registered 19:18 BEFORE any test-8 results:
  CW = A + --catch 25: on every segment starting at a goal switch, stability rows (3-7) in the first 30 steps x fall weight 2.07.
  CA = CW + --arrive 0.4 2.45 (catch + prevention). Same seeds/eval/pass/pick rules.
# Test 8/8b/8c CANCELLED 19:35 by the user ('this feels like reward hacking'): hand-designed arrival/catch terms dropped; no results looked at.

# Test 9 = FULL TRAINING REWARD (user 19:30: "is there a more principled way" / "stability highly important at every point along the
# path"), registered 19:50 BEFORE results. Finding: the stage rows held only tracking + orientation + vz + wxy; the training reward also
# has foot slip (-0.1), foot clearance (-2.0), pose (+0.5), action rate (-0.01) (torques/energy ~0 weight; termination -1 = fall rows).
# Foot slip is the measured fall precursor (1-3 m/s before every roll). Fix: those terms as rows at their TRAINING scales, every step
# (ilc_go1lla/fullbody4.py, scripts/stage_goalwalk_fb6.py --full-reward 1). Smoke: tracking share of J 79 % -> ~37 %.
Arms (seeds 0-2): FR = full reward (no fall rows); FRF = FR + fall rows + tilt-stop 15; FRX = FR + cross 25.
Same eval, pass rule and pick rule as test 6 (zero-shot refs c0 1.92, rev 2.95).
# Test 9 sweep stopped 20:00 after its stages finished (user: "foot slip is not relevant"); its evals rerun (eval9_1215.sh), reported, not picked.

# Test 10 = TRAINING STABILITY TERMS ONLY (user 20:05: "stability is the most important ... do it in the principled way" -> chose
# "training stability terms only"), registered 20:08 BEFORE results. Rows: orientation (sqrt5 * R02, R12), lin_vel_z (sqrt0.5 * vz),
# ang_vel_xy (sqrt0.05 * wx, wy) = the training reward's stability terms at training scales, every step of every walk; tracking rows
# zeroed (scripts/stage_goalwalk_fb4.py --no-track 1; no arrival row, no fall rows). Arms (seeds 0-2): ST; STX = ST + cross 25.
Same eval (10 jittered runs, room_c0 + room_rev_c0), pass rule and pick rule as test 6.

# Test 11 = TRACKING + STABILITY, fully principled (user 20:20: "it's tracking and stability of the robot, only ... most principled way";
# hw starts ~21:20). Registered 20:22 BEFORE results. XF = the training objective's tracking + stability parts with nothing dropped:
# per-step tracking (exp kernel, IRLS) + orientation + vz + wxy at training scales; termination = fall rows (discount-horizon weight,
# tilt-stop 15); return continuous across goal switches = cross 25. scripts/stage_goalwalk_fb3.py --fall-rows 1 --tilt-stop 15 --cross 25.
Seeds 0-5. Same eval. HARDWARE PICK at ~21:05 among the tracking+stability configs {A, XA, T1 (test-1 = fall rows + tilt-stop), XF}:
lowest c0+rev mean falls/run over ALL seeds measured for that arm (T1: 6 seeds; XF: 6; A, XA: 3); ties (< 0.3) -> fewer added parts.
# Test 10 (ST/STX) STOPPED 20:17: user 20:15 'it's tracking and stability only' (ST drops tracking); no results looked at.
## Test 11 result (20:53): XF 6 seeds c0 1.50 (-22 %), rev 3.13 (+6 %), c0+rev 4.63. Pick table: XA 4.50, XF 4.63, T1 4.67, A 4.80 (all
within noise; tie-break 'fewer parts' -> A at exactly 0.30). USER CHOSE XA (20:55). Hardware = STG_XA_book2.

# Test 12 = CAPTURE-POINT BALANCE ROW merged into stability (user 21:00 approved: "run it as part of the stage and start some training
# runs"). Registered 21:10 BEFORE results. Row per step: sqrt5 * cp_out / 0.28 m, cp_out = distance of the instantaneous capture
# point (CoM + v*sqrt(0.28/9.81)) outside the rectangle of the 4 feet (yaw frame) = an equivalent pendulum lean at the training's
# orientation weight (ilc_go1lla/fullbody5.py cp_out; scripts/stage_goalwalk_fb8.py --cp 1). Literature: RLOC (capture-point stability
# reward), Orsolino IROS 2021 (feasible-region/ICP margin in RL + TO), arXiv 2604.02744 (CoP-to-support-polygon reward).
Arms: CPX = XA (tracking+stability, cross 25) + cp, seeds 0-5; CPA = A (tracking+stability) + cp, seeds 0-2. Same eval.
PASS (vs the arm without cp, same seeds where available): room_c0 mean falls lower than XA's 1.43 / A's 1.13 AND rev not higher than
zero-shot 2.95 AND gpm not lower by > 10 %. (Strong pass = the original bar: c0 <= 0.96.)
Training test (Lambda ~/goalwalk_cp_1215): nominal run variant from scratch WITH the cp reward term (scale -5, cost (cp_out/0.28)^2),
2 seeds, then the light-DR recipe (26.2M ck) -> cpF_s0/s1; payload zero-shot vs lightF_s0/s1 (same recipe without cp), then + stage.
# 21:25 USER: drop the vertical-velocity term (measured: vz + wxy ~3 % of J, ~2 % of the predicted step) from the NEXT round in BOTH stage (stage_goalwalk_fb9.py --no-vz 1) and training (Lambda ~/goalwalk_cpnovz_1215, GOALWALK_NOVZ=1). Running test 12 + cp training keep it (no mid-test change).
# Test 12b (user 21:30: "test with the capture point on nominal model as well"), registered 21:32 BEFORE results: NOMINAL robot (case
# 'nominal', no payload), 10 jittered runs, room_c0 + room_rev_c0. (1) training: cpF_s0/s1 vs lightF_s0/s1 zero-shot; (2) stage:
# CPX s0-5, CPA s0-2 vs XA s0-2 and lightF_s0 zero-shot. PASS = no more falls than the no-cp counterpart beyond its CI, and goals/min
# not lower than the zero-shot's by > 10 %.
# Test 12b CANCELLED 21:35 (user meant SRBD model + capture point, not the nominal robot); nothing ran.
# Test 13 (user 21:35: capture point "with srbd"), registered 21:40 BEFORE results: the stage's model = SRBD (ilc_go1lla/srb2.py, the
# 12-14 SRB G) with the capture-point row (CoM = trunk + R com_b, feet = the model's 4 feet). Rows: kernel tracking + stability, vz
# DROPPED (user 21:25), no cross (SRB has one goal per segment), no fall rows. Arms (seeds 0-2): SA = SRB without cp; SCP = SRB + cp.
# Same eval (room_c0 + rev, 10 runs) and pass rule as test 12 (vs SA, and vs the full-body CPA).
# Test 13 (SRBD + cp) DROPPED 21:45 by the user ('drop this line for now'); stopped before any iteration finished.
# Test 14 (user 21:50: "continue with the srbd, and implement all the changes ... with XA and the cross objective"), registered 21:55
# BEFORE results. Model = SRBD (srb2.py); rows = kernel tracking + stability (vz dropped), cross 25 via per-step goals in the policy
# observation and rows (scripts/stage_goalwalk_fb10.py); no fall rows. Arms (seeds 0-2): SXA = SRBD + XA settings; SXCP = SXA + cp.
# Same eval and pass rule as test 12 (compare SXCP vs SXA, and vs full-body CPX).
