# Failure inspection, 2026-12-07 (sim; anchor 0 unless stated; MEASURED unless tagged INFERRED)

Videos (diagram-based, left = before the stage, right = after, same robot / goal / start):
- car: `src/ilc_f1tenth/ilc2real_fix_1204/runs/inspect1207/videos/` car_fail_figfast.mp4, car_success_square2fast.mp4,
  car_success_oval_heldout.mp4, car_noop_distilc_base.mp4
- quadruped: `src/ilc_go1lla/runs/inspect1207/videos/` quad_fail_nom_soft.mp4, quad_success_ck026_soft.mp4

Scripts: car `inspect_car_1207.py`, `diagram_car_1207.py`, ube `gn_dump_1207.sh`; quad `scripts/inspect_quad_falls_1207.py`,
`scripts/quad_fall_tests_1207.py`, `scripts/diagram_walk_1207.py`.

## 1. Car, held-out tracks get worse with anchor 0 (+5..+8 %, spin-outs 5 -> 33 / 1728 for PPO+DR)
- Where: almost all of it is ONE track, figfast (spins 5 -> 34, lateral error 14 -> 21 cm). Peanut and oval IMPROVE with anchor 0
  (oval 1.26 -> 0.89, -30 %); stadT is bad before the stage already (30 cm lateral error).
- What: every figfast spin is at 79-83 % of the lap, the tight corner (curvature -1.1..-1.3 1/m locally, -2.0 min). After the stage the car
  reaches it at 2.1-2.75 m/s vs the plan's 1.8-1.9 (before: on plan), sideslip 56-65 deg (before 27-40), although it brakes harder
  (throttle -0.43..-0.48 vs -0.3). Fails: tier-B low-grip / stiff-tire / light cars. Anchored runs spin at the same corner, fewer times.
- Cause: practising square2fast raises pace everywhere (practised 0.934 -> 0.967, oval 0.905 -> 0.940, figfast 0.947 -> 0.956); figfast's
  tight corner has no grip margin for it. The anchor (whose plans INCLUDE figfast) limits this; without it nothing protects figfast.
- Same mechanism is the success elsewhere: the car's gains are pace, lateral error grows (practised 1.8 -> 3.3 cm on the median car).

## 2. Car, DistILC base networks: the stage does nothing (practised +1.5 / -0.4 %, anchor 0 or 20)
- GN dump (ube, one iteration, 4 cars): G column norm median 1.4e3, max 4.0e6 (PPO+DR: 0.7-0.9, max 3.7); damping lam 5e9 (PPO+DR 0.1);
  step |d| ~ 1e-8 (PPO+DR 0.28); predicted J change -1.5..-2.4 % (PPO+DR -54..-63 %). Weights move 0.1-0.3 % in 8 refits.
- The networks: feedback slope |d pi / d state| median 8.0-8.4, max 12.5 (PPO+DR 2.2); steering past the limit 13-24 % of samples.
- INFERRED: G linearizes the closed loop with the network's unclipped slope; with high-gain feedback that the real (clipped) actuator never
  applies, the linear model diverges over the horizon -> huge G -> damping kills the step. Candidate fix (method change, needs approval):
  zero K's rows where the command is past the limit when building G (the clipped actuator has no feedback there).

## 3. Quadruped, nominal walker falls more after the stage on foam (soft 12-14 -> 52-54 / 144, mid 27-28 -> 40-50)
- When: from the FIRST refit (practice walks 0/8 falls at it 0, 1-3/8 after). All falls are tilt > 45 deg, mostly ROLL (sideways).
- Not a posture change: mean joint commands, trunk height (28 cm) and stance width (20 cm) barely change, and change as much for cheap DR
  (never falls). Speed barely changes (first second 0.45 -> 0.46 m/s).
- Not weaker balance feedback: the slopes w.r.t. roll / roll rate GROW (x1.2-1.7 nominal, x1.7-2.3 cheap DR).
- Margin test (48 walks, zero-shot + a smooth random action change with the per-motor RMS of the first refit's change, 3 seeds):
  soft: clean 4, stage 11, random 11 / 8 / 12 -> the nominal walker has NO margin on soft foam, any change that size tips it;
  mid: clean 9, stage 14, random 10 / 9 / 9 -> here the stage is worse than random;  cheap DR soft: 0 / 0 / 0, 0 / 0 / 0.
- Nothing in the walker stage's objective (progress rows) or refit (no slope term; per-refit slope change 33-67 % for nominal) protects balance.
  Candidate fixes (method changes, need approval): roll / pitch (tilt) rows in the walker objective, as the jumps' fall rows; the car's
  --slope-w term in stage_goalwalk. Or claim the quadruped stage only on top of a DR / RMA network (no falls there).

## 4. Quadruped success, what it looks like per walk (cheap DR, soft foam)
- Arrivals 29 -> 44 / 48, falls 0 -> 0, median arrival 2.26 -> 1.66 s; but per walk the visible change is modest: 0.2 s sooner to 30 cm
  (1.49 -> 1.36 s) and forward walks end 18 cm short instead of 24 cm (the base walker settles ~20 cm from every goal, so "arrived" is a
  threshold effect). The -45 % progress error is lag behind the reference schedule.

## Corrections and follow-ups (2026-12-08)
- WRONG above (sec 3): the walker objective DOES have roll / pitch rows (goalstage.row_fn_for 'time' and 'progress': roll, pitch / ATT_SCALE
  0.1 rad, absolute). What it lacks: a fallen walk's rows stop FALL_MARGIN (0.2 s) + a window before the fall, so the steepest tilt is never
  in the GN step, and tilt weighs the same as 5 cm of lateral error.
- User 12-08 approved "tilt rows" + "increase speed": scripts/stage_goalwalk_tilt.py (--fall-rows 1, --tilt-w, --tilt-clip, --ref-speed);
  runs runs/qhyp/nom_mid_ft{1,3,3v13}_s{0,1} (launch_tilt_1208.sh), nominal walker on realistic grade mid (9/24 zero-shot falls).
- User 12-08 rejected the fitted foamE result (RMA 18 -> 0 falls) as sim artefact; realistic grades only.
- Car square2fast / oval gains are pace only (+3-5 %; lateral error 2.1 -> 3.0 cm); hard-track screen runs/screen1208 (ilc2real_fix_1204),
  stage on 8 hard tracks on ube (ilc2real_box_1206 runs/camp/hard_*).

## Follow-ups 2026-12-08 morning (sim, MEASURED)
- Car crash-lap bug: a crashed lap's GN step was NaN everywhere (padded spun-out samples -> inf impulse responses x 0 mask), so crashing
  cars never updated (ube hard_orca43: loss NaN, Jp 0 every it). Fix behind env F1T_GN_MASKPROP=1 (ilc_core.py, ube + Lambda; backups
  ilc_core.py.bak_pre_maskprop_1208): zero Acl, B, C outside the valid window. Check (runs/gndump1208{0,1}, ube): clean car step identical
  (max diff 0.0); crash car finite but |step| 5e-5 (clean car 0.09): the "valid" window runs until the spin rule fires (~sample 227) while
  the car slides sideways (~80 deg sideslip, low yaw rate) from ~sample 85 -> G 4e4 there, damping 4e6 kills the step.
  Lambda launch_hardfix_1208.sh: hfM (fix) vs hfMS (fix + existing --slip-max 35, user OK to test 10-31) on orca43, figfast_x120,
  fig8R100_x120, ethzmobil43; baseline = ube hard_* (fix off). Early: hfMS gives the crash cars real targets (loss 0.04-0.09), hfM ~1e-5.
- Lambda new tracks (3 seeds, PPO+DR / RMA, it 0 -> 8): fig8R165 median lateral error 8-11 -> 3-4 cm, 0 fails before and after;
  ethzmobil43_a33 4.3-5.5 -> 2.7-4.2 cm.
- Quad nominal walker, mid grade, refit tuning (runs/qhyp/launch_tune_1208.sh; falls / 48 held-out, zero-shot 9-11):
  fit-steps 200: it9 20, 28; lr 3e-5: 18, 30; rollback 1.3: 8, 9 (progress error only 1.8 -> 1.5); both: 10, 10.
- Practised case (scripts/stage_goalwalk_pb.py --practice-bearings, launch_pb_1208.sh): practise the 9 bearings that fall in all 28
  zero-shot reevals. Practised 9/9 -> 2-6/9 falls at it9; held-out 0/39 -> 4-23/39. Practice falls per it oscillate (s1: 9 4 3 3 6 2 6 5 6 1)
  although ONE GN step on the zero-shot walk prevents 8/8 falls (diag_tilt_pred_1208.log): the refitted network does not reproduce the
  step. INFERRED: refit slope drift (17-98 % per refit) on a walker with no balance margin; candidate = car's --slope-w (needs approval).
- Hard-track results (PPO+DR s0, 144 practised laps = 36 cars x 4 starts, it 0 -> 8; fails / median lateral error):
  baseline (fix off, ube hard_*): figfast_x120 81 -> 67, orca43 56 -> 63, ethzmobil43 12 -> 12 (14.8 -> 6.5 cm), fig8R100_x120 7 -> 1.
  hfM (fix only, Lambda): figfast_x120 81 -> 83, orca43 56 -> 59, ethz 12 -> 11 (14.8 -> 6.1 cm), fig8R100_x120 7 -> 1.
  hfMS (fix + --slip-max 35): figfast_x120 81 -> 22 (16 at it4; 26 of 36 cars crash -> clean by it 1-2; lateral 32.6 -> 24.9 cm, pace
  0.87 -> 0.83), orca43 56 -> 105, ethz 12 -> 20 (lateral unchanged 14.8 -> 14.4), fig8R100_x120 7 -> 8.
  orca43: clean cars alternate crash / clean every it with identical lateral error (crash-rollback reverts each update); every clean car
  sits at ~30 cm.
- Plan feasibility (plans_nom06; kinematic limit tan(0.34)/0.33 = 1.07 1/m; current limit 50 A): |kappa| p95 orca43 1.17, figfast 1.64,
  stadT 1.82, ethzmobil43 0.79; all hard plans command steering at the 0.34 rad limit; the _x120 plans command 60 A (figfast_x120),
  55.8 A (fig8R100_x120) > 50 A: time-scaled plans violate the current limit. => orca43 / figfast-family / stadT have no steering
  margin (actuation precondition), x1xx plans are infeasible in current.
- ethzmobil43 crashes (ube hard_ethzmobil43_freePPON_s0, fix off; re-flown runs/inspect1208/ethz, 12/144 at it 0 and it 8, reproduced
  exactly; videos runs/inspect1208/ethz/videos/): only 3 cars, all 4 starts each: tierb_mu_lo, tierc_sense_latency2, tierc_sense_mocapbad.
  10 / 12 spin at the left-hand exit (curvature 0.77 1/m, inside the steering limit) at 43 % / 81 % of the lap: the network brakes hard
  (throttle command past the limit, -1.1) while still turning at ~4 m/s; the rear lets go (slip 13 -> 80 deg in 0.4 s), countersteer
  saturates late. The clean high-grip car brakes the same way there and recovers (slip peaks ~38 deg). Bad mocap also "spins" on the
  straight at 93 %: steering command weave -1.7..+2.9 at 5.5 m/s, slip only 5-12 deg, the yaw-rate rule fires.
  tierb_mu_lo's laps are bit-identical it 0 vs 8 (no update: crash-lap NaN bug); latency2 / mocapbad change slightly, still spin.
  (Earlier "enters at 1.3-1.5x plan speed" was wrong: that is the last 1 s, i.e. the spin itself; speed matches the plan at entry.)
  Open: after the spin starts |v| rises 2.2 -> 4.1 m/s in 1 s with throttle negative -- not checked, possibly a sim spin artefact.
- ethzmobil43_x105 (ube, PPO+DR s0, 144 practised laps, it 0 -> 4 -> 8): no fix 55 -> 31 -> 30 fails, lateral 21.9 -> 13.9 cm;
  fix only 55 -> 31 -> 33, 13.9 cm; fix + slip cut 55 -> 53 -> 67, 21.1 cm. (Plan commands 52.5 A, 5 % over the 50 A limit.)
  figfastM: fix only 12 -> 12 (11.8 -> 7.6 cm); fix + slip cut 12 -> 3 -> 10.

## 2026-12-08 afternoon: the car "spin-outs" were a car-model bug (sim, MEASURED)
- The 12-08 ethz videos drew the MEASURED state (inspect_car_1207.py saved o['x']); fixed in inspect_car_1208*.py (saves x_true) and
  diagram_car_1208.py. The earlier "WRONG? speed rises during the spin" was the clue.
- Bug (mb_fiala.py, inherited from the gym MB model): the kinematic low-speed branch switched on |vx| < 0.5 m/s (BODY-FORWARD speed).
  In a sideways slide (vx -> 0.5, |vy| 4 m/s) all tire forces went to 0 and f[10] kept -r vx: |vy| grew ~2-3 m/s^2 forever (no-end
  re-fly: 27-74 m/s, sideslip 89 deg, vx pinned at exactly 0.50). That is what the spin rule (yaw rate > 3x mu g / |v|) caught.
  Also: backward-rolling wheels got slip signs that push ALONG the slide; the kinematic branch had no drive (a slow car froze at its speed).
- Fix behind env F1T_MB_SLIDEFIX=1 (mb_car.car_config -> fiala[4]; backups *.bak_pre_slidefix_1208 on matcha, Lambda, ube): switch on
  |v|; backward wheels get correct slips; kinematic branch rolls with the wheels, no sideways slide. Normal driving bit-identical flag
  on vs off (6 runs, 2 laps). NUMBA TRAP: mb_car's cached _deriv does not recompile when only mb_fiala.py changes -> delete
  __pycache__/mb_car.*.nb[ic] after any mb_fiala edit.
- ethzmobil43 zero-shot + it8 (PPO+DR s0, 144 laps each), fixed model, NO run end: the 8 low-grip / 2x-latency "spin-outs" slide to
  74-82 deg sideslip and recover (never past 90 deg, 1.41-1.79 laps vs 1.62-2.20 for the other cars). Old spin rule on the fixed model:
  silent for them; still fires 4x per it on bad mocap, always at 6-9 deg sideslip during a steering weave (FALSE). Real failures: bad mocap
  it0 start 2 and it8 start 3 leave the track (8-9 m/s), slide past 90 deg and brake to a stop off-track.
- "Walls": the stage/eval sim had no wall stop (SPIN_RHO > 0 replaces it; the 0.5 m envelope only counts deviation time); the run ends
  were the spin rule. PPO+DR base training (sim_jax) DOES end/freeze episodes at |e_y| > F1T_SAFETY_EY (0.5 m) -- not changed yet.
- Videos: runs/inspect1208/videos_fix/ethz_old_vs_fixed_{lowgrip_latency,badmocap}.mp4.
- Re-run (Lambda launch_nf_1208.sh / camp_nf.sh: F1T_MB_SLIDEFIX=1 F1T_NO_CRASH=1 F1T_SPIN_RHO=0): 8 hard tracks, PPO+DR s0, 8 its.
  ALL earlier car crash counts (hard tracks, figfast held-out spins, hfM / hfMS) are contaminated by the bug.

## 2026-12-08 evening: training investigation (car, sim, MEASURED)
- Training sim (sim_jax / car_model nominal single-track): no energy injection (slides and spins lose speed; car_model uses arctan2 with a
  smoothed vx). It DOES reverse under negative current (the multi-body "real" cars clip wheel speed >= 0: cannot reverse).
- Training ends a lane at |e_y| > F1T_SAFETY_EY, |e_psi| > 1.2 rad or vx < 0.3 m/s. New switch F1T_TRAIN_NO_END=1 (sim_jax.py; backup
  sim_jax.py.bak_pre_noend_1208): only a non-finite state ends a lane. train_noend_1208.sh (matcha): freePPONnoend_s0-2, rmaNnoend_s0-2,
  control freePPONwall05_s0 (same code, 0.5 m wall).
- The deployed nets (freePPON / rmaN, 10-31) are NOT reproduced by their recorded recipe: at PPO it 20 the deployed log has e_y 0.21 m, fail
  5.9 %; the 11-24 replication and today's control both 0.076 m, 0.1-0.5 % (training env of 10-31 unrecorded).
- Zero-shot, fixed model, no run end (eval_zs_1208.py, runs/zs1208/*.json; 36 cars x 4 starts, 2 laps): median lateral error / laps
  leaving 0.5 m. PPO+DR: wall05 vs no-end (3 seeds) vs deployed: ethz 12.8 cm 17 | 12.9-13.8 cm 11-21 | 14.9-15.5 cm 20-39; ethz_x105
  18.9 cm 118 | 18.5-19.1 cm 59-116 | 19.5-22.9 cm 113-128; orca43 30 cm 140 | 26-36 cm 142-144 | 27-34 cm 144; stadT ~29-31 cm, 83-104
  for all. RMA deployed is the best on ethz_x105 (10.5-14.5 cm, 14-18) and orca (20-22 cm); RMA no-end 19-22 cm, 81-129 there.
  => removing the training run end changes little (within seed spread); orca43 / stadT are bad for every net (plans at the steering limit).

## 2026-12-08 17:11: hard tracks on the FIXED car model, no run end (Lambda runs/camp/nf_*, PPO+DR s0, anchor 0, 144 practised laps
## = 36 cars x 4 starts, it 0 -> 8; median / p90 lateral error, laps leaving 0.5 m; MEASURED, /tmp/nf_score.py)
- ethzmobil43_x105 (plan 52.5 A, 5 % over the current limit): 22.2 / 36.0 cm, 121 off -> 14.7 / 25.7 cm, 37 off (pace 0.956 -> 0.935).
- ethzmobil43 (feasible): 14.9 / 23.8 cm, 20 off -> 6.6 / 22.4 cm, 16 off.   figfastM: 12.1 -> 8.1 cm (p90 17.1 -> 12.6), 0 off.
- figfast_x120 (60 A, infeasible): 32.6 cm, 144 off -> 23.7 cm, 53 off.   ethzmobil43_x110: 34.4 cm, 140 off -> 23.1 cm, 95 off.
- no gain: orca43 32.6 -> 30.0 cm (140-144 off), fig8R100_x120 21.4 -> 22.9 cm, stadT 26.7 -> 24.5 cm with pace 0.947 -> 0.879 (worse score).
- Lambda baseline log names: lambda_camp_fx.sh logs under the old names; 12-06 lotf square2fast logs overwritten, others backed up in
  ilc2real/logs/camp/pre_fx_1208/ (results dirs untouched).

## 2026-12-13: fixed-model (F1T_MB_SLIDEFIX=1, F1T_SIM_NOEND=1) anchor-0 queue scored (ube ilc2real_box_1206/runs/camp/fx*; MEASURED,
## scratchpad score_fx.py; square2fast practised, it 0 -> 8, 3 seeds, 36 cars x 4 starts; held-out = peanut/oval165_a40/stadT/figfast)
- practised: PPO+DR -32.7 % (102/6 better/worse; it16 -33.7 %), RMA -26.6 % (99/9), H3 BC-PPO -15.5 %, H3 it100 -19.6 %, H3 it200 -26.8 %,
  DistILC base +1.5 % / DR base -0.4 % (GN step still inert on those nets). = the pre-fix numbers within ~1 pt: square2fast never slid.
- held-out after the stage: PPO+DR +4.6 % (e_y 13.0 -> 16.0 cm), RMA +12.6 % (12.5 -> 17.1 cm; 165/267), H3 +4..+9 %. The 12-07 flag
  (practising square2fast makes held-out tracks worse) SURVIVES the model fix. Not inspected yet.
- Lambda baselines fx{ppo,gps,lotf,fadaNP,fadaNR}_{square2fast,fig8R165,ethzmobil43}_s0-2 finished, not scored yet.

## 2026-12-13 quad course protocol (sim, MEASURED; scripts/course_eval.py, courses/foam_c0.json, results/course_1213/)
- Fitted foam (foamE:0.1,0.05,2.0, = hw nominal falls): A3 zs 12/12, 0 falls; ck026 zs 11/12, 4 falls -> constrained-step stage it4
  (runs/gstage/ck026box_prog_s0-3) falls 17/12/7/12, reached 9/9/11/8: stage ADDS falls on hard foam (all 4 seeds).
- Realistic mid: no falls anywhere; ck026 first-walk 6 -> 9/10/5; A3 12 -> 12/10/8. Payload no-DR: zs 3/12 reached (0 first walk,
  28 short, 2 falls) -> 10/11/8 reached, 9/8/5 first walk, 1 fall each = the clear bad->good quad case.
