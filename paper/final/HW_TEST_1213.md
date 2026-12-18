# Hardware test 2026-12-13 — runbook

**Tests (user 12-13), all with the constrained-actuation step:**

| # | robot | network | case | file on the workstation |
|---|---|---|---|---|
| Q1 | Go1 | light DR (cheap DR, ck026 = A3 at 26M steps) | real foam | `policies/goal_ck026_lightdr.npz` (md5 568b3484) |
| Q2 | Go1 | heavy DR (full DR, A3, 616M) | real foam | `policies/goal_A3_ax_A3_motors.npz` (md5 dc4c6ec9) |
| Q3 | Go1 | no DR (nominal vel2_s0) | 2.27 kg offset payload, floor | `policies/goal_vel2_s0.npz` (md5 481b9a7d) |
| Q4 | Go1 | heavy DR (A3) | 2.27 kg offset payload, floor | `policies/goal_A3_ax_A3_motors.npz` |
| C1 | car | PPO+DR (`freePPON_s0`) | rubber, mocap square x1.35 | as on 11-22/23 |
| C2 | car | RMA (`rmaN_s0`) | plastic, drift figure-8 R1.25 f105 | as on 11-23 |

---------------------------------------------------------------------------------------------------------------------------------
## Quadruped

### Protocol: the COURSE (user 12-13)
- **Course:** a fixed list of goals, walked in order; each walk starts where the last one ended.
- **On a fall** (tilt > 45°, trunk 12 cm low) or on leaving the area:
  - the robot damps and the prompt asks you to **reset** it: put it on its feet where it stopped, inside the area;
  - **ENTER** stands it up and it walks to the **same goal** again;
  - `k` ENTER skips that goal, and `d` ENTER stops the course.
- **Otherwise it continues** until every goal is reached.
- **Retries:** a goal gets at most 3 walks (falls included), then it is MISSED and the course continues. The sim uses the same rule.
- **Files:**
  - the node is `~/go1_walk/hw/walker_node_course.py`, a copy of `walker_node_goal.py`, which is unchanged;
  - the courses are in `~/go1_walk/hw/courses/`.
  - The course logic was stub-tested (fall → reset → same goal, 3 short walks → missed, skip, resume).
  - The ROS side is the unchanged walker node code.

### Before anything
1. **CONFIRM THE FOAM AREA.**
   - The foam course `courses/foam_c0.json` uses my ASSUMED foam square: x −2.19…0.69, y −1.65…1.15 (the square2fast footprint). Leaving it aborts the walk.
   - If the mat is elsewhere, measure its trunk-reachable corners in mocap and regenerate the course on matcha:
     `~/venvs/pg0/bin/python scripts/make_course.py --bounds XLO XHI YLO YHI --goals 12 --seed 0 --name foam_square_c0 --out courses/foam_c0.json`
     then copy it to the workstation.
   - Also tell me, so the stage drivers use the same `--bounds`.
2. **Payload:**
   - Weigh the payload with its mount, and measure its side offset and height above the trunk.
   - The sim assumes 2.27 kg, 10 cm right, 8 cm up.
   - Mount it on the RIGHT, as in sim.
3. **Bring-up** (as on 11-24):
   ```bash
   source ~/go1_runs/quad_env_1102.sh robot      # every terminal
   # T1 ros2 launch ilc_quad natnet_go1.launch.py | T2 SPLIT_ROS=true bash ~/go1_runs/pi_bringup.sh | T3 BRIDGE=static bash ~/go1_runs/go1_link.sh
   bash ~/go1_walk/hw/calib_walker_1124.sh         # prints the measured body yaw = <fit>
   cd ~/go1_walk/hw
   ```

### Per test: zero-shot course → stage (5 iterations × 8 practice goals) → final course
**Zero-shot course** (12 goals; `foam_c0.json` for Q1/Q2, `room_c0.json` for Q3/Q4):
```bash
python3 walker_node_course.py course ~/go1_walk/q1213/Q1_zs --policy policies/goal_ck026_lightdr.npz --course courses/foam_c0.json --mocap-body-yaw-deg <fit>
# keys: s (stand up), then c (course). Start the robot at the course start: foam (-0.75, -0.25), room (-0.24, -0.03), facing +x.
```

**Stage.**
- **Who runs what:**
  - matcha runs the driver;
  - the workstation flies each iteration's practice course.
  - I start the driver when you say which test.
- **Driver command** (Q1 shown):
  ```bash
  # matcha: ~/ilc_ws/src/ilc_go1lla
  XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=1 ~/venvs/pg0/bin/python hw/stage_goalwalk_hw.py \
     --params runs/goalwalk/A3ck/s00026214400/params.pkl --backend files --bounds -2.19 0.69 -1.65 1.15 \
     --out runs/hw/q1213_Q1 --remote nsh1609@172.26.79.206:/home/nsh1609/go1_walk/q1213_Q1
  ```
- **Each iteration:** the driver prints the workstation command, which uses that iteration's `policy.npz` and `course.json`:
  ```bash
  python3 walker_node_course.py course ~/go1_walk/q1213_Q1/it<k> --policy ~/go1_walk/q1213_Q1/it<k>/policy.npz \
     --course ~/go1_walk/q1213_Q1/it<k>/course.json --mocap-body-yaw-deg <fit>
  ```
- **When the course finishes:**
  - the driver pulls the walks, takes the constrained GN step, refits (about 2–3 min), and writes `it<k+1>`;
  - after it4 it pushes `policy_final.npz`.
- **Stopping:** `touch ~/go1_walk/q1213_Q1/ABORT` stops the driver.
- **Per-test parameters:**
  - Q1: `--params runs/goalwalk/A3ck/s00026214400/params.pkl`, foam bounds.
  - Q2: `runs/goalwalk/L_ax_A3_motors/params.pkl`, foam bounds.
  - Q3: `runs/goalwalk/L_vel2_s0/params.pkl`, `--bounds -2.39 1.92 -2.56 2.50`.
  - Q4: `L_ax_A3_motors`, room bounds.
- **Method settings** (= the sim campaign quad_hyp_jobs_1207.sh):
  - progress rows, nominal-model G;
  - constrained step `--box 1`;
  - cap 0.03, anchor 0, no rollback;
  - 40 practice goals, plus the retries after falls.

**Final course:** the zero-shot command with `--policy ~/go1_walk/q1213_Q1/policy_final.npz` and the SAME course file, in a new folder (`~/go1_walk/q1213/Q1_final`).

### Success criteria (fixed before flying; final course vs zero-shot course, same 12 goals)
- **Foam (Q1, Q2):**
  - Primary: resets (falls + leaving the area) are lower after the stage.
  - If the zero-shot had no resets, the primary is instead goals reached on the first walk, higher after.
  - Guard: no more resets than the zero-shot.
- **Payload (Q3, Q4):**
  - Primary: goals reached on the first walk, higher after; median time to arrive must not rise.
  - Guard: no added resets.

### Sim predictions (MEASURED in sim, `scripts/course_eval.py`, same course files; 3 stage seeds, constrained step)
- **Realistic medium foam (sim; the sim foam does NOT reproduce the real mat's falls: no physically plausible foam made the nominal walker fall like the hardware 9/11):**
  - Q1 light DR: zero-shot 10/12 reached, 6/12 first walk, 0 falls → stage 10–12 reached, 9–10 first walk, 0 falls.
  - Q2 heavy DR: zero-shot 12/12 first walk → stage 12, 10, 8 first walk (already at ceiling; the stage cannot improve it in sim).
- **Payload:** Q3 / Q4: see `results/course_1213/{nom_pay,A3_pay}.json` (running at writing time).
- **13:40 UPDATE (user: "real-life foam will be way harder"). The fitted foam (foamE:0.1,0.05,2.0) reproduced the hardware's 9/11 nominal falls, so it is the better hardware predictor. Same 12-goal course, constrained step, 40 walks:**
  - Q2 heavy DR, zero-shot: 12/12 reached, 11 on the first walk, **0 falls**.
  - Q1 light DR: zero-shot 11/12 reached, 4 falls. After the stage (4 seeds): **falls 17 / 12 / 7 / 12**, reached 9 / 9 / 11 / 8. **The stage ADDS falls on hard foam in every seed.**
  - **=> Fly Q1 and Q2 ZERO-SHOT ONLY on the foam. Do NOT stage Q1.** The stage budget goes to Q3 (payload).
  - RMA was the only network whose falls the stage fixed on this foam (14 → 1–3 at 40 walks). It is NOT deployable today: the hardware walker core runs a plain MLP, with no adaptation module.
- **Suggested order if time is short (superseded by the 13:40 update for Q1):**
  1. Q1, the most likely gain.
  2. Q3.
  3. Q2 and Q4 zero-shot only: their sim zero-shots are already near perfect.

---------------------------------------------------------------------------------------------------------------------------------
## Car (as before, `~/car_runs/RUNBOOK_1123m.md`)
- **Constrained step:** the hardware law already includes it, as `--gn-box 1` (steering ±lock, current −I_min…I_max) since 11-23. Check the command line in the log for `--gn-box 1`.
- **No code change:** nothing on the car side was changed today.
- **Law:** I recommend `stage_track_1122v.sh` (the ONE LAW the peanut runs flew) for both runs. `stage_track_1122r.sh` is what the two runs flew on 11-22/23; use it if you want an exact repeat.
- **Track offset:** rubber `0.5 0.0`, plastic `0.0 0.0` (`~/car_runs/track_offset.txt` on the car, then restart `car_runner.sh <tire>`).

### C1: PPO+DR, rubber, square x1.35
```bash
source ~/car_runs/car_env.sh rubber <MMDD>
bash ~/car_runs/car_eval.sh --session-dir $S --policy runs/freePPON_s0/policy_final.npz --tag ppodr_zs_rubber_square135 \
  --plan mocap_square2fast_b0_free_x135 --laps 5 --runs 2
python3 ~/car_runs/offset_score_1122.py $S/res_<k>.npz          # -> PACE (rounded down to 0.05)
python ~/ros2_ws/src/ilc_f1tenth/ilc2real/horizon_scale.py $S/res_<k>.npz   # -> HSCALE
SAFETY_EY=0.6 PACE=<PACE> HSCALE=<HSCALE> TRIALLAPS=3 ITERS=3 bash ~/car_runs/stage_track_1122v.sh ppodr rubber square135 <MMDD>
```
- **Last time:** zero-shot 53.4 cm → eval 23.1 cm.
- **Success:** eval mean |e_y| ≥ 20 % below the zero-shot, with no more stops.

### C2: RMA, plastic, drift figure-8 R1.25 f105
```bash
source ~/car_runs/car_env.sh plastic <MMDD>
# zero-shot 5 laps first (PACE / HSCALE re-measured; 11-23: PACE 0.70, HSCALE 1.85)
bash ~/car_runs/car_eval.sh --session-dir $S --policy runs/rmaN_s0/policy_final.npz --tag rmaN_zs_plastic_drift18R125f105 \
  --plan mocap_fig8R125_b18_f1123_k105_rot25 --laps 5 --runs 1
python3 ~/car_runs/offset_score_1122.py $S/res_<k>.npz; python ~/ros2_ws/src/ilc_f1tenth/ilc2real/horizon_scale.py $S/res_<k>.npz
SAFETY_EY=0.6 PACE=<PACE> HSCALE=<HSCALE> TRIALLAPS=3 ITERS=3 bash ~/car_runs/stage_track_1122v.sh rma plastic drift18R125f105 <MMDD>
```
- **Last time:** zero-shot stopped at 3.10 laps; eval 5 laps, all transitions slid, loop-1 body 27.7 cm.
- **Success (as 11-23):**
  - the 5-lap eval passes 3.06 laps;
  - both loop entries slide on at least half their passes;
  - loop-1 body |e_y| < 33 cm.
