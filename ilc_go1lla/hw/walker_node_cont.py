#!/usr/bin/env python3
"""(2026-12-13, walker_node_cont.py) CONTINUOUS course (user 12-13: "just about continuous walking-to-goal behavior ... just like as in
drone soccer"). Copy of walker_node_course.py (unchanged there) + mode 'cont':
    python3 walker_node_cont.py cont OUT_DIR --policy policies/P.npz --course courses/foam_c0.json --mocap-body-yaw-deg <fit>
  keys as course mode: s stand up | c start / resume | ENTER after a reset | k ENTER skip | d stop
  The robot walks the course goals BACK TO BACK in one walk (walker_core_cont.ChainWalkController): the next goal is given the step
  the trunk is within 0.2 m (no stop, no hold); a goal not reached within d / 0.8 + --extra s is MISSED and the next is given;
  after the last goal it stands. FALL / leaving the bounds -> damping -> RESET prompt -> ENTER: stands up, and a new continuous walk
  starts with the SAME goal and the rest; after --max-tries falls on one goal it is MISSED. Same rules as the sim
  (matcha scoring/course_eval_multi.py). Logs: OUT_DIR/walks/walk_<j>.npz (one per continuous walk; per-step 'gi', meta events),
  OUT_DIR/course_state.json, OUT_DIR/course_summary.json.
(2026-12-13) COURSE mode (user 12-13: "when it falls, we are asked to reset it, and it keeps walking. otherwise, continue until it
reaches all goals"). Copy of walker_node_goal.py (unchanged there) + mode 'course':
    python3 walker_node_course.py course OUT_DIR --policy policies/P.npz --course courses/foam_c0.json --mocap-body-yaw-deg <fit>
  keys: s stand up | c start / resume the course | d damp (stops the course) | i info | q quit
  The course file (matcha ilc_go1lla/scoring/make_course.py; the sim runs the same file: scoring/course_eval.py) lists WORLD goals.
  The robot walks them in order, each walk from where it stands. --bounds defaults to the course's bounds (leaving them aborts).
  After a walk:
    arrived (held within 0.2 m for 1 s)            -> next goal
    abort (fall: tilt > 45 deg / trunk dropped; left the bounds; mocap stale) -> damping, and the prompt asks you to RESET the robot
        where it stopped (on its feet; carry it back inside if it left), then ENTER stands it up and it walks to the SAME goal again;
        'k' ENTER skips that goal; 'd' stops the course
    stopped short / timed out (no fall)            -> the same goal again
  After --max-tries walks to one goal (falls included) the goal is MISSED and the course goes on (the sim uses the same rule).
  Logs: OUT_DIR/walks/walk_<j>.npz (as eval mode) + OUT_DIR/course_state.json after every walk (resume: run again, press c)
        + OUT_DIR/course_summary.json at the end.
(2026-11-24) AUTONOMOUS mode: after 's', key 'a' walks --auto-walks goals on its own: each next goal is drawn from where the robot
now stands (a point in the room --auto-min..--auto-max m away, any direction, at least --goal-margin m inside --bounds; seeded),
the network walks there and stands, --auto-pause s later the next walk starts. 'd' (or Ctrl-C) damps and stops the sequence;
any abort stops it. Logs: <dir>/auto/walk_<j>.npz (meta: goal_world).
(2026-11-24) GOAL-CONDITIONED walker (walker_core_goal: the network walks to the goal and turns; goals at 8 bearings around
the robot, incl. behind, --dist m from where it stands; place the robot near the middle of the area). Copied from walker_node.py.
The Go1 goal walker on the real robot (2026-11-21): ROS 2 node + operator prompt, on the workstation next to go1_bridge_imu.py.

    source /opt/ros/humble/setup.bash; source ~/ros2_ws/install/setup.bash
    python3 walker_node.py stage RUN_DIR            # follow stage_goal_hw.py's requests (RUN_DIR/it<k>/REQUEST.json, policy.npz)
    python3 walker_node.py eval OUT_DIR --policy P.npz --walks 6 --speed 1.0   # zero-shot / final evaluation walks
    common: --pose-topic /dl_go1/pose --mocap-offset 0.010 0 -0.0025 --mocap-body-yaw-deg 89.07 (the jump calibration, quad_env_1102.sh)

What it does (hw/walker_core.py has the walker itself; tested against the MJX walker: hw/test_walker_core.py, hw/sim_closed_loop.py):
  STAND UP   's': motor targets ramp from the measured joints to the home pose over --standup-s, PD kp 35 / kd 0.5 (the training's)
  WALK       'w': the next owed walk. The walk frame = the start pose, turned so the robot faces the goal: the goal is ALWAYS
             --dist (2.5) m straight ahead of where the robot stands. 50 Hz: mocap pose (MocapProcessor: calibration + filtered
             velocity), IMU gyro, encoders -> observation -> network -> motor targets home + 0.5 a; the standing controller (a = 0)
             takes over 0.5 s after the reference reaches the goal; logged 0.3 s more; then it stands.
  SAFETY     abort -> damping (kp 0, kd --damp-kd) on: tilt > 45 deg, trunk 12 cm below its start height, mocap older than 0.1 s,
             leaving --bounds; plus go1_bridge's own (joint limits latch damping, no command for 50 ms -> damping).
             'd' at the prompt (or Ctrl-C) damps at once.
  LOGS       one npz per walk (walker_core.WalkLog: the simulated rollout's fields + raw signals), written atomically to
             <job>/walks/walk_<j>.npz; 'v' voids the last walk (renamed VOID_..., re-walked next).
Keys: s stand up | w walk | d damp | l lie down (ramp to a crouch, then damp) | v void last walk | i info | q quit (damps).
"""
import argparse
import glob
import json
import math
import os
import sys
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import walker_core_m1121 as C                                                  # noqa: E402
import walker_core_goal as CG                                            # noqa: E402
import walker_core_cont as CC                                            # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('mode', choices=('stage', 'eval', 'course', 'cont'))
ap.add_argument('dir', help='stage: the run folder stage_goal_hw.py mirrors here; eval: the output folder')
ap.add_argument('--policy', default='', help='eval: the network (npz from export_policy.py / stage_goal_hw.py)')
ap.add_argument('--walks', type=int, default=8, help='eval: walks (bearings 0, 45, -45, 90, -90, 135, -135, 180 deg, repeated)')
ap.add_argument('--speed', type=float, default=1.0)
ap.add_argument('--dist', type=float, default=1.5, help='m (the tracked area is 4.3 m in x: 1.5 fits all 8 bearings from its middle)')
ap.add_argument('--goal-margin', type=float, default=0.4, help='m: refuse a walk whose goal is closer than this to --bounds')
ap.add_argument('--bearings', type=float, nargs='+', default=[0, 45, -45, 90, -90, 135, -135, 180],
                help="deg in the robot's own frame at each 'w' walk, in order, repeated (11-24: --bearings 0 180 = out and back)")
ap.add_argument('--auto-walks', type=int, default=8, help="'a': walks in one autonomous sequence")
ap.add_argument('--auto-min', type=float, default=1.0)
ap.add_argument('--auto-max', type=float, default=3.0)
ap.add_argument('--auto-pause', type=float, default=1.5, help='s standing between autonomous walks')
ap.add_argument('--auto-seed', type=int, default=0)
ap.add_argument('--pose-topic', default='/dl_go1/pose')
ap.add_argument('--pose-latency', type=float, default=0.007, help='s, added to the pose age (logged; the 0.1 s stale check)')
ap.add_argument('--mocap-offset', type=float, nargs=3, default=[0.010, 0.0, -0.0025])
ap.add_argument('--mocap-body-yaw-deg', type=float, default=89.07)
ap.add_argument('--mocap-tau', type=float, default=0.02)
ap.add_argument('--mocap-spike-pct', type=float, default=15.0)
ap.add_argument('--bounds', type=float, nargs=4, default=[-2.39, 1.92, -2.56, 2.50], help='x_lo x_hi y_lo y_hi of the trunk (mocap world)')
ap.add_argument('--standup-s', type=float, default=2.5)
ap.add_argument('--stand-kp', type=float, default=70.0, help='(12-14) PD kp while standing up / standing (the walk uses the training kp 35): a level stand under the payload')
ap.add_argument('--stand-kd', type=float, default=1.0)
ap.add_argument('--damp-kd', type=float, default=2.0)
ap.add_argument('--max-tilt', type=float, default=45.0)
ap.add_argument('--max-drop', type=float, default=0.12)
ap.add_argument('--max-pose-age', type=float, default=0.25, help='(12-14) s without mocap before the walk aborts (was 0.1); shorter gaps are '
               'dead-reckoned (IMU gyro + the last mocap velocity)')
ap.add_argument('--dr-after', type=float, default=0.04, help='(12-14) dead-reckon the pose once it is this old (s; normal ages <= ~30 ms)')
ap.add_argument('--course', default='', help='course mode: the course json (make_course.py)')
ap.add_argument('--max-tries', type=int, default=3, help='course: walks to one goal (falls included) before it is MISSED')
ap.add_argument('--post-s', type=float, default=None, help='(12-13) s the network stands at the LAST goal before the standing controller (default POST_S; 0 for the run nets)')
ap.add_argument('--extra', type=float, default=3.0, help='cont: s per goal beyond d / 0.8 before it is MISSED')
ap.add_argument('--course-pause', type=float, default=1.5, help='course: s standing between walks')
ap.add_argument('--ilc-quad', default=os.path.expanduser('~/ros2_ws/src/ilc_quad'), help='for ilc_quad.mocap (the calibrated MocapProcessor)')
a = ap.parse_args()


def so3_exp(w):
    """(12-14) rotation matrix of the rotation vector w (Rodrigues)"""
    th = float(np.linalg.norm(w))
    if th < 1e-9:
        return np.eye(3)
    k = w / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K

COURSE = None
if a.mode in ('course', 'cont'):
    if not (a.course and a.policy):
        raise SystemExit('course mode needs --course and --policy')
    COURSE = json.load(open(a.course))
    if '--bounds' not in sys.argv:
        a.bounds = list(COURSE['bounds'])                                # abort where the course area ends
sys.path.insert(0, a.ilc_quad)
from ilc_quad.mocap import MocapProcessor                               # noqa: E402

SENSOR_QOS = QoSProfile(reliability=QoSReliabilityPolicy.BEST_EFFORT, history=QoSHistoryPolicy.KEEP_LAST, depth=1,
                        durability=QoSDurabilityPolicy.VOLATILE)
CROUCH = np.array([0.1, 1.2, -2.6, -0.1, 1.2, -2.6, 0.1, 1.2, -2.6, -0.1, 1.2, -2.6])   # lie-down target (network order), then damping
CAN_NAMES = tuple(f'{l}_{j}_joint' for l in C.CAN_LEGS for j in ('hip', 'thigh', 'calf'))


# ---------------------------------------------------------------- jobs: what to walk next
BEARINGS = list(a.bearings)


def goals_eval(n, v):
    th = np.radians(np.array(BEARINGS * (n // len(BEARINGS) + 1))[:n])
    return [np.array([a.dist * math.cos(t), a.dist * math.sin(t)]) for t in th]


def next_job():
    """(policy path, goal, walk path, label) of the next owed walk, or None."""
    if a.mode == 'eval':
        wd = os.path.join(a.dir, 'walks'); os.makedirs(wd, exist_ok=True)
        for j, g in enumerate(goals_eval(a.walks, a.speed)):
            f = os.path.join(wd, f'walk_{j:02d}.npz')
            if not os.path.exists(f):
                return a.policy, g, f, f'eval walk {j + 1}/{a.walks}'
        return None
    reqs = sorted(glob.glob(os.path.join(a.dir, 'it*', 'REQUEST.json')), key=lambda f: int(f.split('/it')[-1].split('/')[0]))
    if not reqs:
        return None
    rq = reqs[-1]
    r = json.load(open(rq))
    it = os.path.dirname(rq)
    pol = os.path.join(it, r['policy'])
    for j, g in enumerate(r['goals']):
        f = os.path.join(it, r['walks'], f'walk_{j:02d}.npz')
        if not os.path.exists(f):
            return pol, np.asarray(g, float), f, f'stage iteration {r["iter"]} walk {j + 1}/{len(r["goals"])}'
    return None


# ---------------------------------------------------------------- the node
STAND_TOL = 0.6   # (12-14) rad: payload sag measured <= 0.53 (calf), a slipped rotor turn = 0.99 (hip/thigh)
HIP_TOL = 0.35   # (12-14 22:40) hips: clean stands <= 0.22; the RL hip read +0.50 at a start, then pinned at its limit (+0.95)
JN = ['FR_hip', 'FR_thigh', 'FR_calf', 'FL_hip', 'FL_thigh', 'FL_calf', 'RR_hip', 'RR_thigh', 'RR_calf', 'RL_hip', 'RL_thigh', 'RL_calf']

class WalkerNode(Node):
    def __init__(self):
        super().__init__('go1_walker')
        self.lock = threading.Lock()
        self.js = self.ff = self.imu = None
        self.t_js = self.t_imu = self.t_pose = -1.0
        self.pose = None                                                 # (origin, R, twist, w_mocap)
        # (12-14) max_gap: MocapProcessor drops the twist (None -> 'sensor missing' abort) after a gap > max_gap (default 0.1)
        self.mp = MocapProcessor(mocap_offset=a.mocap_offset, tau=a.mocap_tau, spike_pct=a.mocap_spike_pct,
                                 body_yaw=math.radians(a.mocap_body_yaw_deg), max_gap=a.max_pose_age + 0.05)
        self.dr = None                                                   # (12-14) dead reckoning over mocap gaps
        self.mode = 'passive'                                            # passive | standup | stand | walk | damp | liedown
        self.cmd = None                                                  # (q_target_pg, kp, kd)
        self.ramp = None
        self.ctl = None
        self.job = None
        self.last_saved = None
        self.status = ''
        self.course_on = False; self.need_reset = None; self.skip_goal = False
        self.reset_ev = threading.Event()
        self.create_subscription(JointState, 'joint_states', self.on_js, SENSOR_QOS)
        self.create_subscription(Float64MultiArray, 'foot_contacts', self.on_ff, SENSOR_QOS)
        self.create_subscription(Imu, 'imu', self.on_imu, SENSOR_QOS)
        self.create_subscription(PoseStamped, a.pose_topic, self.on_pose, SENSOR_QOS)
        self.pub = self.create_publisher(Float64MultiArray, 'joint_cmd', SENSOR_QOS)
        self.create_timer(C.DT, self.control)                            # 50 Hz policy
        self.create_timer(0.005, self.republish)                         # 200 Hz: the latest command (bridge watchdog 50 ms)

    @staticmethod
    def now():
        return time.monotonic()

    # -- sensors
    def on_js(self, m):
        if tuple(m.name) != CAN_NAMES:
            idx = [list(m.name).index(n) for n in CAN_NAMES]
        else:
            idx = list(range(12))
        q, dq, tau = (np.asarray(x, float)[idx] for x in (m.position, m.velocity, m.effort))
        with self.lock:
            self.js = (q[C.PG_FROM_CAN], dq[C.PG_FROM_CAN], tau[C.PG_FROM_CAN]); self.t_js = self.now()

    def on_ff(self, m):
        with self.lock:
            self.ff = np.asarray(m.data, float)[C.FOOT_PG_FROM_CAN]

    def on_imu(self, m):
        w = m.angular_velocity
        o = m.orientation
        with self.lock:
            self.imu = (np.array([w.x, w.y, w.z]), np.array([o.w, o.x, o.y, o.z])); self.t_imu = self.now()

    def on_pose(self, m):
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        if t <= 0:
            t = self.now()
        p = m.pose.position; o = m.pose.orientation
        _, origin, q_xyzw, twist = self.mp.update(t, [p.x, p.y, p.z], [o.x, o.y, o.z, o.w])
        R = C.quat_to_R(np.r_[q_xyzw[3], q_xyzw[:3]])
        with self.lock:
            self.pose = (origin, R, twist); self.t_pose = self.now()

    # -- commands
    def send(self, q_pg, kp, kd):
        q_can = np.asarray(q_pg)[C.CAN_FROM_PG]
        z = np.zeros(12)
        msg = Float64MultiArray()
        msg.data = list(np.r_[q_can, z, np.full(12, kp), np.full(12, kd), z].astype(float))
        self.pub.publish(msg)

    def republish(self):
        with self.lock:
            mode, cmd = self.mode, self.cmd
        if mode == 'passive' or cmd is None:
            return
        self.send(*cmd)

    def set_damp(self, why, save=False):
        with self.lock:
            was_walk = self.mode == 'walk'
            self.mode, self.cmd = 'damp', (C.HOME, 0.0, a.damp_kd)
            self.status = f'DAMPING: {why}'
        print(f'\n!!! {self.status}', flush=True)
        if save and was_walk and getattr(self, 'ctl', None) is not None and getattr(self, 'job', None) is not None:
            try:   # (12-14) keep the log of an operator-stopped walk as damped_*.npz (the stage driver reads only walk_*.npz)
                _, _, path, label = self.job
                p2 = os.path.join(os.path.dirname(path), 'damped_' + os.path.basename(path))
                self.ctl.log.meta.update(status='damped: ' + why, label=label)
                self.ctl.log.save(p2)
                print(f'... stopped walk log kept: {p2}', flush=True)
            except Exception as e:
                print(f'!!! could not keep the stopped walk log: {e}', flush=True)

    def fresh(self):
        t = self.now()
        return dict(joints=t - self.t_js < 0.05, imu=t - self.t_imu < 0.05, mocap=t - self.t_pose < 0.05)

    # -- 50 Hz
    def control(self):
        with self.lock:
            mode, js, imu, pose, ff = self.mode, self.js, self.imu, self.pose, self.ff
            t_pose = self.t_pose
        t = self.now()
        if mode in ('standup', 'liedown'):
            r = self.ramp
            s = min(1.0, (t - r['t0']) / r['T'])
            q = (1 - s) * r['q0'] + s * r['q1']
            with self.lock:
                self.cmd = (q, a.stand_kp, a.stand_kd) if mode == 'standup' else (q, C.KP, C.KD)
                if s >= 1.0:
                    if mode == 'standup':
                        self.mode = 'stand'
                        # (12-14) stand check: a joint far from its stand target = an encoder slipped a rotor turn (hip/thigh 2 pi / 6.33
                        # = 0.99 rad) or a motor in protection; walking on it splays the leg. Warn and block the course until re-stood.
                        if js is not None:
                            err = np.asarray(js[0]) - np.asarray(r['q1'])
                            bad = [i for i in range(12) if (i % 3 == 0 and abs(err[i]) > HIP_TOL) or (i % 3 == 1 and abs(err[i]) > STAND_TOL)]   # hips (normal <= 0.22) + thighs; calves sag under the payload
                            self.bad_stand = [(JN[i], round(float(err[i]), 2)) for i in bad]
                            if self.bad_stand:
                                print(f'\n!!! STAND CHECK FAILED: joints off their stand pose (rad, reading - target): {self.bad_stand}. '
                                      f'~+-0.99 on a hip/thigh = encoder slipped one rotor turn -> lie down, power-cycle with the legs folded. '
                                      f'Course blocked until a clean stand.', flush=True)
                            else:
                                print(f'... stand check ok (max joint error {np.abs(err).max():.2f} rad)', flush=True)
                    else:
                        self.mode, self.cmd = 'damp', (C.HOME, 0.0, a.damp_kd)
            return
        if mode != 'walk':
            return
        if js is None or imu is None or pose is None or pose[2] is None:
            self.set_damp('sensor missing during the walk'); self.finish('abort: sensor missing'); return
        q, dq, tau = js
        origin, R, twist = pose
        # (12-14) the mocap WiFi drops bursts of 60-120 ms of frames (live 12-14: 151 holes in 20 s with all 7 markers tracked; the
        # 0.1 s stale check aborted 3 walks). Bridge them: from the last pose, attitude by the IMU gyro, position by the last mocap
        # body velocity (both body frame). Abort only past --max-pose-age. Logged: pose_dr (s of dead reckoning, 0 = mocap).
        dr = 0.0
        if t - t_pose > a.dr_after:
            if self.dr is None or self.dr[0] != t_pose:
                self.dr = (t_pose, origin.copy(), R.copy(), t_pose)
            _, p_d, R_d, t_d = self.dr
            h = t - t_d
            R_d = R_d @ so3_exp(np.asarray(imu[0], float) * h)
            p_d = p_d + R_d @ np.asarray(twist[:3], float) * h
            self.dr = (t_pose, p_d, R_d, t)
            origin, R, dr = p_d, R_d, t - t_pose
        else:
            self.dr = None
        q_t, status = self.ctl.step(origin, R, twist[:3], imu[0], q, dq, tau, ff if ff is not None else np.zeros(4),
                                    t - t_pose + a.pose_latency, w_mocap=twist[3:6], imu_quat=imu[1], t_wall=t, pose_dr=dr)
        if status.startswith('abort'):
            self.set_damp(status[7:]); self.finish(status); return
        with self.lock:
            self.cmd = (q_t, C.KP, C.KD)
        if status == 'done':
            self.finish('done')

    def finish(self, status):
        with self.lock:
            if self.mode == 'walk':
                self.mode = 'stand'; self.cmd = (C.HOME, C.KP, C.KD)
            js = self.js
        pol, g, path, label = self.job
        tmp = path[:-4] + '.part.npz'
        self.ctl.log.meta.update(status=status, label=label, robot='go1', tau_includes_kd=True, pose_topic=a.pose_topic,
                                 mocap_offset=a.mocap_offset, mocap_body_yaw_deg=a.mocap_body_yaw_deg, mocap_tau=a.mocap_tau,
                                 mocap_spike_pct=a.mocap_spike_pct, pose_latency=a.pose_latency)
        r = self.ctl.log.save(tmp, final_q=js[0] if js else None, final_tau=js[2] if js else None)
        os.replace(tmp, path)
        self.last_saved = path
        p = r['p'][:, :2]; d = np.linalg.norm(p - g[:2], axis=1); arr = np.where(d < CG.ARRIVE + 0.05)[0]
        u = g[:2] / np.linalg.norm(g[:2]); cross = np.abs(u[0] * p[:, 1] - u[1] * p[:, 0])
        k_end = arr[0] + 1 if len(arr) else len(p)
        dt = np.diff(r['t_wall']) if 't_wall' in r else np.array([0.02])
        print(f'\n>>> {label}: {status}; time to goal {arr[0] * C.DT if len(arr) and status == "done" else "-"} s, path '
              f'{100 * np.sqrt(np.mean(cross[:k_end] ** 2)):.1f} cm, final {100 * d[-1]:.1f} cm; policy period {1000 * dt.mean():.1f} '
              f'ms (max {1000 * dt.max():.1f}); saved {path}', flush=True)

    # -- operator actions (main thread)
    def standup(self, T=None, target=None, mode='standup'):
        with self.lock:
            js = self.js
        if js is None or not self.fresh()['joints']:
            print('!!! no joint_states (is go1_bridge_imu.py running?)'); return
        with self.lock:
            self.ramp = dict(t0=self.now(), T=T or a.standup_s, q0=js[0].copy(), q1=C.HOME if target is None else target)
            self.cmd = (js[0].copy(), a.stand_kp, a.stand_kd) if mode == 'standup' else (js[0].copy(), C.KP, C.KD)
            self.mode = mode
        print(f'... {mode} over {T or a.standup_s:.1f} s')

    def auto_goal(self, j):
        """A world goal auto_min..auto_max m from the robot, any direction, inside the bounds by goal_margin -> (g in the robot's
        frame, gw world), or None."""
        with self.lock:
            p_w, R_w = self.pose[0], self.pose[1]
        yaw = C.yaw_of_R(R_w)
        rng = np.random.default_rng(1000 * a.auto_seed + j)
        lo_x, hi_x, lo_y, hi_y = a.bounds
        mg = a.goal_margin
        for _ in range(500):
            r, th = rng.uniform(a.auto_min, a.auto_max), rng.uniform(-math.pi, math.pi)
            gw = np.asarray(p_w)[:2] + r * np.array([math.cos(th), math.sin(th)])
            if lo_x + mg <= gw[0] <= hi_x - mg and lo_y + mg <= gw[1] <= hi_y - mg:
                return C.Rz(-yaw)[:2, :2] @ (gw - np.asarray(p_w)[:2]), gw
        return None

    def auto(self, n):
        wd = os.path.join(a.dir, 'auto'); os.makedirs(wd, exist_ok=True)
        self.auto_on = True
        done = 0
        print(f'>>> AUTONOMOUS: {n} walks ({a.auto_min}-{a.auto_max} m, any direction); d / Ctrl-C damps and stops', flush=True)
        while self.auto_on and done < n:
            time.sleep(a.auto_pause)
            if not self.auto_on or self.mode != 'stand':
                break
            j = len(glob.glob(os.path.join(wd, 'walk_*.npz')))
            gg = self.auto_goal(j)
            if gg is None:
                print('!!! no reachable goal inside the bounds from here: stopping'); break
            g, gw = gg
            self.walk(job=(a.policy, g, os.path.join(wd, f'walk_{j:02d}.npz'), f'auto walk {done + 1}/{n} (#{j})'))
            while self.mode == 'walk':
                time.sleep(0.05)
            done += 1
            if self.mode != 'stand':
                break
        self.auto_on = False
        print(f'\n>>> AUTONOMOUS sequence ended after {done} walk(s), mode {self.mode}', flush=True)

    # -- course mode (2026-12-13)
    def course_state_path(self):
        return os.path.join(a.dir, 'course_state.json')

    def course(self):
        st_path = self.course_state_path()
        st = json.load(open(st_path)) if os.path.exists(st_path) else dict(course=a.course, policy=a.policy, goals=COURSE['goals'],
                                                                           walks=[], status=['open'] * len(COURSE['goals']))
        wd = os.path.join(a.dir, 'walks'); os.makedirs(wd, exist_ok=True)
        self.course_on = True
        ng = len(COURSE['goals'])
        print(f'>>> COURSE {COURSE.get("name", a.course)}: {ng} goals, max {a.max_tries} walks per goal; d damps and stops', flush=True)
        while self.course_on:
            todo = [k for k, s in enumerate(st['status']) if s == 'open']
            if not todo:
                break
            k = todo[0]
            gw = np.asarray(COURSE['goals'][k], float)
            tries = [w for w in st['walks'] if w['goal'] == k]
            if len(tries) >= a.max_tries:
                st['status'][k] = 'missed'; self.save_course(st); print(f'>>> goal {k + 1}/{ng} MISSED after {len(tries)} walks'); continue
            time.sleep(a.course_pause)
            if not self.course_on or self.mode != 'stand':
                print(f'!!! course paused: robot not standing (mode {self.mode})'); break
            with self.lock:
                p_w, R_w = self.pose[0], self.pose[1]
            yaw = C.yaw_of_R(R_w)
            d = gw - np.asarray(p_w)[:2]
            if np.linalg.norm(d) < CG.ARRIVE:
                st['status'][k] = 'reached'; self.save_course(st); print(f'>>> goal {k + 1}/{ng}: already there'); continue
            g = C.Rz(-yaw)[:2, :2] @ d
            j = len(glob.glob(os.path.join(wd, 'walk_*.npz')))
            path = os.path.join(wd, f'walk_{j:03d}.npz')
            self.walk(job=(a.policy, g, path, f'course goal {k + 1}/{ng} walk {len(tries) + 1}/{a.max_tries} (#{j})'))
            if self.mode != 'walk':
                print('!!! the walk did not start (see above): course paused'); break
            while self.mode == 'walk':
                time.sleep(0.05)
            meta = self.ctl.log.meta
            if 'abort' in meta:
                res = 'abort'; why = meta['abort']['reason']
            elif 'arrived' in meta:
                res = 'arrived'; why = ''
            else:
                res = 'short'; why = 'did not hold within %.1f m of the goal' % CG.ARRIVE
            st['walks'].append(dict(goal=k, file=os.path.basename(path), result=res, reason=why, t=time.time()))
            if res == 'arrived':
                st['status'][k] = 'reached'
            self.save_course(st)
            if res == 'abort':
                self.reset_ev.clear(); self.need_reset = why; self.skip_goal = False
                print(f'\n!!! RESET NEEDED ({why}) on goal {k + 1}/{ng}. Put the robot on its feet where it stopped (inside the area), '
                      f'then ENTER = stand up and walk to the same goal | k ENTER = skip this goal | d ENTER = stop the course', flush=True)
                self.reset_ev.wait()
                self.need_reset = None
                if not self.course_on:
                    break
                if self.skip_goal:
                    st['status'][k] = 'skipped'; self.save_course(st)
                t0 = time.time()
                while self.mode != 'stand' and time.time() - t0 < a.standup_s + 3.0:
                    time.sleep(0.05)
        self.course_on = False
        W_ = st['walks']
        summ = dict(goals=ng, reached=st['status'].count('reached'), missed=st['status'].count('missed'),
                    skipped=st['status'].count('skipped'), open=st['status'].count('open'), walks=len(W_),
                    resets=sum(w['result'] == 'abort' for w in W_), short=sum(w['result'] == 'short' for w in W_),
                    first_try=sum(1 for k in range(ng) if [w for w in W_ if w['goal'] == k][:1] and
                                  [w for w in W_ if w['goal'] == k][0]['result'] == 'arrived'))
        if summ['open'] == 0:
            json.dump(dict(summary=summ, **st), open(os.path.join(a.dir, 'course_summary.json'), 'w'), indent=1)
        print(f'\n>>> COURSE {"FINISHED" if summ["open"] == 0 else "PAUSED"}: {summ}', flush=True)

    # -- continuous course (2026-12-13)
    def course_cont(self):
        st_path = self.course_state_path()
        ng = len(COURSE['goals'])
        st = json.load(open(st_path)) if os.path.exists(st_path) else dict(course=a.course, policy=a.policy, goals=COURSE['goals'],
                                                                           mode='cont', walks=[], status=['open'] * ng, falls=[0] * ng)
        wd = os.path.join(a.dir, 'walks'); os.makedirs(wd, exist_ok=True)
        self.course_on = True
        print(f'>>> CONTINUOUS COURSE {COURSE.get("name", a.course)}: {ng} goals back to back; max {a.max_tries} falls per goal; '
              f'd damps and stops', flush=True)
        while self.course_on:
            todo = [k for k, s_ in enumerate(st['status']) if s_ == 'open']
            if not todo:
                break
            time.sleep(a.course_pause)
            if not self.course_on or self.mode != 'stand':
                print(f'!!! course paused: robot not standing (mode {self.mode})'); break
            with self.lock:
                p_w, R_w = self.pose[0], self.pose[1]
            yaw = C.yaw_of_R(R_w)
            if np.linalg.norm(np.asarray(COURSE['goals'][todo[0]], float) - np.asarray(p_w)[:2]) < CG.ARRIVE:
                st['status'][todo[0]] = 'reached'; self.save_course(st); print(f'>>> goal {todo[0] + 1}/{ng}: already there'); continue
            gr = [C.Rz(-yaw)[:2, :2] @ (np.asarray(COURSE['goals'][k], float) - np.asarray(p_w)[:2]) for k in todo]
            j = len(glob.glob(os.path.join(wd, 'walk_*.npz')))
            path = os.path.join(wd, f'walk_{j:03d}.npz')
            self.walk_chain(gr, [COURSE['goals'][k] for k in todo], path, f'continuous walk #{j}: goals {todo[0] + 1}..{ng} of {ng}')
            if self.mode != 'walk':
                print('!!! the walk did not start (see above): course paused'); break
            while self.mode == 'walk':
                time.sleep(0.05)
            meta = self.ctl.log.meta
            for e in meta.get('events', []):
                k = todo[e['gi']]
                st['status'][k] = 'reached' if e['result'] == 'reached' else 'missed'
            res = 'abort' if 'abort' in meta else 'done'
            st['walks'].append(dict(goals=todo, file=os.path.basename(path), result=res, events=meta.get('events', []),
                                    reason=meta['abort']['reason'] if res == 'abort' else '', t=time.time()))
            self.save_course(st)
            if res == 'abort':
                k = todo[min(meta['abort'].get('gi', 0), len(todo) - 1)]
                st['falls'][k] += 1
                if st['falls'][k] >= a.max_tries:
                    st['status'][k] = 'missed'; print(f'>>> goal {k + 1}/{ng} MISSED after {st["falls"][k]} resets')
                self.save_course(st)
                why = meta['abort']['reason']
                self.reset_ev.clear(); self.need_reset = why; self.skip_goal = False
                print(f'\n!!! RESET NEEDED ({why}) on goal {k + 1}/{ng}. Put the robot on its feet where it stopped (inside the area), '
                      f'then ENTER = stand up and walk on ({"same goal" if st["status"][k] == "open" else "goal %d MISSED: from the next goal" % (k + 1)}) | k ENTER = skip this goal | d ENTER = stop the course', flush=True)
                self.reset_ev.wait()
                self.need_reset = None
                if not self.course_on:
                    break
                if self.skip_goal and st['status'][k] == 'open':
                    st['status'][k] = 'skipped'; self.save_course(st)
                t0 = time.time()
                while self.mode != 'stand' and time.time() - t0 < a.standup_s + 3.0:
                    time.sleep(0.05)
        self.course_on = False
        ev = [e for w in st['walks'] for e in w['events'] if e['result'] == 'reached']
        summ = dict(goals=ng, reached=st['status'].count('reached'), missed=st['status'].count('missed'),
                    skipped=st['status'].count('skipped'), open=st['status'].count('open'), walks=len(st['walks']),
                    resets=sum(w['result'] == 'abort' for w in st['walks']),
                    reached_no_reset=sum(1 for k in range(ng) if st['status'][k] == 'reached' and st['falls'][k] == 0),
                    median_t_goal=float(np.median([e['t_goal'] for e in ev])) if ev else None)
        if summ['open'] == 0:
            json.dump(dict(summary=summ, **st), open(os.path.join(a.dir, 'course_summary.json'), 'w'), indent=1)
        print(f'\n>>> CONTINUOUS COURSE {"FINISHED" if summ["open"] == 0 else "PAUSED"}: {summ}', flush=True)

    def walk_chain(self, goals_r, goals_w, path, label):
        """One continuous walk through goals_r (robot frame at the start; goals_w: the same in the mocap world, logged)."""
        if self.mode != 'stand':
            print(f'!!! stand up first (mode {self.mode})'); return
        if getattr(self, 'bad_stand', None):
            print(f'!!! STAND CHECK FAILED earlier: {self.bad_stand} -- lie down (l), fix (power-cycle if a joint slipped), stand (s) again'); return
        f = self.fresh()
        if not all(f.values()):
            print(f'!!! stale sensors: {f}'); return
        os.makedirs(os.path.dirname(path), exist_ok=True)
        policy = C.Policy(a.policy)
        ctl = CC.ChainWalkController(policy, goals_r, extra=a.extra, post_s=a.post_s, max_tilt=a.max_tilt, max_drop=a.max_drop, bounds=a.bounds, max_pose_age=a.max_pose_age,
                                     meta=dict(label=label, policy=a.policy, started=time.time(), goals_world=[list(map(float, g)) for g in goals_w]))
        with self.lock:
            self.ctl, self.job = ctl, (a.policy, np.asarray(goals_r[-1], float), path, label)
            self.mode = 'walk'
        print(f'>>> {label}: {len(goals_r)} goals, at most {ctl.t_sw:.1f} s walking; policy {a.policy}', flush=True)

    def save_course(self, st):
        tmp = self.course_state_path() + '.part'
        json.dump(st, open(tmp, 'w'), indent=1); os.replace(tmp, self.course_state_path())

    def walk(self, job=None):
        if self.mode != 'stand':
            print(f'!!! stand up first (mode {self.mode})'); return
        f = self.fresh()
        if not all(f.values()):
            print(f'!!! stale sensors: {f}'); return
        job = job or next_job()
        if job is None:
            print('nothing owed (stage: waiting for the next REQUEST.json)'); return
        pol, g, path, label = job
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with self.lock:
            p_w, R_w = self.pose[0], self.pose[1]
        yaw = C.yaw_of_R(R_w)
        gw = np.asarray(p_w)[:2] + C.Rz(yaw)[:2, :2] @ np.asarray(g)[:2]           # the goal in the mocap world
        lo_x, hi_x, lo_y, hi_y = a.bounds
        mg = a.goal_margin
        if not (lo_x + mg <= gw[0] <= hi_x - mg and lo_y + mg <= gw[1] <= hi_y - mg):
            print(f'!!! the goal ({gw[0]:.2f}, {gw[1]:.2f}) is within {mg} m of the bounds {a.bounds}: move / turn the robot '
                  f'toward the middle (it is at ({p_w[0]:.2f}, {p_w[1]:.2f}), heading {math.degrees(yaw):.0f} deg)'); return
        policy = C.Policy(pol)
        ctl = CG.GoalWalkController(policy, g, max_tilt=a.max_tilt, max_drop=a.max_drop, bounds=a.bounds, max_pose_age=a.max_pose_age,
                                    meta=dict(label=label, policy=pol, started=time.time(), goal_world=gw.tolist()))
        with self.lock:
            self.ctl, self.job = ctl, job
            self.mode = 'walk'
        print(f'>>> {label}: goal {a.dist} m at bearing {math.degrees(math.atan2(g[1], g[0])):.0f} deg -> world ({gw[0]:.2f}, {gw[1]:.2f}); '
              f'at most {ctl.t_sw:.1f} s, stands {CG.POST_S} s after arriving; policy {pol}')


def main():
    rclpy.init()
    node = WalkerNode()
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()
    print(__doc__.split('\n')[0])
    print('keys: s stand up | c COURSE (course mode) | a AUTONOMOUS walks | w one walk | d damp (stops auto) | l lie down | v void last walk | i info | q quit')
    node.auto_on = False
    try:
        while True:
            job = next_job()
            print(f'\n[{node.mode}] {node.status} next: {job[3] if job else "nothing owed"} > ', end='', flush=True)
            k = sys.stdin.readline().strip().lower()
            if node.need_reset is not None and k in ('', 'r', 'k', 'd'):
                if k == 'd':
                    node.course_on = False; node.set_damp('operator stopped the course', save=True)
                else:
                    node.skip_goal = (k == 'k'); node.standup()
                node.reset_ev.set(); continue
            if k == 'c':
                if a.mode not in ('course', 'cont'):
                    print('!!! c needs course / cont mode')
                elif node.course_on:
                    print('course already running')
                else:
                    threading.Thread(target=node.course_cont if a.mode == 'cont' else node.course, daemon=True).start()
                continue
            if k == 's':
                node.standup()
            elif k == 'w':
                node.walk()
                while node.mode == 'walk':
                    time.sleep(0.05)
            elif k == 'a':
                if a.mode != 'eval' or not a.policy:
                    print('!!! autonomous walks need eval mode and --policy')
                elif node.auto_on:
                    print('already running')
                else:
                    threading.Thread(target=node.auto, args=(a.auto_walks,), daemon=True).start()
            elif k == 'd':
                node.auto_on = False; node.course_on = False
                node.reset_ev.set()
                node.set_damp('operator', save=True)
            elif k == 'l':
                node.standup(T=2.0, target=CROUCH, mode='liedown')
            elif k == 'v':
                if node.last_saved and os.path.exists(node.last_saved):
                    d, b = os.path.split(node.last_saved)
                    os.replace(node.last_saved, os.path.join(d, f'VOID_{int(time.time())}_{b}'))
                    print(f'voided {node.last_saved}: it will be walked again'); node.last_saved = None
            elif k == 'i':
                with node.lock:
                    pose, imu = node.pose, node.imu
                print(f'fresh {node.fresh()}; mocap origin {None if pose is None else np.round(pose[0], 3)}, yaw '
                      f'{None if pose is None else round(math.degrees(C.yaw_of_R(pose[1])), 1)} deg, tilt '
                      f'{None if pose is None else round(C.tilt_deg(pose[1]), 1)} deg; gyro {None if imu is None else np.round(imu[0], 3)}')
            elif k == 'q':
                node.auto_on = False
                node.set_damp('quit', save=True); time.sleep(0.5); break
    except KeyboardInterrupt:
        node.auto_on = False
        node.set_damp('Ctrl-C', save=True); time.sleep(0.5)
    finally:
        ex.shutdown(); node.destroy_node(); rclpy.shutdown()


if __name__ == '__main__':
    main()
