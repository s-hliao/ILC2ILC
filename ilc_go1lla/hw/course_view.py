#!/usr/bin/env python3
"""course_view.py (2026-11-24, user: "give me a visualizer instead ... for placement"): live placement window for the Go1 walker.

Read-only (no commands). Shows the room bounds, the walker's --course ends A / B with their placement circles, the robot (trunk
position + heading arrow, through the SAME MocapProcessor and course_check as walker_node.py), and the walks logged so far.
Title / colour: GREEN = w will walk to the target end shown (dashed leg), from wherever the robot is; RED = it can't (outside bounds).

    source ~/go1_runs/quad_env_1102.sh robot
    python3 ~/go1_walk/hw/course_view.py [--walks-dir ~/go1_walk/eval_nominal_zs] [walker_node options: --course ... --mocap-body-yaw-deg ...]
"""
import glob
import math
import os
import sys
import threading

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
walks_dir = None
rest = sys.argv[1:]
if '--walks-dir' in rest:
    i = rest.index('--walks-dir'); walks_dir = os.path.expanduser(rest[i + 1]); rest = rest[:i] + rest[i + 2:]
sys.argv = ['walker_node.py', 'eval', os.path.join(HERE, '.course_view_unused')] + rest     # parse walker_node's options
sys.path.insert(0, HERE)
import walker_node as W                                                  # noqa: E402  (same args, course_check, MocapProcessor)
C = W.C
import rclpy                                                             # noqa: E402
from rclpy.qos import qos_profile_sensor_data                            # noqa: E402
from geometry_msgs.msg import PoseStamped                                # noqa: E402
import matplotlib                                                        # noqa: E402
import matplotlib.pyplot as plt                                          # noqa: E402

a = W.a
mp = W.MocapProcessor(mocap_offset=a.mocap_offset, tau=a.mocap_tau, spike_pct=a.mocap_spike_pct,
                      body_yaw=math.radians(a.mocap_body_yaw_deg))
last = {}
lock = threading.Lock()


def on_pose(m):
    t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
    p = m.pose.position; o = m.pose.orientation
    _, origin, q, tw = mp.update(t, [p.x, p.y, p.z], [o.x, o.y, o.z, o.w])
    with lock:
        last['pose'] = (origin, C.quat_to_R(np.r_[q[3], q[:3]]), tw)


def walk_paths():
    out = []
    if walks_dir:
        for f in sorted(glob.glob(os.path.join(walks_dir, 'walks', '*.npz'))):
            try:
                z = np.load(f, allow_pickle=True)
                out.append((os.path.basename(f), z['p_world'][:, :2]))
            except Exception:
                pass
    return out


def main():
    rclpy.init(); n = rclpy.create_node('course_view')
    n.create_subscription(PoseStamped, a.pose_topic, on_pose, qos_profile_sensor_data)
    from rclpy.executors import SingleThreadedExecutor
    ex = SingleThreadedExecutor(); ex.add_node(n)
    th = threading.Thread(target=ex.spin, daemon=True); th.start()
    xlo, xhi, ylo, yhi = a.bounds; A, B = np.array(a.course[:2]), np.array(a.course[2:])
    fig, ax = plt.subplots(figsize=(6.5, 8))
    ax.add_patch(plt.Rectangle((xlo, ylo), xhi - xlo, yhi - ylo, fill=False, ls='--', color='0.4', label='walker bounds'))
    ax.plot([A[0], B[0]], [A[1], B[1]], color='0.75', lw=6, solid_capstyle='round', zorder=0)
    for P, nm in ((A, 'A'), (B, 'B')):
        ax.plot(*P, 's', ms=10, color='tab:blue')
        ax.text(P[0] + 0.25, P[1], nm, fontsize=14, color='tab:blue', va='center')
    paths = {}
    rob, = ax.plot([], [], 'o', ms=12, color='k', zorder=5)
    leg, = ax.plot([], [], '--', lw=2, color='tab:green', zorder=4)
    arrow = [None]
    ax.set_xlim(xlo - 0.4, xhi + 0.4); ax.set_ylim(ylo - 0.4, yhi + 0.4); ax.set_aspect('equal')
    ax.set_xlabel('x (m, mocap world)'); ax.set_ylabel('y (m)'); ax.grid(alpha=0.3)
    msg_txt = fig.text(0.02, 0.01, '', fontsize=9, wrap=True)
    k = [0]
    while plt.fignum_exists(fig.number):
        if k[0] % 20 == 0:                                               # walk paths every ~2 s
            for name, xy in walk_paths():
                if name not in paths:
                    void = name.startswith('VOID')
                    paths[name], = ax.plot(xy[:, 0], xy[:, 1], lw=1.2, alpha=0.5, color='0.6' if void else 'tab:purple',
                                           ls=':' if void else '-')
        with lock:
            pose = last.get('pose')
        if pose is not None:
            ok, msg, gw = W.course_check(pose)
            p = np.asarray(pose[0])[:2]; yaw = C.yaw_of_R(pose[1])
            col = 'tab:green' if ok else 'tab:red'
            rob.set_data([p[0]], [p[1]]); rob.set_color(col)
            if arrow[0] is not None:
                arrow[0].remove()
            arrow[0] = ax.arrow(p[0], p[1], 0.45 * math.cos(yaw), 0.45 * math.sin(yaw), width=0.04, color=col, zorder=6)
            if ok and gw is not None:                                   # the leg w will walk: robot -> target end (world)
                c_, s_ = math.cos(yaw), math.sin(yaw); G = p + np.array([c_ * gw[0] - s_ * gw[1], s_ * gw[0] + c_ * gw[1]])
                leg.set_data([p[0], G[0]], [p[1], G[1]])
            else:
                leg.set_data([], [])
            ax.set_title(('w: ' + msg.split(':')[0]) if ok else 'CANNOT START', color=col, fontsize=15, fontweight='bold')
            msg_txt.set_text(msg.replace(' -> ', '\n-> '))
        else:
            ax.set_title('no mocap pose yet', color='0.4', fontsize=16)
        k[0] += 1
        plt.pause(0.1)
    ex.shutdown(); th.join(timeout=2.0); n.destroy_node(); rclpy.try_shutdown()


if __name__ == '__main__':
    if os.environ.get('COURSE_VIEW_SNAPSHOT'):                           # test: one frame to a PNG, no window
        matplotlib.use('Agg')
        _show = plt.pause
        cnt = [0]
        def _pause(t):
            cnt[0] += 1
            import time; time.sleep(t)
            if cnt[0] == 25:
                plt.savefig(os.environ['COURSE_VIEW_SNAPSHOT'], dpi=80); plt.close('all')
        plt.pause = _pause
    main()
