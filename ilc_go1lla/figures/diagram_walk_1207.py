"""diagram_walk_1207.py (2026-12-07): diagram video of goal walks side by side (inspect_quad_falls_1207.py trajectories, same goal, same start).
Per panel, three views in the WALK frame (x toward the goal):
  top: top-down -- the straight reference to the goal (dashed), the trunk path so far, the trunk outline and the four feet;
  middle: rear view (looking along the walk) -- the trunk box and the legs (hip-knee-foot; left legs blue, right legs orange) over the
          foam slab (tan; a foot below its surface has sunk into the foam), so a sideways tip-over is visible;
  bottom: trunk roll (deg) against time, the fall threshold (45 deg tilt) dashed.
Half speed: 25 fps, one frame per 20 ms control step. A walk that falls is frozen 0.4 s after the fall with FELL.
    python figures/diagram_walk_1207.py --panel NPZ WALK_INDEX "LABEL" [--panel ...] --title T --note N --out X.mp4"""
import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Polygon, Circle, Rectangle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import mujoco                                                     # noqa: E402
from ilc_go1lla import walkenv as WE                              # noqa: E402
FF = '/home/henry/miniconda3/envs/f1t/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2'
plt.rcParams['animation.ffmpeg_path'] = FF
ap = argparse.ArgumentParser()
ap.add_argument('--panel', nargs=3, action='append', required=True); ap.add_argument('--title', default='')
ap.add_argument('--note', default=''); ap.add_argument('--out', required=True); ap.add_argument('--tmax', type=float, default=0)
ap.add_argument('--trace', default='roll', choices=['roll', 'dist'])
a = ap.parse_args()
env = WE.make_env(); m = env.mj_model; d = mujoco.MjData(m)
LEGS = ['FR', 'FL', 'RR', 'RL']
BID = {L: (m.body(L + '_hip').id, m.body(L + '_thigh').id, m.body(L + '_calf').id) for L in LEGS}
from mujoco_playground._src.locomotion.go1 import go1_constants as C   # noqa: E402
SID = [m.site(s).id for s in C.FEET_SITES]
BOX = np.array([[sx * 0.188, sy * 0.047, sz * 0.057] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def skeleton(qj):
    d.qpos[:] = 0; d.qpos[3] = 1.0; d.qpos[7:] = qj; mujoco.mj_kinematics(m, d)
    return np.stack([np.stack([d.xpos[BID[L][0]], d.xpos[BID[L][1]], d.xpos[BID[L][2]], d.site_xpos[SID[i]]]) for i, L in enumerate(LEGS)])  # (4,3,3)


P = []
for f, i, lab in a.panel:
    Z = np.load(f); i = int(i)
    g = Z['goals'][i]; yaw = np.arctan2(g[1], g[0]); c, s = np.cos(yaw), np.sin(yaw); Rw = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    p, q, qj = Z['p'][i], Z['quat'][i], Z['qj'][i]; kf = int(Z['fall'][i]); n = len(p)
    sk, tr = [], []
    for k in range(n):
        R = quat_R(q[k]); w = (skeleton(qj[k]) @ R.T + p[k]) @ Rw.T; sk.append(w); tr.append((BOX @ R.T + p[k]) @ Rw.T)
    w_ = q[:, 0]; x_ = q[:, 1]; y_ = q[:, 2]; z_ = q[:, 3]
    roll = np.degrees(np.arctan2(2 * (w_ * x_ + y_ * z_), 1 - 2 * (x_ * x_ + y_ * y_)))
    pw = p @ Rw.T
    end = n if kf < 0 else min(n, kf + 8)
    dist = np.linalg.norm(p[:, :2] - g[None, :2], axis=1)
    P.append(dict(dist=dist, lab=lab, sk=np.array(sk), tr=np.array(tr), roll=roll, pw=pw, kf=kf, end=end, L=float(np.linalg.norm(g)),
                  v=np.hypot(Z['v'][i][:, 0], Z['v'][i][:, 1])))
T = max(p['end'] for p in P)
if a.tmax:
    T = min(T, int(a.tmax / 0.02))
n = len(P)
fig = plt.figure(figsize=(4.8 * n, 9.0), dpi=100)
gs = fig.add_gridspec(3, n, height_ratios=[1.2, 2.0, 0.9], hspace=0.30, wspace=0.12, left=0.06, right=0.98, top=0.90, bottom=0.09)
H = []
for j, p in enumerate(P):
    a1 = fig.add_subplot(gs[0, j]); a1.set_aspect('equal'); ymx = max(0.38, max(np.abs(q['pw'][:q['end'], 1]).max() for q in P) + 0.25); a1.set_xlim(-0.3, max(p['L'] + 0.4, max(q['pw'][:q['end'], 0].max() for q in P) + 0.3)); a1.set_ylim(-ymx, ymx)
    a1.plot([0, p['L']], [0, 0], '--', color='0.5', lw=1); a1.add_patch(Circle((p['L'], 0), 0.20, fc='#1a9850', alpha=0.12, ec='#1a9850', lw=1.5))
    a1.text(p['L'], 0.23, 'arrival zone (20 cm)', ha='center', fontsize=8, color='#1a9850'); a1.set_title(p['lab'], fontsize=11); a1.tick_params(labelsize=7)
    a1.set_xlabel('along the walk (m)', fontsize=8)
    path, = a1.plot([], [], color='#2c7fb8', lw=1.6); body1 = Polygon(np.zeros((4, 2)), closed=True, fc='#9ecae1', ec='k', lw=0.8); a1.add_patch(body1)
    feet1, = a1.plot([], [], 'o', color='k', ms=3)
    a2 = fig.add_subplot(gs[1, j]); a2.set_aspect('equal'); a2.tick_params(labelsize=7); a2.set_xlabel('sideways (m), looking along the walk', fontsize=8)
    slab = Rectangle((-5, -0.12), 10, 0.12, fc='#e6c79c', ec='none', zorder=0); a2.add_patch(slab)
    a2.axhline(0, color='#b07d3b', lw=1, zorder=1)
    body2 = Polygon(np.zeros((4, 2)), closed=True, fc='#9ecae1', ec='k', lw=1.0, zorder=4); a2.add_patch(body2)
    legs = [a2.plot([], [], '-o', color=('#2166ac' if L in ('FL', 'RL') else '#d6604d'), lw=2.2, ms=3.5, zorder=3 if L[0] == 'F' else 2,
                    alpha=1.0 if L[0] == 'F' else 0.5)[0] for L in LEGS]
    a2.text(0.98, 0.02, 'left legs blue, right legs orange\nrear legs faded; tan = foam', transform=a2.transAxes, ha='right',
            va='bottom', fontsize=7.5, color='0.3')
    info = a2.text(0.02, 0.97, '', transform=a2.transAxes, va='top', fontsize=7.5, family='monospace')
    fell = a2.text(0.5, 0.55, '', transform=a2.transAxes, ha='center', fontsize=26, color='#e41a1c', weight='bold')
    a3 = fig.add_subplot(gs[2, j]); a3.set_xlim(0, T * 0.02); a3.tick_params(labelsize=7); a3.set_xlabel('time (s)', fontsize=8)
    if a.trace == 'roll':
        a3.set_ylim(-60, 60); a3.axhline(45, ls='--', color='#e41a1c', lw=0.8); a3.axhline(-45, ls='--', color='#e41a1c', lw=0.8)
        a3.axhline(0, color='0.7', lw=0.6)
        if j == 0:
            a3.set_ylabel('trunk roll (deg)', fontsize=8)
    else:
        a3.set_ylim(0, 1.05); a3.axhline(0.2, ls='--', color='#1a9850', lw=0.9); a3.text(0.05, 0.22, 'arrival (20 cm)', fontsize=7, color='#1a9850')
        if j == 0:
            a3.set_ylabel('distance to goal (m)', fontsize=8)
    rl, = a3.plot([], [], color='#2c7fb8', lw=1.4); cur = a3.axvline(0, color='k', lw=0.7)
    H.append(dict(a2=a2, path=path, body1=body1, feet1=feet1, body2=body2, legs=legs, info=info, fell=fell, rl=rl, cur=cur))
fig.suptitle(a.title, fontsize=12.5, y=0.985)
if a.note:
    fig.text(0.5, 0.01, a.note, ha='center', va='bottom', fontsize=9, color='0.25', wrap=True)


def hull2(pts):
    from scipy.spatial import ConvexHull
    return pts[ConvexHull(pts).vertices]


def draw(k):
    for p, h in zip(P, H):
        kk = min(k, p['end'] - 1)
        h['path'].set_data(p['pw'][:kk + 1, 0], p['pw'][:kk + 1, 1])
        tr = p['tr'][kk]; h['body1'].set_xy(hull2(tr[:, :2])); h['body2'].set_xy(hull2(tr[:, [1, 2]]))
        sk = p['sk'][kk]; h['feet1'].set_data(sk[:, 3, 0], sk[:, 3, 1])
        for L, ln in enumerate(h['legs']):
            ln.set_data(sk[L, :, 1], sk[L, :, 2])
        cy = p['pw'][kk, 1]; h['a2'].set_xlim(cy - 0.45, cy + 0.45); h['a2'].set_ylim(-0.12, 0.48)
        st = 'FELL' if (p['kf'] >= 0 and kk >= p['kf']) else ''
        h['fell'].set_text(st)
        h['info'].set_text(f"t {kk * 0.02:4.2f} s  speed {p['v'][kk]:.2f} m/s roll {p['roll'][kk]:+5.1f} deg  to goal {100 * p['dist'][kk]:3.0f} cm")
        h['rl'].set_data(np.arange(kk + 1) * 0.02, (p['roll'] if a.trace == 'roll' else p['dist'])[:kk + 1]); h['cur'].set_xdata([kk * 0.02])
    return []


anim = animation.FuncAnimation(fig, draw, frames=list(range(T)), blit=False)
anim.save(a.out, writer=animation.FFMpegWriter(fps=25, bitrate=2400, codec='libx264', extra_args=['-pix_fmt', 'yuv420p']))
print('saved', a.out)
