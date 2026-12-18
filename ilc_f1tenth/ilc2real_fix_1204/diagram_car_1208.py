#!/usr/bin/env python3
"""diagram_car_1208.py (2026-12-08: = diagram_car_1207.py drawing the TRUE state __xt when saved; a stopped run is labelled as ended by the old spin rule)
diagram_car_1207.py (2026-12-07): diagram video of car sim runs side by side (inspect_car_1207.py trajectories), same car, same start.
Each panel: the plan (grey), the path so far coloured by |sideslip| (0-90 deg), the car as a box with its heading and velocity arrow
(the angle between them is the sideslip), a red cross where a run spins out; underneath, speed (colour of the panel) vs the plan's
speed at the same place (dashed). Real time at 20 fps (stride 2 control periods of 25 ms).
    python diagram_car_1207.py --panel NPZ KEY "LABEL" --panel NPZ KEY "LABEL" --title T --out X.mp4 [--zoom x0 x1 y0 y1]"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Polygon
from matplotlib.collections import LineCollection
import imageio_ffmpeg
plt.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
ap = argparse.ArgumentParser()
ap.add_argument('--panel', nargs=3, action='append', required=True); ap.add_argument('--title', default='')
ap.add_argument('--out', required=True); ap.add_argument('--stride', type=int, default=2); ap.add_argument('--zoom', type=float, nargs=4)
ap.add_argument('--note', default=''); ap.add_argument('--plan', default='mocap_figfast_b0_free')
a = ap.parse_args()
DT = 0.025
P = []
for f, key, lab in a.panel:
    Z = np.load(f); x = Z[key + '__xt'] if key + '__xt' in Z.files else Z[key + '__x']; idx = Z[key + '__idx']
    pxy = Z['plan_xy']; N = len(pxy)
    seg = np.diff(pxy, axis=0, append=pxy[:1]); ds = np.linalg.norm(seg, axis=1)
    P.append(dict(x=x, idx=idx % N, failed=bool(Z[key + '__failed']), lab=lab, pxy=pxy,
                  beta=np.degrees(np.arctan2(x[:, 4], x[:, 3])), v=np.hypot(x[:, 3], x[:, 4])))
sys_path = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, sys_path)
os.environ['F1T_PLANS'] = sys_path + '/plans_nom06'; os.environ['F1T_MU'] = '0.6'
import bank
_z = np.asarray(bank.load_bank([a.plan])[0]['z']); VPLAN = np.hypot(_z[:, 2], _z[:, 3])
for p in P:
    p['vp'] = VPLAN[p['idx'] % len(VPLAN)]
T = max(len(p['x']) for p in P); frames = range(0, T, a.stride)
n = len(P)
fig = plt.figure(figsize=(5.0 * n + 0.8, 7.4), dpi=110)
gs = fig.add_gridspec(2, n + 1, height_ratios=[3.4, 1.0], width_ratios=[1] * n + [0.04], hspace=0.12, wspace=0.10,
                      left=0.04, right=0.95, top=0.90, bottom=0.10)
CAR = np.array([[0.27, 0.14], [0.27, -0.14], [-0.27, -0.14], [-0.27, 0.14]])
cmap = plt.get_cmap('magma_r'); norm = plt.Normalize(0, 90)
H = []
vmax = max(4.0, max(p['v'].max() for p in P) * 1.08)
for j, p in enumerate(P):
    ax = fig.add_subplot(gs[0, j]); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    ax.plot(p['pxy'][:, 0], p['pxy'][:, 1], color='0.8', lw=7, solid_capstyle='round', zorder=0)
    ax.plot(p['pxy'][:, 0], p['pxy'][:, 1], color='0.45', lw=0.8, ls='--', zorder=1)
    allxy = np.concatenate([p['pxy']] + [q['x'][:, :2] for q in P])
    m = 0.4
    if a.zoom:
        ax.set_xlim(a.zoom[0], a.zoom[1]); ax.set_ylim(a.zoom[2], a.zoom[3])
    else:
        ax.set_xlim(allxy[:, 0].min() - m, allxy[:, 0].max() + m); ax.set_ylim(allxy[:, 1].min() - m, allxy[:, 1].max() + m)
    ax.set_title(p['lab'], fontsize=11)
    lc = LineCollection([], cmap=cmap, norm=norm, linewidths=2.2, zorder=2); ax.add_collection(lc)
    car = Polygon(CAR, closed=True, fc='#2c7fb8', ec='k', lw=0.8, zorder=4); ax.add_patch(car)
    arr = ax.annotate('', xy=(0, 0), xytext=(0, 0), arrowprops=dict(arrowstyle='->', color='#d95f02', lw=1.8), zorder=5)
    cross, = ax.plot([], [], 'x', color='#e41a1c', ms=18, mew=3.5, zorder=6)
    bx = fig.add_subplot(gs[1, j]); t = np.arange(len(p['x'])) * DT
    bx.plot(t, p['vp'], color='0.35', lw=1.0, ls='--', label='plan speed here')
    vline, = bx.plot([], [], color='#2c7fb8', lw=1.6, label='car speed')
    bx.set_xlim(0, T * DT); bx.set_ylim(0, vmax); bx.set_xlabel('time (s)', fontsize=9)
    if j == 0:
        bx.set_ylabel('speed (m/s)', fontsize=9); bx.legend(fontsize=8, loc='upper left', ncol=2, frameon=False)
    bx.tick_params(labelsize=8); cur = bx.axvline(0, color='k', lw=0.8)
    txt = bx.set_title('', fontsize=9, family='monospace', loc='left')
    H.append(dict(lc=lc, car=car, arr=arr, txt=txt, cross=cross, vline=vline, cur=cur))
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
cb = fig.colorbar(sm, cax=fig.add_subplot(gs[0, n])); cb.set_label('|sideslip| (deg)', fontsize=9)
fig.suptitle(a.title, fontsize=13, y=0.985)
if a.note:
    fig.text(0.5, 0.012, a.note, ha='center', va='bottom', fontsize=9, color='0.25')


def draw(k):
    for p, h in zip(P, H):
        kk = min(k, len(p['x']) - 1); x = p['x']
        pts = x[:kk + 1, :2]
        if kk > 1:
            segs = np.stack([pts[:-1], pts[1:]], 1); h['lc'].set_segments(segs); h['lc'].set_array(np.abs(p['beta'][1:kk + 1]))
        c, s = np.cos(x[kk, 2]), np.sin(x[kk, 2]); R = np.array([[c, -s], [s, c]])
        h['car'].set_xy(CAR @ R.T + x[kk, :2])
        vw = R @ x[kk, 3:5]; h['arr'].xy = tuple(x[kk, :2] + 0.25 * vw); h['arr'].set_position(tuple(x[kk, :2]))
        done = k >= len(p['x']) - 1
        if done and p['failed']:
            h['cross'].set_data([x[-1, 0]], [x[-1, 1]]); h['car'].set_fc('#e41a1c')
        status = 'ENDED' if (done and p['failed']) else ('finished' if done else '')
        h['txt'].set_text(f"t {kk * DT:5.2f} s   speed {p['v'][kk]:.2f} m/s (plan {p['vp'][kk]:.2f})   slip {abs(p['beta'][kk]):4.1f} deg  {status}")
        h['vline'].set_data(np.arange(kk + 1) * DT, p['v'][:kk + 1]); h['cur'].set_xdata([kk * DT])
    return []


anim = animation.FuncAnimation(fig, draw, frames=list(frames), blit=False)
anim.save(a.out, writer=animation.FFMpegWriter(fps=int(round(1 / (DT * a.stride))), bitrate=2400, codec='libx264',
                                                extra_args=['-pix_fmt', 'yuv420p']))
print('saved', a.out)
