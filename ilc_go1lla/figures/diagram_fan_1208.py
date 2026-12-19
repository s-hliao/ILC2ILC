"""diagram_fan_1208.py (2026-12-08): all walks of an inspect npz at once, top-down, one panel per policy (same 48 goals, same start).
Each walk's trunk path grows in time; a walk that falls turns red and gets an X at the fall point; goals are circles (20 cm arrival zone),
filled green once the walk reaches them upright. Counters: fallen / arrived so far. 25 fps = half speed.
    python figures/diagram_fan_1208.py --panel NPZ "LABEL" [--panel ...] --title T --note N --out X.mp4"""
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Circle
FF = '/home/henry/miniconda3/envs/f1t/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2'
plt.rcParams['animation.ffmpeg_path'] = FF
ap = argparse.ArgumentParser(); ap.add_argument('--panel', nargs=2, action='append', required=True)
ap.add_argument('--title', default=''); ap.add_argument('--note', default=''); ap.add_argument('--out', required=True)
a = ap.parse_args()
P = []
for f, lab in a.panel:
    d = np.load(f); p = d['p'][:, :, :2] - d['p'][:, :1, :2]; g = d['goals']; fall = d['fall']
    dist = np.linalg.norm(p - g[:, None, :], axis=2)
    arr = np.array([np.argmax(dist[i] < 0.2) if (dist[i] < 0.2).any() else 10 ** 6 for i in range(len(g))])
    P.append(dict(p=p, g=g, fall=fall, arr=arr, lab=lab))
T = P[0]['p'].shape[1]
fig, axs = plt.subplots(1, len(P), figsize=(4.6 * len(P), 5.4))
fig.suptitle(a.title, fontsize=11); fig.text(0.5, 0.015, a.note, ha='center', fontsize=8, color='0.3')
art = []
for ax, q in zip(axs, P):
    ax.set_aspect('equal'); ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.4, 1.4); ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
    ax.set_xlabel('x (m)', fontsize=8); ax.tick_params(labelsize=7); ax.plot(0, 0, 'ks', ms=5)
    circ = [ax.add_patch(Circle(gg, 0.2, fc='none', ec='0.6', lw=0.8)) for gg in q['g']]
    lines = [ax.plot([], [], '-', lw=1.0, color='tab:blue')[0] for _ in q['g']]
    xs = [ax.plot([], [], 'x', color='tab:red', ms=9, mew=2.2)[0] for _ in q['g']]
    ax.set_title(q['lab'], fontsize=9)
    txt = ax.text(0.02, 0.98, '', transform=ax.transAxes, va='top', fontsize=9, family='monospace')
    art.append((q, circ, lines, xs, txt))
HOLD = 40
def upd(k):
    k = min(k, T - 1); out = []
    for q, circ, lines, xs, txt in art:
        nf = na = 0
        for i in range(len(q['g'])):
            fk = q['fall'][i]; end = k if (fk < 0 or k < fk) else fk
            lines[i].set_data(q['p'][i, :end + 1, 0], q['p'][i, :end + 1, 1])
            if 0 <= fk <= k:
                nf += 1; lines[i].set_color('tab:red'); xs[i].set_data([q['p'][i, fk, 0]], [q['p'][i, fk, 1]])
            else:
                lines[i].set_color('tab:blue'); xs[i].set_data([], [])
            if q['arr'][i] <= k and not (0 <= fk <= k):
                na += 1; circ[i].set_facecolor((0.2, 0.7, 0.3, 0.35))
            else:
                circ[i].set_facecolor('none')
        txt.set_text(f't = {k * 0.02:4.2f} s\nfallen  {nf:2d} / {len(q["g"])}\nat goal {na:2d} / {len(q["g"])}')
        out += lines + xs + circ + [txt]
    return out
an = animation.FuncAnimation(fig, upd, frames=T + HOLD, interval=40, blit=False)
an.save(a.out, writer=animation.FFMpegWriter(fps=25, bitrate=2400), dpi=110)
print('wrote', a.out)
