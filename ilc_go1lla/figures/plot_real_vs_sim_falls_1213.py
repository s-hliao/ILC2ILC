"""plot_real_vs_sim_falls_1213.py (2026-12-13): the 8 REAL foam walks (runs/hw/goal_vel2_foam_zs, nominal vel2_s0, 11-2x) vs the
same goals in sim on the fitted foam, for the nominal walker and the light-DR (ck026) and heavy-DR (A3) walkers.
Roll, pitch, speed toward goal, yaw rate vs time; x = fall / abort. Writes <out>.png and <out>.json."""
import argparse, glob, json, os, sys
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ilc_go1lla import srb as S, goalstage as GS, goalwalk as GW   # noqa: E402
from ilc_go1lla.zeroshot_cases import parse_case                               # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument('--case', default='foamE:0.1,0.05,2.0'); ap.add_argument('--out', required=True)
a = ap.parse_args()
NETS = [('nominal (no DR)', 'runs/goalwalk/L_vel2_s0/params.pkl'), ('light DR (ck026)', 'runs/goalwalk/A3ck/s00026214400/params.pkl'),
        ('heavy DR (A3)', 'runs/goalwalk/L_ax_A3_motors/params.pkl')]
plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#E6E6E6'})


def sig(p, quat, v, goal):
    R = np.stack([np.asarray(S.quat_R(q)) for q in quat])
    roll = np.degrees(np.arctan2(R[:, 2, 1], R[:, 2, 2])); pitch = np.degrees(-np.arcsin(np.clip(R[:, 2, 0], -1, 1)))
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0]); dw = goal[None] - p[:, :2]
    gb = np.stack([np.cos(yaw) * dw[:, 0] + np.sin(yaw) * dw[:, 1], -np.sin(yaw) * dw[:, 0] + np.cos(yaw) * dw[:, 1]], 1)
    b = np.arctan2(gb[:, 1], gb[:, 0]); vb = np.einsum('kji,kj->ki', R, v[:, :3])
    return dict(roll=roll, pitch=pitch, vgoal=vb[:, 0] * np.cos(b) + vb[:, 1] * np.sin(b), wz=v[:, 5], d=np.linalg.norm(dw, axis=1))


real = []
for f in sorted(glob.glob('runs/hw/goal_vel2_foam_zs/walks/walk_*.npz')):
    d = np.load(f, allow_pickle=True); m = json.loads(str(d['meta']))
    g = np.asarray(d['goal'], np.float32); s = sig(d['p'], d['quat'], d['v'], g)   # v: world lin + body ang (as the sim)
    s['t'] = d['t'] - d['t'][0]; s['fell'] = 'abort' in m; s['goal'] = g; real.append(s)
sims = {}
for name, pp in NETS:
    W = GS.GoalSimWalker(pp, 'vel2', **parse_case(a.case)); KIN = S.LegKin(W.env.mj_model); L = []
    for r in real:
        n = GS.walk_steps(r['goal'], 10); o = W.rollout(r['goal'], n); kf = S.fall_index_feet(o, KIN)
        e = n if kf is None else kf + 1
        s = sig(o['p'][:e], o['quat'][:e], o['v'][:e], r['goal']); s['t'] = np.arange(e) * 0.02; s['fell'] = kf is not None; L.append(s)
    sims[name] = L
cols = [('real robot, nominal', real)] + [(f'sim fitted foam, {k}', v) for k, v in sims.items()]
fig, axs = plt.subplots(4, len(cols), figsize=(2.3 * len(cols), 6.2), sharex=True, sharey='row', squeeze=False)
cm = plt.get_cmap('viridis')
for j, (title, L) in enumerate(cols):
    for i, s in enumerate(L):
        c = cm(i / 7)
        for r, k in enumerate(['roll', 'pitch', 'vgoal', 'wz']):
            axs[r, j].plot(s['t'], s[k], color=c, lw=0.8)
            if s['fell']:
                axs[r, j].plot(s['t'][-1], s[k][-1], 'x', color='#D55E00', ms=5, mew=1.5)
    nf = sum(s['fell'] for s in L)
    axs[0, j].set_title(f'{title}\n{nf}/8 fall', fontsize=7)
for r, lab in enumerate(['roll (deg)', 'pitch (deg)', 'speed to goal (m/s)', 'yaw rate (rad/s)']):
    axs[r, 0].set_ylabel(lab)
for j in range(len(cols)):
    axs[-1, j].set_xlabel('time (s)')
for i, s in enumerate(real):
    axs[0, 0].plot([], [], color=cm(i / 7), label=f'goal bearing {np.degrees(np.arctan2(s["goal"][1], s["goal"][0])):+.0f}°')
axs[0, 0].legend(fontsize=5, frameon=False, loc='lower left')
fig.suptitle('Same 8 goals (1 m, every 45°): real foam vs the sim foam. x = fall', fontsize=8); fig.tight_layout()
fig.savefig(a.out + '.png', dpi=200)
J = {t: [dict(bearing=round(float(np.degrees(np.arctan2(s['goal'][1] if 'goal' in s else real[i]['goal'][1], (s['goal'] if 'goal' in s else real[i]['goal'])[0]))), 0),
              fell=bool(s['fell']), t_end=round(float(s['t'][-1]), 2), roll_end=round(float(s['roll'][-1]), 1), pitch_end=round(float(s['pitch'][-1]), 1),
              d_end=round(float(s['d'][-1]), 2)) for i, s in enumerate(L)] for t, L in cols}
json.dump(J, open(a.out + '.json', 'w'), indent=1)
for t, L in J.items():
    print(t); [print('  ', x) for x in L]
