"""plot_falls_1213.py (2026-12-13): pictures of the walker's falls from inspect_quad_falls_1207.py's saved walks (<dir>/<tag>.npz).
    python figures/plot_falls_1213.py --dir runs/inspect1213/ck026_fit_prog --tags zs it4 --labels "zero-shot" "after stage" \
        --title "light-DR walker (ck026), fitted foam" --out results/falls_1213/ck026_fit_prog
Writes <out>_map.png (top-down walks, fall points), <out>_anatomy.png (signals vs time, falls coloured, non-falls grey band),
<out>_gait.png (foot contact + torque-limit raster of the last 2 s before example falls) and <out>_stats.json."""
import argparse, json, os, sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from ilc_go1lla import goalwalk as GW, srb as S                       # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--dir', required=True); ap.add_argument('--tags', nargs='+', required=True)
ap.add_argument('--labels', nargs='+', required=True); ap.add_argument('--title', default='')
ap.add_argument('--out', required=True)
a = ap.parse_args(); os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
DT = 0.02
FALL_C, OK_C, GOAL_C = '#D55E00', '#8C8C8C', '#0072B2'
FEET = ['FR', 'FL', 'RR', 'RL']
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                     'grid.color': '#E6E6E6', 'grid.linewidth': 0.5, 'lines.linewidth': 1.0})

env = GW.GoalWalker(config=GW.default_config('vel2'))
KIN = S.LegKin(env.mj_model)
FR = np.abs(np.asarray(env.mj_model.actuator_forcerange)[:, 1])


def Rq(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def signals(D, i):
    """Per-step signals of walk i, cut at its fall (if any)."""
    kf = int(D['fall'][i]); n = len(D['p'][i]) if kf < 0 else kf + 1
    p, qu, qj, v = D['p'][i][:n], D['quat'][i][:n], D['qj'][i][:n], D['v'][i][:n]
    g = D['goals'][i]
    out = {k: [] for k in ('roll', 'pitch', 'h', 'vfwd', 'vstar', 'wz', 'wzstar', 'footz', 'tausat', 'absa')}
    for k in range(n):
        R = Rq(qu[k]); pos, _ = KIN.at(qj[k]); fw = p[k] + (R @ pos.T).T            # feet in the world
        out['roll'].append(np.degrees(np.arctan2(R[2, 1], R[2, 2]))); out['pitch'].append(np.degrees(-np.arcsin(np.clip(R[2, 0], -1, 1))))
        out['h'].append(-(R @ pos.T)[2].min())
        out['footz'].append(fw[:, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0]); dw = g - p[k, :2]
        gb = np.array([np.cos(yaw) * dw[0] + np.sin(yaw) * dw[1], -np.sin(yaw) * dw[0] + np.cos(yaw) * dw[1]])
        d = np.linalg.norm(gb); b = np.arctan2(gb[1], gb[0])
        vb = R.T @ v[k, :3]; wb = v[k, 3:6]                                       # qvel[3:6] is the body-frame angular velocity
        sp = GW.VMAX * min(1, d / GW.SLOW_D) * (d > GW.ARRIVE)
        out['vfwd'].append(vb[0] * np.cos(b) + vb[1] * np.sin(b)); out['vstar'].append(sp)
        out['wz'].append(wb[2]); out['wzstar'].append(np.clip(GW.K_TURN * b, -GW.WZ_MAX, GW.WZ_MAX) * (d > 2 * GW.ARRIVE))
        out['tausat'].append(np.abs(D['tau'][i][k]) >= 0.98 * FR)
        out['absa'].append(np.abs(D['a'][i][k]).mean())
    o = {k: np.asarray(x) for k, x in out.items()}
    o['t'] = np.arange(n) * DT; o['contact'] = np.asarray(D['contact'][i][:n]); o['p'] = p; o['kf'] = kf
    return o


data = {t: np.load(os.path.join(a.dir, f'{t}.npz')) for t in a.tags}
SIG = {t: [signals(D, i) for i in range(len(D['fall']))] for t, D in data.items()}
nt = len(a.tags)

# ---------------- map
fig, axs = plt.subplots(1, nt, figsize=(3.4 * nt, 3.4), squeeze=False)
for j, t in enumerate(a.tags):
    ax = axs[0, j]; D = data[t]; nf = int((D['fall'] >= 0).sum())
    for i, s in enumerate(SIG[t]):
        f = s['kf'] >= 0
        ax.plot(s['p'][:, 0], s['p'][:, 1], color=FALL_C if f else OK_C, lw=1.2 if f else 0.6, alpha=1 if f else 0.6, zorder=3 if f else 2)
        if f:
            ax.plot(*s['p'][-1, :2], marker='x', color=FALL_C, ms=6, mew=1.6, zorder=4)
    ax.scatter(D['goals'][:, 0], D['goals'][:, 1], s=10, facecolor='white', edgecolor=GOAL_C, lw=0.8, zorder=1)
    ax.plot(0, 0, marker='o', color='black', ms=4)
    ax.set_aspect('equal'); ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3); ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
    ax.set_title(f'{a.labels[j]}: {nf}/{len(D["fall"])} walks fall', fontsize=9)
axs[0, 0].plot([], [], color=FALL_C, label='walk that falls (x = fall)'); axs[0, 0].plot([], [], color=OK_C, label='walk that does not fall')
axs[0, 0].scatter([], [], s=10, facecolor='white', edgecolor=GOAL_C, label='goal (1 m away)')
axs[0, 0].legend(loc='lower left', fontsize=6.5, frameon=False)
fig.suptitle(a.title + ': 48 walks from the origin, one per bearing', fontsize=9); fig.tight_layout()
fig.savefig(a.out + '_map.png', dpi=200); plt.close(fig)

# ---------------- anatomy
PANELS = [('roll', 'roll (deg)', None), ('pitch', 'pitch (deg)', None), ('h', 'trunk above lowest foot (m)', 0.12),
          ('vfwd', 'speed toward goal (m/s)', 'vstar'), ('wz', 'yaw rate (rad/s)', 'wzstar'), ('footmin', 'deepest foot centre z (cm)', None),
          ('nsat', 'motors at torque limit', None)]
fig, axs = plt.subplots(len(PANELS), nt, figsize=(3.4 * nt, 1.25 * len(PANELS) + 0.6), sharex=True, squeeze=False)
for j, t in enumerate(a.tags):
    ok = [s for s in SIG[t] if s['kf'] < 0]; fl = [s for s in SIG[t] if s['kf'] >= 0]
    for r, (key, lab, ref) in enumerate(PANELS):
        ax = axs[r, j]
        get = (lambda s: 100 * s['footz'].min(1)) if key == 'footmin' else (lambda s: s['tausat'].sum(1)) if key == 'nsat' else (lambda s: s[key])
        if ok:
            L = min(len(s['t']) for s in ok); M = np.stack([get(s)[:L] for s in ok]); tt = ok[0]['t'][:L]
            ax.fill_between(tt, np.percentile(M, 5, 0), np.percentile(M, 95, 0), color=OK_C, alpha=0.25, lw=0, label='non-falls, 5-95 %')
            ax.plot(tt, np.median(M, 0), color=OK_C, lw=0.8, label='non-falls, median')
        for s in fl:
            y = get(s); ax.plot(s['t'], y, color=FALL_C, lw=0.7, alpha=0.8); ax.plot(s['t'][-1], y[-1], 'x', color=FALL_C, ms=4)
        if isinstance(ref, float):
            ax.axhline(ref, color='black', lw=0.6, ls='--')
        ax.set_ylabel(lab, fontsize=7)
        if r == 0:
            ax.set_title(f'{a.labels[j]} ({len(fl)} falls, red)', fontsize=9)
    axs[-1, j].set_xlabel('time since walk start (s)')
axs[0, 0].plot([], [], color=FALL_C, label='falling walk (x = fall)'); axs[0, 0].legend(fontsize=6, frameon=False, loc='upper left')
fig.suptitle(a.title + ': what the robot does before it falls', fontsize=9); fig.tight_layout()
fig.savefig(a.out + '_anatomy.png', dpi=200); plt.close(fig)

# ---------------- gait raster: the last 2 s of up to 6 falls of the first tag
t0 = a.tags[0]; fl = [s for s in SIG[t0] if s['kf'] >= 0][:6]
if fl:
    fig, axs = plt.subplots(len(fl), 1, figsize=(6.8, 0.9 * len(fl) + 0.6), sharex=True, squeeze=False)
    for r, s in enumerate(fl):
        ax = axs[r, 0]; tt = s['t'] - s['t'][-1]; m = tt >= -2.0
        for f in range(4):
            c = s['contact'][m, f] > 0
            ax.fill_between(tt[m], f - 0.35, f + 0.35, where=c, color='#56B4E9', lw=0, step='mid')
            sat = s['tausat'][m][:, 3 * f:3 * f + 3].any(1)
            ax.scatter(tt[m][sat], np.full(sat.sum(), f), s=4, color='black', marker='|')
        ax.set_yticks(range(4)); ax.set_yticklabels(FEET, fontsize=6); ax.grid(False)
        ax.set_ylabel(f'r{s["roll"][-1]:+.0f}° p{s["pitch"][-1]:+.0f}°', fontsize=6)
    axs[-1, 0].set_xlabel('time before the fall (s)')
    axs[0, 0].set_title(f'{a.title}, {a.labels[0]}: foot contact (blue) and a motor of that leg at its torque limit (|)', fontsize=8)
    fig.tight_layout(); fig.savefig(a.out + '_gait.png', dpi=200); plt.close(fig)

# ---------------- stats: falls vs non-falls at matched times
st = {}
for t in a.tags:
    ok = [s for s in SIG[t] if s['kf'] < 0]; fl = [s for s in SIG[t] if s['kf'] >= 0]
    row = dict(n=len(SIG[t]), falls=len(fl), t_fall=[round(float(s['t'][-1]), 2) for s in fl],
               axis=[('roll' if abs(s['roll'][-1]) > abs(s['pitch'][-1]) else 'pitch') for s in fl],
               roll_at_fall=[round(float(s['roll'][-1]), 1) for s in fl], pitch_at_fall=[round(float(s['pitch'][-1]), 1) for s in fl])
    for lag in (1.0, 0.5, 0.25):                  # each fall at t_fall - lag vs every non-fall at that same time
        F, N = [], []
        for s in fl:
            k = len(s['t']) - 1 - int(lag / DT)
            if k < 5:
                continue
            F.append([abs(s['roll'][k]), abs(s['pitch'][k]), s['h'][k], s['vfwd'][k] - s['vstar'][k], 100 * s['footz'][k].min(), s['tausat'][k].sum(), s['absa'][k]])
            N.append(np.median([[abs(o['roll'][k]), abs(o['pitch'][k]), o['h'][k], o['vfwd'][k] - o['vstar'][k], 100 * o['footz'][k].min(), o['tausat'][k].sum(), o['absa'][k]]
                                for o in ok if len(o['t']) > k], 0))
        if F:
            keys = ['|roll|', '|pitch|', 'h', 'v-v*', 'footz_cm', 'n_sat', '|a|']
            row[f'at_fall_minus_{lag}s'] = dict(falls_median=dict(zip(keys, np.round(np.median(F, 0), 3).tolist())),
                                                nonfalls_same_t=dict(zip(keys, np.round(np.median(N, 0), 3).tolist())))
    row['sat_frac_falls'] = round(float(np.mean([s['tausat'].any(1).mean() for s in fl])), 3) if fl else None
    row['sat_frac_nonfalls'] = round(float(np.mean([s['tausat'].any(1).mean() for s in ok])), 3) if ok else None
    st[t] = row
json.dump(st, open(a.out + '_stats.json', 'w'), indent=1)
print(json.dumps(st, indent=1))
