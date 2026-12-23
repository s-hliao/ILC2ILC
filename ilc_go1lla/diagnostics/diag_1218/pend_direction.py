"""(12-18) Pendulum G sanity: EXACT model (nominal pole robot, nominal-pole G, policy in the loop, no refit). On the worst pole
segments of a room_c0 walk: GN step (all rows; and pole row only), applied as du; predicted vs realized change of each row group."""
import os, sys, json, math, numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'); sys.path.insert(0, ROOT); os.chdir(ROOT)
from ilc_go1lla import goalstage as GS, boxgn as BG, pendwalk as PW, pendstage as PS, pendG as PG
GS.TASK_KERNEL = True; GS.TASK_SLOW_D = PW.default_config('run').get('slow_d'); GS.TASK_VMAX = PW.default_config('run').get('vmax')
P = sys.argv[1]; wk = PS.PendChainWalker(P, PW.PendCfg()); W, NR, L = 10, PG.NR, 101
C = json.load(open('courses/room_c0.json')); G = np.asarray(C['goals'], np.float32)
st = np.array([C['start'][0], C['start'][1], math.radians(C['start'][2])], np.float32)
prev = np.concatenate([[st[:2]], G[:-1]]); bud = np.array([GS.goal_budget_steps(np.linalg.norm(g - p), 3.0) for g, p in zip(G, prev)])
n = 1200; o = wk.rollout_chain(G, bud, st, n)
th = np.abs(np.degrees(o['th'])); cands = []
for s in range(30, 1000, 50):
    cands.append((th[s:s + L].mean(), s))
GRP = dict(track=[0, 1, 2], stab=[3, 4, 5, 6, 7], pole=[8])
def rows_of(oo, s):
    meas = dict(qpos=np.concatenate([oo['p'], oo['quat'], oo['qj'], oo['th'][:, None]], 1)[s:s + L],
                qvel=np.concatenate([oo['v'], oo['qd'], oo['thd'][:, None]], 1)[s:s + L], a=oo['a'][s:s + L], obs_state=oo['obs_state'][s:s + L])
    gseq = G[np.minimum(oo['gi'][s:s + L], len(G) - 1)]
    return PG.make_G_pend(wk, wk, meas, gseq, W=W, last_a0=oo['a'][s - 1]), meas
for _, s in sorted(cands)[-4:]:
    (rows, Gm), meas = rows_of(o, s)
    Gm = np.nan_to_num(Gm).reshape(len(rows), L, 12)
    for j in range(len(rows) // NR): Gm[j * NR:(j + 1) * NR, :max(0, (j + 1) * W - 25)] = 0
    Gm = Gm.reshape(len(rows), L * 12)
    out = f'segment {s}..{s + L}: mean |theta| {th[s:s + L].mean():.1f} deg, J: ' + ' '.join(f'{k} {np.sum(rows.reshape(-1, NR)[:, v] ** 2):.3f}' for k, v in GRP.items())
    for which in ('all rows', 'pole row only'):
        keep = np.ones(NR, bool) if which == 'all rows' else np.eye(NR, dtype=bool)[8]
        mask = np.tile(keep, len(rows) // NR)
        Gk, rk = Gm[mask], rows[mask]; N = Gk.T @ Gk; lam = 0.05 * np.trace(N) / (L * 12)
        dstar, _ = BG.box_gn(Gk, rk, lam, meas['a'].astype(np.float64), b=1.0, N=N)
        du = (0.5 * dstar).reshape(L, 12); du *= min(1, 0.03 / max(np.sqrt(np.mean(du ** 2)), 1e-12))
        pred = (Gm @ du.ravel()).reshape(-1, NR)
        dU = np.zeros((n, 12), np.float32); dU[s:s + L] = du
        o1 = wk.rollout_chain(G, bud, st, n, du=dU)
        (rows1, _), _ = rows_of(o1, s)
        act = (rows1 - rows).reshape(-1, NR); R0 = rows.reshape(-1, NR)
        out += f'\n   [{which}] ' + ' | '.join(f'{k}: dJ pred {np.sum((R0[:, v] + pred[:, v]) ** 2) - np.sum(R0[:, v] ** 2):+.3f} real {np.sum((R0[:, v] + act[:, v]) ** 2) - np.sum(R0[:, v] ** 2):+.3f} corr {np.corrcoef(pred[:, v].ravel(), act[:, v].ravel())[0, 1]:+.2f}' for k, v in GRP.items())
    print(out, flush=True)
