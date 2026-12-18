"""(12-18) Is each margin's response to a correction LINEAR (=> predictable by any linear model) through the tip-over?
Payload sim falls; direction = the nominal-model balance step (as direction_check.py); applied at scales -1, -0.5, +0.5, +1.
Per 10-step window before the fall: fit d(margin) = k * scale (through 0); R^2 (uncentred) = linearity. Window 6 = last 0.2 s."""
import sys, json, math, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts'); sys.path.insert(0, S := '/tmp/claude-1009/-home-henry-ilc-ws/7d0b8e2b-7de4-4a0e-8e5f-5066c296f188/scratchpad/metrics')
from common import traj_metrics
from stabmetrics import NAMES
from ilc_go1lla import srb as SR, goalstage as GS, boxgn as BG, fullbody5 as FB
from zeroshot_cases import parse_case
GS.TASK_KERNEL = True
GS.TASK_SLOW_D = GS.GW.default_config('run').get('slow_d'); GS.TASK_VMAX = GS.GW.default_config('run').get('vmax', GS.GW.VMAX)
P = 'runs/goalwalk/run_full_lambda/lightF_s0.pkl'
wk = GS.ChainSimWalker(P, 'run', **parse_case('fricE:0.6,1.8,0.4,0.10'))
nom = GS.GoalSimWalker(P, 'run'); M = nom.env.mj_model; FSI = np.asarray(nom.env._feet_site_id); KIN = SR.LegKin(M)
W, NR, L = 10, 9, 61; BAL = [3, 4, 6, 7, 8]; SC = (-1.0, -0.5, 0.5, 1.0)
R2 = {nm: [[] for _ in range(6)] for nm in NAMES}; FALLS = []
segs = 0
for cf in ('courses/room_c0.json', 'courses/room_rev_c0.json'):
    C = json.load(open(cf)); G = np.asarray(C['goals'], np.float32)
    for rep in range(5):
        if segs >= 8: break
        st = np.array(C['start'][:3], np.float32); st[2] = math.radians(C['start'][2])
        jr = np.random.default_rng(10_000 + rep); st[:2] += jr.uniform(-0.03, 0.03, 2); st[2] += math.radians(jr.uniform(-3, 3))
        prev = np.concatenate([[st[:2]], G[:-1]]); bud = np.array([GS.goal_budget_steps(np.linalg.norm(g - p), 3.0) for g, p in zip(G, prev)])
        n = int(np.ceil((bud.sum() + 10) / 500) * 500)
        o = wk.rollout_chain(G, bud, st, n, hold_n=0, seed=rep)
        done = np.where(o['gi'] >= len(G))[0]; end = int(done[0]) if len(done) else n
        kf = SR.fall_index_feet({k: v[:end] for k, v in o.items()}, KIN)
        if kf is None or kf - L + 1 < 30: continue
        s = kf - L + 1; segs += 1
        meas = dict(qpos=np.concatenate([o['p'], o['quat'], o['qj']], 1)[s:s + L], qvel=np.concatenate([o['v'], o['qd']], 1)[s:s + L],
                    a=o['a'][s:s + L], obs_state=o['obs_state'][s:s + L])
        gseq = G[np.minimum(np.asarray(o['gi'][s:s + L]), len(G) - 1)].astype(np.float32)
        rows, Gm = FB.make_G_fb(nom, meas, gseq, W=W, row_fn_for=GS.task_row_fn, nr=NR, last_a0=o['a'][s - 1], cp=True)
        rows = np.array(rows, np.float64).reshape(6, NR); Gm = np.nan_to_num(np.array(Gm, np.float64)).reshape(6, NR, L, 12)
        for j in range(6): Gm[j, :, :max(0, (j + 1) * W - 25)] = 0
        keep = np.zeros(NR, bool); keep[BAL] = True
        rB = rows[:, keep].ravel(); GB = Gm[:, keep].reshape(-1, L * 12); N = GB.T @ GB; lam = 0.05 * np.trace(N) / (L * 12)
        dstar, _ = BG.box_gn(GB, rB, lam, o['a'][s:s + L].astype(np.float64), b=1.0, N=N)
        du = (0.5 * dstar).reshape(L, 12); du *= min(1, 0.03 / max(np.sqrt(np.mean(du ** 2)), 1e-12))
        X0 = traj_metrics(M, FSI, o['p'][s:s + L], o['quat'][s:s + L], o['qj'][s:s + L])[1:].reshape(6, W, -1).mean(1)
        dX, kfs = [], []
        for sc in SC:
            dU = np.zeros((n, 12), np.float32); dU[s:s + L] = sc * du
            o1 = wk.rollout_chain(G, bud, st, n, du=dU, hold_n=0, seed=rep)
            kfs.append(SR.fall_index_feet({k: v[:end] for k, v in o1.items()}, KIN))
            dX.append(traj_metrics(M, FSI, o1['p'][s:s + L], o1['quat'][s:s + L], o1['qj'][s:s + L])[1:].reshape(6, W, -1).mean(1) - X0)
        dX = np.array(dX); sv = np.array(SC)                       # (4 scales, 6 windows, 5 metrics)
        line = f'{cf[8:-5]} rep{rep} fall at {kf}; perturbed falls {kfs}'
        for i, nm in enumerate(NAMES):
            r2w = []
            for w in range(6):
                y = dX[:, w, i]; k = (sv @ y) / (sv @ sv); res = y - k * sv
                r2 = 1 - (res @ res) / max(y @ y, 1e-15); R2[nm][w].append(r2); r2w.append(r2)
            line += f'\n   {nm:5s} R^2 by window (-1.2 s .. fall): ' + ' '.join(f'{v:+.2f}' for v in r2w)
        print(line, flush=True)
print(f'\nSUMMARY ({segs} payload falls): median linearity R^2 per window (window 6 = last 0.2 s before the fall)')
for nm in NAMES:
    print(f'   {nm:5s} ' + ' '.join(f'w{w+1} {np.median(R2[nm][w]):+.2f}' for w in range(6)), flush=True)
