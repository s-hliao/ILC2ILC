"""(12-15) Same check as model_check.py (stage step applied in the TRUE payload sim, predicted vs actual row change), with the
FULL-BODY nominal G (ilc_go1lla.fullbody), default contacts vs soft contacts. argv: segments to test (default 2)."""
import sys, json, math, time
import numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from ilc_go1lla import srb as S, goalstage as GS, boxgn as BG, fullbody as FB
from zeroshot_cases import parse_case
GS.TASK_KERNEL = True
GS.TASK_SLOW_D = GS.GW.default_config('run').get('slow_d'); GS.TASK_VMAX = GS.GW.default_config('run').get('vmax', GS.GW.VMAX)
P = 'runs/goalwalk/run_full_lambda/lightF_s0.pkl'
real = GS.ChainSimWalker(P, 'run', **parse_case('fricE:0.6,1.8,0.4,0.10')); nom = GS.GoalSimWalker(P, 'run')
W, NR, MAXLAG, BETA, CAP, DELTA = 10, GS.NRS['task'], 25, 0.5, 0.03, 0.05
KEYS = ('p', 'quat', 'qj', 'v', 'qd', 'cmd', 'a', 'contact', 'obs_state', 'tau', 'q_after')
C = json.load(open('courses/room_c0.json')); G = np.asarray(C['goals'], np.float32)
start = np.array(C['start'][:3], np.float32); start[2] = math.radians(C['start'][2])
prev = np.concatenate([[start[:2]], G[:-1]]); budget = np.array([GS.goal_budget_steps(np.linalg.norm(g - p), 3.0) for g, p in zip(G, prev)])
n = int(np.ceil((budget.sum() + 10) / 500) * 500)
out0 = real.rollout_chain(G, budget, start, n, hold_n=0, seed=0)
from ilc_go1lla import srb as _S
_kf = _S.fall_index_feet({k: v[:n] for k, v in out0.items()}, _S.LegKin(real.env.mj_model))
ev = np.where(out0['reach'][:(_kf if _kf is not None else n)])[0]
print('first fall at', _kf, '; reach events before it', len(ev), flush=True)
segs = [(max(ev[-1] + 1 - 25, 0), _kf)]   # ONLY the fall trial: 25 steps before its goal switch .. the fall
GRP = dict(vel=[0, 1], wz=[2], ori=[3, 4], wxy=[6, 7])
MODELS = [('SRB (current)', None), ('FULL-BODY default contact', 'fb'), ('FULL-BODY soft (tc 0.03, margin 0.5 cm)', (0.03, 0.005)), ('FULL-BODY soft (tc 0.03, no margin)', (0.03, 0.0))]
for s, e in segs:
    g = G[int(out0['gi'][min(s + 26, e - 1)])]; nW = min((e - s - 1) // W, 6) if e != _kf else (e - s - 1) // W; n_use = nW * W + 1
    if e == _kf: s = e - n_use; print('   (FALL trial, windows end at the fall)')
    act0 = np.array(S.measured_rows({k: out0[k][s:s + n_use] for k in KEYS}, g, W=W, row_fn=GS.row_fn_for('task', g), nr=NR)).reshape(-1, NR)[:nW]
    print(f'== segment {s}..{s + n_use} ({nW} windows), J now {np.mean(act0 ** 2):.4f}', flush=True)
    for name, kind in MODELS:
        t0 = time.time()
        if kind is None:
            Lb = n_use
            cut = {k: out0[k][s:s + n_use] for k in KEYS}
            rows, Gm = S.make_G(nom, cut, g, W=W, cmd_fn=GS.cmd_fn_for(g), row_fn=GS.row_fn_for('task', g), nr=NR)
        else:
            meas = dict(qpos=np.concatenate([out0['p'], out0['quat'], out0['qj']], 1)[s:s + n_use],
                        qvel=np.concatenate([out0['v'], out0['qd']], 1)[s:s + n_use], a=out0['a'][s:s + n_use], obs_state=out0['obs_state'][s:s + n_use])
            rows, Gm = FB.make_G_fb(nom, meas, g, W=W, row_fn=GS.row_fn_for('task', g), nr=NR, last_a0=out0['a'][s - 1],
                                    soft=None if kind == 'fb' else kind)
        Gm = np.array(Gm, np.float64); rows = np.array(rows, np.float64)
        if not np.all(np.isfinite(Gm)):
            print(f'   [{name}] G has non-finite entries: {np.mean(~np.isfinite(Gm)):.1%}'); Gm = np.nan_to_num(Gm, posinf=0, neginf=0)
        nr = Gm.shape[0] // NR; Gr = Gm.reshape(nr, NR, n_use, 12)
        for j in range(nr): Gr[j, :, :max(0, (j + 1) * W - MAXLAG)] = 0
        Gm = Gr.reshape(Gm.shape); N = Gm.T @ Gm; lam = DELTA * np.trace(N) / (n_use * 12)
        dstar, _ = BG.box_gn(Gm, rows, lam, out0['a'][s:s + n_use].astype(np.float64), b=1.0, N=N)
        du = (BETA * dstar).reshape(n_use, 12); du *= min(1, CAP / max(np.sqrt(np.mean(du ** 2)), 1e-12))
        line = f'   [{name}] ({time.time() - t0:.0f} s, rows match measured {np.abs(rows.reshape(-1, NR)[:nW] - act0).max():.1e})'
        for sc in [0.5, 1]:
            dd = du * sc; pred = (Gm @ dd.ravel()).reshape(nr, NR)[:nW]
            dU = np.zeros((n, 12)); dU[s:s + n_use] = dd
            o1 = real.rollout_chain(G, budget, start, n, du=dU, hold_n=0, seed=0)
            act = np.array(S.measured_rows({k: o1[k][s:s + n_use] for k in KEYS}, g, W=W, row_fn=GS.row_fn_for('task', g), nr=NR)).reshape(-1, NR)[:nW] - act0
            J1 = np.mean((act0 + act) ** 2); Jp = np.mean((act0 + pred) ** 2)
            kf1 = _S.fall_index_feet({k: v[:n] for k, v in o1.items()}, _S.LegKin(real.env.mj_model))
            q1 = o1['quat']; rl = np.degrees(np.arctan2(2 * (q1[:, 0] * q1[:, 1] + q1[:, 2] * q1[:, 3]), 1 - 2 * (q1[:, 1] ** 2 + q1[:, 2] ** 2)))
            line += f'\n      x{sc}: FALL at {kf1} (zero-shot {_kf}); roll at step {_kf}: {rl[_kf]:+.1f} deg'
            q0_ = out0['quat']; tilt0 = np.degrees(np.arccos(np.clip(1 - 2 * (q0_[:, 1] ** 2 + q0_[:, 2] ** 2), -1, 1)))
            line += '\n         per window (measured tilt at window end | tilt rows R02,R12: predicted change / ACTUAL change):'
            for j in range(nW):
                ke = s + (j + 1) * W
                line += f'\n           win {j} tilt {tilt0[ke]:4.1f} | R02 {pred[j,3]:+.3f}/{act[j,3]:+.3f}  R12 {pred[j,4]:+.3f}/{act[j,4]:+.3f}'
            p5, a5 = pred[:, :5].ravel(), act[:, :5].ravel()
            cc = np.corrcoef(p5, a5)[0, 1] if p5.std() > 1e-12 and a5.std() > 1e-12 else float('nan')
            line += f'\n      x{sc}: J {np.mean(act0**2):.4f} -> predicted {Jp:.4f}, ACTUAL {J1:.4f} | all-row corr {cc:+.2f} |act|/|pred| {np.linalg.norm(a5)/max(np.linalg.norm(p5),1e-12):.2f} |'
            for k, ii in GRP.items():
                p, a_ = pred[:, ii].ravel(), act[:, ii].ravel()
                c2 = np.corrcoef(p, a_)[0, 1] if p.std() > 1e-12 and a_.std() > 1e-12 else float('nan')
                line += f' {k} {c2:+.2f};'
        print(line, flush=True)
