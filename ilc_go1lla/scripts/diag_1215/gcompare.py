"""(12-15 23:00) JACOBIAN COMPARISON: nominal-model G vs TRUE payload-model G (oracle; pyramidal cone, elliptic gives NaN under jacfwd)
along the same trajectories; both balance steps applied in the true sim.
(orig 12-15 22:45, user: 'if it is falling over, the nominal model should correct in the correct direction - why not?')
Balance-only GN step (tilt R02/R12, roll/pitch rate, capture-point row; tracking + vz rows zeroed) from the NOMINAL full-body model,
applied as du on the policy output (policy in the loop = what G models, no refit). Predicted vs realized change of the balance rows.
  A: NOMINAL sim, nominal trajectory (model exact): segments around switches with the capture point >= 3 cm outside the feet.
  B: PAYLOAD sim (fricE:0.6,1.8,0.4,0.10): segments ending at a fall.  Each segment = 61 steps (6 windows), goals per step."""
import sys, json, math, numpy as np, mujoco, jax.numpy as jnp
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from ilc_go1lla import srb as S, goalstage as GS, boxgn as BG, fullbody5 as FB
from zeroshot_cases import parse_case
GS.TASK_KERNEL = True
GS.TASK_SLOW_D = GS.GW.default_config('run').get('slow_d'); GS.TASK_VMAX = GS.GW.default_config('run').get('vmax', GS.GW.VMAX)
P = 'runs/goalwalk/run_full_lambda/lightF_s0.pkl'
WALK = dict(A=GS.ChainSimWalker(P, 'run'), B=GS.ChainSimWalker(P, 'run', **parse_case('fricE:0.6,1.8,0.4,0.10')))
nom = GS.GoalSimWalker(P, 'run'); KIN = S.LegKin(nom.env.mj_model)
W, NR, L = 10, 9, 61; BAL = [3, 4, 6, 7, 8]
m = nom.env.mj_model; d = mujoco.MjData(m); fs = np.asarray(nom.env._feet_site_id)
def cp_rows(o, s):          # per-window mean of the balance rows on a realized trajectory (same definitions as the model rows)
    r = []
    for j in range(s + 1, s + L):
        q = o['quat'][j]; d.qpos[:3] = o['p'][j]; d.qpos[3:7] = q; d.qpos[7:] = o['qj'][j]; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        R = np.asarray(S.quat_R(q)); yaw = math.atan2(R[1, 0], R[0, 0])
        c = float(FB.cp_out(jnp.asarray(d.subtree_com[1][:2]), jnp.asarray(o['v'][j][:2]), jnp.asarray(d.site_xpos[fs, :2]), yaw))
        ww = R @ o['v'][j][3:6]                                   # body angular velocity -> world (as the model row: R @ qvel[3:6])
        r.append([math.sqrt(5) * R[0, 2], math.sqrt(5) * R[1, 2], math.sqrt(0.05) * ww[0], math.sqrt(0.05) * ww[1], math.sqrt(5) * c / 0.28])
    return np.array(r).reshape(6, W, 5).mean(1)
def seg_list(o, tag, kf, n_end):
    gi = np.asarray(o['gi'][:n_end]); sw = list(np.where(np.diff(gi) > 0)[0] + 1)
    if tag == 'B':
        return [kf - L + 1] if kf is not None and kf - L + 1 > 0 else []
    out = []
    for k0 in sw:
        if k0 < 30 or k0 + 36 > n_end: continue
        if cp_rows(o, k0 - 25)[:3, 4].max() > math.sqrt(5) * 0.03 / 0.28 * 0.3: out.append(k0 - 25)
    return out
tot = {'A': [], 'B': []}
ORACLE = tuple(sorted((k, tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in parse_case('fricE:0.6,1.8,0.4,0.10').items() if k != 'cone'))
for tag in ('B',):
    wk = WALK[tag]
    for cf in ('courses/room_c0.json', 'courses/room_rev_c0.json'):
        C = json.load(open(cf)); G = np.asarray(C['goals'], np.float32)
        for rep in range(2):
            st = np.array(C['start'][:3], np.float32); st[2] = math.radians(C['start'][2])
            jr = np.random.default_rng(10_000 + rep); st[:2] += jr.uniform(-0.03, 0.03, 2); st[2] += math.radians(jr.uniform(-3, 3))
            prev = np.concatenate([[st[:2]], G[:-1]]); bud = np.array([GS.goal_budget_steps(np.linalg.norm(g - p), 3.0) for g, p in zip(G, prev)])
            n = int(np.ceil((bud.sum() + 10) / 500) * 500)
            o = wk.rollout_chain(G, bud, st, n, hold_n=0, seed=rep)
            done = np.where(o['gi'] >= len(G))[0]; end = int(done[0]) if len(done) else n
            kf = S.fall_index_feet({k: v[:end] for k, v in o.items()}, KIN)
            for s in seg_list(o, tag, kf, kf if kf is not None else end)[:3]:
                meas = dict(qpos=np.concatenate([o['p'], o['quat'], o['qj']], 1)[s:s + L], qvel=np.concatenate([o['v'], o['qd']], 1)[s:s + L],
                            a=o['a'][s:s + L], obs_state=o['obs_state'][s:s + L])
                gseq = G[np.minimum(np.asarray(o['gi'][s:s + L]), len(G) - 1)].astype(np.float32)
                keep = np.zeros(NR, bool); keep[BAL] = True
                GG, DU = {}, {}
                for mname, orc in (('nominal', None), ('TRUE', ORACLE)):
                    rows, Gm = FB.make_G_fb(nom, meas, gseq, W=W, row_fn_for=GS.task_row_fn, nr=NR, last_a0=o['a'][s - 1], cp=True, oracle=orc)
                    rows = np.array(rows, np.float64).reshape(6, NR); Gm = np.nan_to_num(np.array(Gm, np.float64)).reshape(6, NR, L, 12)
                    for j in range(6): Gm[j, :, :max(0, (j + 1) * W - 25)] = 0
                    rB = rows[:, keep].ravel(); GB = Gm[:, keep].reshape(-1, L * 12)
                    N = GB.T @ GB; lam = 0.05 * np.trace(N) / (L * 12)
                    dstar, _ = BG.box_gn(GB, rB, lam, o['a'][s:s + L].astype(np.float64), b=1.0, N=N)
                    du = (0.5 * dstar).reshape(L, 12); du *= min(1, 0.03 / max(np.sqrt(np.mean(du ** 2)), 1e-12))
                    GG[mname], DU[mname] = (GB, rB), du
                act0 = cp_rows(o, s)
                Gn, Gt = GG['nominal'][0], GG['TRUE'][0]
                rc = [float(Gn[i] @ Gt[i] / (np.linalg.norm(Gn[i]) * np.linalg.norm(Gt[i]) + 1e-12)) for i in range(len(Gn))]
                rcg = {nm: float(np.median([rc[w * 5 + c] for w in range(6)])) for c, nm in enumerate(['tilt_x', 'tilt_y', 'wx', 'wy', 'cp'])}
                line = (f'{tag} {cf[8:-5]} rep{rep} seg {s}..{s+L} (fall at {kf}): row values model {np.sum(GG["nominal"][1]**2):.3f} / measured {np.sum(act0**2):.3f}'
                        f'\n    G nominal vs TRUE: median row cosine ' + ' '.join(f'{k} {v:+.2f}' for k, v in rcg.items())
                        + f' | |G_nom|/|G_true| {np.linalg.norm(Gn)/max(np.linalg.norm(Gt),1e-12):.2f} | step cosine {float(DU["nominal"].ravel() @ DU["TRUE"].ravel() / (np.linalg.norm(DU["nominal"]) * np.linalg.norm(DU["TRUE"]) + 1e-12)):+.2f}')
                for mname in ('nominal', 'TRUE'):
                  GB = GG[mname][0]; du = DU[mname]
                  for sc in (1, 3):
                    dd = du * sc; pred = (GB @ dd.ravel()).reshape(6, 5)
                    dU = np.zeros((n, 12), np.float32); dU[s:s + L] = dd
                    o1 = wk.rollout_chain(G, bud, st, n, du=dU, hold_n=0, seed=rep)
                    kf1 = S.fall_index_feet({k: v[:end] for k, v in o1.items()}, KIN)
                    act = cp_rows(o1, s) - act0
                    Jp = np.sum((act0 + pred) ** 2) - np.sum(act0 ** 2); Ja = np.sum((act0 + act) ** 2) - np.sum(act0 ** 2)
                    cc = np.corrcoef(pred.ravel(), act.ravel())[0, 1]
                    ccp = np.corrcoef(pred[:, 4], act[:, 4])[0, 1] if pred[:, 4].std() > 1e-9 and act[:, 4].std() > 1e-9 else float('nan')
                    line += f'\n    [{mname} step] x{sc}: dJ_bal predicted {Jp:+.3f}, REALIZED {Ja:+.3f} | corr(pred, real) all {cc:+.2f}, cp row {ccp:+.2f} | fall: {kf} -> {kf1}'
                    tot[tag].append((mname, sc, Jp, Ja, kf, kf1))
                print(line, flush=True)
for mname in ('nominal', 'TRUE'):
    for sc in (1, 3):
        T = [t for t in tot['B'] if t[0] == mname and t[1] == sc]
        if T: print(f'SUMMARY {mname} step x{sc}: {len(T)} fall segments, balance improved (realized) in {sum(t[3] < 0 for t in T)}, '
                    f'fall delayed/removed in {sum((t[5] is None) or (t[4] is not None and t[5] > t[4]) for t in T)}', flush=True)
