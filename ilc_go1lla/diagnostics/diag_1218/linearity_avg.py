"""(12-18) Does SMOOTHING make the payload falls' response linear (=> ILC-able)?  Same 8+ payload-sim falls and the same
direction (the nominal-model balance-only GN step) as diagnostics/diag_1215/metrics/linearity.py; scales 0, +-0.5, +-1.
  single : one replay per scale (as linearity.py)
  smooth : the response AVERAGED over K = 8 replays, each with iid action noise N(0, 0.02^2) on every step of the 2.4 s before the
           fall (the same 8 noise draws at every scale): E_eps[m(s * du + eps)] - E_eps[m(eps)]  (randomized smoothing)
Linearity per 10-step window: R^2 of d(metric) = k * scale (through 0). Window 6 = the last 0.2 s before the fall."""
import os, sys, json, math, functools, numpy as np, jax, jax.numpy as jnp
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'); sys.path.insert(0, ROOT); os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, 'diagnostics', 'diag_1215', 'metrics'))
from ilc_go1lla import srb as SR, goalstage as GS, boxgn as BG, fullbody as FB
from ilc_go1lla.zeroshot_cases import parse_case
import stabmetrics as SM
GS.TASK_KERNEL = True
GS.TASK_SLOW_D = GS.GW.default_config('run').get('slow_d'); GS.TASK_VMAX = GS.GW.default_config('run').get('vmax', GS.GW.VMAX)
P = 'runs/goalwalk/run_full_lambda/lightF_s0.pkl'; DT = 0.02
wk = GS.ChainSimWalker(P, 'run', **parse_case('fricE:0.6,1.8,0.4,0.10'))
nom = GS.ChainSimWalker(P, 'run'); KIN = SR.LegKin(nom.env.mj_model)
import mujoco
M = nom.env.mj_model; FSI = np.asarray(nom.env._feet_site_id)
_vm = jax.jit(jax.vmap(SM.margins))
def metr(p, q, qj):
    d = mujoco.MjData(M); n = len(p); com = np.zeros((n, 3)); feet = np.zeros((n, 4, 3)); upz = np.zeros(n)
    for k in range(n):
        d.qpos[:3] = p[k]; d.qpos[3:7] = q[k]; d.qpos[7:] = qj[k]; mujoco.mj_kinematics(M, d); mujoco.mj_comPos(M, d)
        com[k] = d.subtree_com[1]; feet[k] = d.site_xpos[FSI]; upz[k] = d.xmat[1][8]
    v = np.gradient(com, DT, axis=0); a = np.gradient(v, DT, axis=0)
    return np.asarray(_vm(jnp.asarray(com), jnp.asarray(v), jnp.asarray(a), jnp.asarray(feet), jnp.asarray(upz)))
_cache = {}
def broll(n):
    if n not in _cache:
        _cache[n] = jax.jit(jax.vmap(functools.partial(wk._rollout_chain, n=n, hold_n=0), in_axes=(None, None, None, 0, None)))
    return _cache[n]
W, NR, L, K, SIG = 10, 9, 61, 8, 0.02; BAL = [3, 4, 6, 7, 8]; SC = np.array([-1.0, -0.5, 0.5, 1.0])
R2 = {m: {nm: [[] for _ in range(6)] for nm in SM.NAMES} for m in ('single', 'smooth')}; segs = 0
def r2(y, s):
    k = (s @ y) / (s @ s); res = y - k * s; return 1 - (res @ res) / max(y @ y, 1e-15)
for cf in ('room_c0', 'room_rev_c0'):
    C = json.load(open(f'courses/{cf}.json')); G = np.asarray(C['goals'], np.float32)
    for rep in range(5):
        st = np.array(C['start'][:3], np.float32); st[2] = math.radians(C['start'][2])
        jr = np.random.default_rng(10_000 + rep); st[:2] += jr.uniform(-0.03, 0.03, 2); st[2] += math.radians(jr.uniform(-3, 3))
        prev = np.concatenate([[st[:2]], G[:-1]]); bud = np.array([GS.goal_budget_steps(np.linalg.norm(g - p), 3.0) for g, p in zip(G, prev)])
        nfull = int(np.ceil((bud.sum() + 10) / 500) * 500)
        o = wk.rollout_chain(G, bud, st, nfull, hold_n=0, seed=rep)
        done = np.where(o['gi'] >= len(G))[0]; end = int(done[0]) if len(done) else nfull
        kf = SR.fall_index_feet({k: v[:end] for k, v in o.items()}, KIN)
        if kf is None or kf - L + 1 < 70: continue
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
        n = int(np.ceil((kf + 10) / 50) * 50); f = broll(n)
        eps = np.random.default_rng(rep * 7 + segs).normal(0, SIG, (K, n, 12)).astype(np.float32); eps[:, :max(0, kf - 120)] = 0; eps[:, kf + 1:] = 0
        batch = []
        for sc in [0.0] + list(SC):
            for k in range(K + 1):                                 # k = K: no noise (single realization)
                d = np.zeros((n, 12), np.float32); d[s:s + L] += sc * du
                if k < K: d += eps[k]
                batch.append(d)
        ob = jax.tree.map(np.asarray, f(jnp.asarray(G), jnp.asarray(bud, jnp.int32), jnp.asarray(st), jnp.asarray(np.array(batch)), jax.random.PRNGKey(rep)))
        X = np.array([metr(ob['p'][b, s:s + L], ob['quat'][b, s:s + L], ob['qj'][b, s:s + L])[1:].reshape(6, W, -1).mean(1) for b in range(len(batch))])
        X = X.reshape(1 + len(SC), K + 1, 6, -1)                    # (scale, replay, window, metric)
        single = X[1:, K] - X[0, K]; smooth = X[1:, :K].mean(1) - X[0, :K].mean(0)
        line = f'{cf} rep{rep} fall {kf}'
        for i, nm in enumerate(SM.NAMES):
            for w in range(6):
                R2['single'][nm][w].append(r2(single[:, w, i], SC)); R2['smooth'][nm][w].append(r2(smooth[:, w, i], SC))
            line += f"\n   {nm:5s} single " + ' '.join(f'{R2["single"][nm][w][-1]:+.2f}' for w in range(6)) + ' | smooth ' + ' '.join(f'{R2["smooth"][nm][w][-1]:+.2f}' for w in range(6))
        print(line, flush=True)
print(f'\nSUMMARY ({segs} payload falls): median linearity R^2 per window (w6 = last 0.2 s before the fall)')
for nm in SM.NAMES:
    for m in ('single', 'smooth'):
        print(f'   {nm:5s} {m:6s} ' + ' '.join(f'w{w+1} {np.median(R2[m][nm][w]):+.2f}' for w in range(6)), flush=True)
