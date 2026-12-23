"""(12-19) Pendulum, encoder zero +2 deg: WHERE does the stage step get lost? The nominal model is EXACT here (only the sensor differs),
yet 12 refits on a repeated course did not lower practice J. On ONE deterministic walk of a fixed course (base policy):

  J0           the walk as flown (task rows + pole row, window means W=10, the stage's J)
  step         the stage's step (box-GN on the exact-model G, beta 0.5, max_lag 25, cross 25; per-segment rms cap), predicted J vs
               the J of the same walk with du replayed OPEN-LOOP (policy in the loop, same seed): x0.5 / x1 / x2 cap
  pole-only    the same with the pole row only (is the pole direction right when the tracking rows are left out?)
  du*          the ideal correction pi(true angle) - pi(seen angle): predicted (G du*) vs replayed J; cos(step, du*)
  refit(step)  the network refit on (obs, a + step) (the stage's refit), then a fresh closed-loop walk of the same course
  refit(du*)   the same with du*: does a REFIT of the ideal correction keep its effect closed-loop?
"""
import os, sys, json, math, argparse, numpy as np, jax, jax.numpy as jnp, optax
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'); sys.path.insert(0, ROOT); os.chdir(ROOT)
from ilc_go1lla import goalstage as GS, pendwalk as PW, pendstage as PS, pendG as PG, boxgn as BG, walkenv as WE   # noqa: E402
from ilc_go1lla.srb import quat_R                                                                                    # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--params', default='runs/pend_1218/pend_L40_s0b/params.pkl')
ap.add_argument('--course', default='room_c0')
ap.add_argument('--off', type=float, default=2.0)
ap.add_argument('--cap', type=float, default=0.03)
ap.add_argument('--out', default='results/ilcability_1218/pend_step_decomp')
a = ap.parse_args()
W, NR, MAX_LAG, CROSS, BETA, DELTA, BUCKET = 10, PG.NR, 25, 25, 0.5, 0.05, 100
TH_MAX = math.radians(10.0)

real = PS.PendChainWalker(a.params, PW.PendCfg(), th_offset_deg=a.off)
nom = PS.PendChainWalker(a.params, PW.PendCfg())
norm_p, pol0 = real.params[0], real.params[1]
C = json.load(open(f'courses/{a.course}.json')); GL = np.asarray(C['goals'], np.float32)
st = np.array([C['start'][0], C['start'][1], math.radians(C['start'][2])], np.float32)
prev = np.concatenate([[st[:2]], GL[:-1]]); bud = np.array([GS.goal_budget_steps(np.linalg.norm(g - p), 3.0) for g, p in zip(GL, prev)])
n = int(np.ceil((bud.sum() + 10) / 500) * 500)


def set_policy(w, pol):
    w.params = (norm_p, pol) + tuple(w.params[2:]); w._chain = jax.jit(w._rollout_chain, static_argnames=('n',))


def walk(du=None, pol=None):
    for w in (real, nom):
        set_policy(w, pol0 if pol is None else pol)
    o = real.rollout_chain(GL, bud, st, n, du=du)
    done = np.where(o['gi'] >= len(GL))[0]
    return o, (int(done[0]) if len(done) else n)


def step_rows(o, end):
    """per-step rows (task + pole) along a walk (goal active at each step), window means over consecutive W steps."""
    def one(p, q, v, w, th, g):
        R = quat_R(q / jnp.linalg.norm(q))
        r = GS.task_row_fn(g)(p, R, v, R @ w, 0.0)
        return jnp.concatenate([r, jnp.array([math.sqrt(2) / TH_MAX * th])])
    g = GL[np.minimum(o['gi'][:end], len(GL) - 1)]
    r = np.asarray(jax.vmap(one)(o['p'][:end], o['quat'][:end], o['v'][:end, :3], o['v'][:end, 3:6], o['th'][:end], g))
    nw = end // W
    return r[:nw * W].reshape(nw, W, NR).mean(1)


def J_of(o, end):
    r = step_rows(o, end)
    return float(np.mean(r ** 2)), float(np.mean(r[:, -1] ** 2)), float(np.mean(r[:, :-1] ** 2))


def segments(o, end):
    sw = np.where(o['reach'][:end] | o['tmo'][:end])[0]
    s, out = 0, []
    for k in list(sw) + [end - 1]:
        e = k + 1
        if e - s > 2 * W:
            out.append((s, e))
        s = e
    return out


def stage_step(o, end, pole_only=False, extra=None):
    """the stage's per-segment step; returns du (n, 12), predicted J sum / count, and G-predicted J for `extra` du (n, 12)."""
    du_full = np.zeros((n, 12)); Js, Jp, Jx = [], [], []
    gseq = GL[np.minimum(o['gi'], len(GL) - 1)]
    for (s, e) in segments(o, end):
        n_keep = e - s; e2 = min(e + CROSS, end)
        n_use = ((e2 - s - 1) // W) * W + 1
        Lb = int(np.ceil((n_use - 1) / BUCKET) * BUCKET) + 1
        idx = np.minimum(np.arange(s, s + Lb), n - 1)
        meas = dict(qpos=np.concatenate([o['p'][idx], o['quat'][idx], o['qj'][idx], o['th'][idx, None]], 1),
                    qvel=np.concatenate([o['v'][idx], o['qd'][idx], o['thd'][idx, None]], 1), a=o['a'][idx], obs_state=o['obs_state'][idx])
        rows, G = PG.make_G_pend(nom, nom, meas, gseq[idx], W=W, last_a0=o['a'][s - 1] if s > 0 else None)
        G = np.nan_to_num(np.array(G)).reshape(-1, Lb, 12); rows = np.array(rows)
        G[:, n_keep:] = 0.0
        nw = (n_use - 1) // W
        rows[nw * NR:] = 0.0; G[nw * NR:] = 0.0
        for j in range(len(rows) // NR):
            G[j * NR:(j + 1) * NR, :max(0, (j + 1) * W - MAX_LAG)] = 0.0
        G = G.reshape(len(rows), Lb * 12)
        if pole_only:
            m = np.zeros(len(rows), bool); m[NR - 1::NR] = True
            rows_s, G_s = np.where(m, rows, 0.0), G * m[:, None]
        else:
            rows_s, G_s = rows, G
        N = G_s.T @ G_s; lam = DELTA * np.trace(N) / (n_use * 12)
        dstar, _ = BG.box_gn(G_s.astype(np.float64), rows_s.astype(np.float64), lam, meas['a'].astype(np.float64), b=1.0, N=N.astype(np.float64))
        du = (BETA * dstar).reshape(Lb, 12)[:n_keep]
        r = np.sqrt(np.mean(du ** 2))
        if r > a.cap:
            du *= a.cap / r
        dl = np.zeros((Lb, 12)); dl[:n_keep] = du
        du_full[s:s + n_keep] = du
        sl = slice(0, nw * NR)
        Js.append(np.sum(rows[sl] ** 2)); Jp.append(np.sum((rows + G @ dl.ravel())[sl] ** 2))
        if extra is not None:
            dx = np.zeros((Lb, 12)); dx[:n_keep] = extra[s:s + n_keep]
            Jx.append(np.sum((rows + G @ dx.ravel())[sl] ** 2))
        cnt = nw * NR
        Js[-1] /= 1.0; Jp[-1] /= 1.0
        Js[-1] = (Js[-1], cnt); Jp[-1] = (Jp[-1], cnt)
        if extra is not None:
            Jx[-1] = (Jx[-1], cnt)
    tot = lambda L: sum(x for x, _ in L) / max(1, sum(c for _, c in L))
    return du_full, tot(Js), tot(Jp), (tot(Jx) if extra is not None else None)


def pi(pol, obs):
    return jnp.tanh(jnp.split(real.net.policy_network.apply(norm_p, pol, {'state': obs}), 2, axis=-1)[0])


def refit(obs, tgt, steps=300, lr=3e-4):
    obs, tgt = jnp.asarray(obs), jnp.asarray(tgt)
    loss = jax.jit(jax.value_and_grad(lambda p: jnp.mean((pi(p, obs) - tgt) ** 2)))
    opt = optax.adam(lr); s = opt.init(pol0); p = pol0
    for _ in range(steps):
        l, g = loss(p); u, s = opt.update(g, s, p); p = optax.apply_updates(p, u)
    return p, float(l)


def scores(o, end):
    ps = PS.pole_scores(o, 10.0, end)
    return dict(J=J_of(o, end), stop_hits=ps['stop_hits'], th_rms=round(ps['th_rms'], 2), th_mean=round(float(np.degrees(o['th'][:end].mean())), 2),
                goals=int(o['gi'][end - 1]))


R = {}
o0, end0 = walk()
R['as_flown'] = scores(o0, end0)
print('as flown', R['as_flown'], flush=True)
obs = jnp.asarray(o0['obs_state']); obs_true = obs.at[:, -5].add(-math.radians(a.off))
du_star = np.array(pi(pol0, obs_true) - pi(pol0, obs)); du_star[end0:] = 0.0
print(f'du* rms {np.sqrt(np.mean(du_star[:end0] ** 2)):.3f}', flush=True)

du_s, J0p, J1p, Jxp = stage_step(o0, end0, extra=du_star)
cos = float(np.sum(du_s * du_star) / (np.linalg.norm(du_s) * np.linalg.norm(du_star) + 1e-12))
R['step_pred'] = dict(J_lin0=J0p, J_pred=J1p, J_pred_dustar=Jxp, cos_step_dustar=cos, step_rms=float(np.sqrt(np.mean(du_s[:end0] ** 2))))
print('step (pred)', R['step_pred'], flush=True)
for sc_ in (0.5, 1.0, 2.0):
    o, e = walk(du=sc_ * du_s); R[f'step_replay_x{sc_}'] = scores(o, e); print(f'step replay x{sc_}', R[f'step_replay_x{sc_}'], flush=True)
dp, _, Jpp, _ = stage_step(o0, end0, pole_only=True)
R['pole_only_pred'] = dict(J_pred=Jpp, cos_dustar=float(np.sum(dp * du_star) / (np.linalg.norm(dp) * np.linalg.norm(du_star) + 1e-12)))
o, e = walk(du=dp); R['pole_only_replay'] = scores(o, e); print('pole-only', R['pole_only_pred'], R['pole_only_replay'], flush=True)
for sc_ in (0.25, 0.5, 1.0):
    o, e = walk(du=sc_ * du_star); R[f'dustar_replay_x{sc_}'] = scores(o, e); print(f'du* replay x{sc_}', R[f'dustar_replay_x{sc_}'], flush=True)
for name, du in (('zero', np.zeros_like(du_s)), ('step', du_s), ('dustar', du_star), ('dustar_capped', du_star * min(1.0, a.cap / np.sqrt(np.mean(du_star[:end0] ** 2))))):
    tgt = np.clip(o0['a'][:end0] + du[:end0], -1, 1)
    p, l = refit(o0['obs_state'][:end0], tgt)
    res = []
    for sd in range(3):
        for w in (real, nom):
            set_policy(w, p)
        o = real.rollout_chain(GL, bud, st, n, seed=sd, th0=[0.0, 0.03, -0.03][sd])
        dn = np.where(o['gi'] >= len(GL))[0]; e = int(dn[0]) if len(dn) else n
        res.append(scores(o, e))
    R[f'refit_{name}'] = dict(fit_loss=l, walks=res)
    print(f'refit {name}', l, res, flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(R, open(f'{a.out}_{a.course}.json', 'w'), indent=1, default=float)
print('DONE', flush=True)
