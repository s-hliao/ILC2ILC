"""(12-19) [pend_ntk.py, from pend_qfilter.py] FUNCTION-SPACE step: the GN step over the network parameters (first order through the
policy at the measured observations), du_k = dpi/dtheta(o_k) dtheta, regularized by ||dtheta||^2 (= the NTK kernel in action space):
  J = blockdiag_s(G_s) * dpi/dtheta(all obs),  dtheta = -beta J' (J J' + lam I)^-1 r,  lam = delta tr(JJ')/rows,  cap: du rms <= cap.
The correction then belongs to STATES (what refit can represent), not to time indices. pend_qfilter.py showed the fix (du*) is not
low-frequency in time (its projection on slow bases loses it). Reported: cos(du, du*), predicted J, refit closed-loop (3 starts),
and the network theta + dtheta itself (no refit).

ORIGINAL pend_qfilter.py docstring: (12-19) Pendulum, encoder +2 deg: does a LOW-FREQUENCY step (the classic ILC Q-filter; Bristow, Tharayil & Alleyne 2006) point at the
fix? pend_step_decomp.py: the stage's step has cos 0.12-0.20 with the ideal correction du* = pi(true) - pi(seen), whose REFIT
removes the fault (stop hits 50-71 -> 8-11) while its open-loop replay and the linear model both call it harmful.

On one deterministic walk of a fixed course (base policy), per segment the stage's G (exact model, max_lag 25, cross 25), then the
regularized GN step restricted to du = B c, B = piecewise-linear hat functions every m steps (m = 1: the unrestricted step):
  (B'G'GB + lam B'B) c = -B'G'r,  lam = delta * tr(B'G'GB) / dim(c),  du = beta B c, rms cap per segment (the stage's rule).
Reported per m: cos(du, du*), predicted J, and closed-loop walks (3 starts) of the network REFIT on (obs, a + du) -- the stage's
deployed object. Also du* projected on each basis (is the fix low-frequency?), refit the same way.
"""
import os, sys, json, math, argparse, numpy as np, jax, jax.numpy as jnp, optax
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'); sys.path.insert(0, ROOT); os.chdir(ROOT)
from ilc_go1lla import goalstage as GS, pendwalk as PW, pendstage as PS, pendG as PG   # noqa: E402
from ilc_go1lla.srb import quat_R                                                    # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--params', default='runs/pend_1218/pend_L40_s0b/params.pkl')
ap.add_argument('--course', default='room_c0')
ap.add_argument('--off', type=float, default=2.0)
ap.add_argument('--cap', type=float, default=0.03)
ap.add_argument('--ms', default='1,5,10,25,50')
ap.add_argument('--deltas', default='0.05')
ap.add_argument('--out', default='results/ilcability_1218/pend_qfilter')
a = ap.parse_args()
W, NR, MAX_LAG, CROSS, BETA, BUCKET = 10, PG.NR, 25, 25, 0.5, 100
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


def run(pol, seed=0, th0=0.0):
    for w in (real, nom):
        set_policy(w, pol)
    o = real.rollout_chain(GL, bud, st, n, seed=seed, th0=th0)
    d = np.where(o['gi'] >= len(GL))[0]
    return o, (int(d[0]) if len(d) else n)


def J_of(o, end):
    def one(p, q, v, w, th, g):
        R = quat_R(q / jnp.linalg.norm(q))
        return jnp.concatenate([GS.task_row_fn(g)(p, R, v, R @ w, 0.0), jnp.array([math.sqrt(2) / TH_MAX * th])])
    g = GL[np.minimum(o['gi'][:end], len(GL) - 1)]
    r = np.asarray(jax.vmap(one)(o['p'][:end], o['quat'][:end], o['v'][:end, :3], o['v'][:end, 3:6], o['th'][:end], g))
    nw = end // W; r = r[:nw * W].reshape(nw, W, NR).mean(1)
    return float(np.mean(r ** 2))


def scores(o, end):
    ps = PS.pole_scores(o, 10.0, end)
    return dict(J=round(J_of(o, end), 4), stop_hits=ps['stop_hits'], th_rms=round(ps['th_rms'], 2), th_mean=round(float(np.degrees(o['th'][:end].mean())), 2))


def pi(pol, obs):
    return jnp.tanh(jnp.split(real.net.policy_network.apply(norm_p, pol, {'state': obs}), 2, axis=-1)[0])


def refit_eval(obs, tgt, steps=300, lr=3e-4):
    obs, tgt = jnp.asarray(obs), jnp.asarray(tgt)
    loss = jax.jit(jax.value_and_grad(lambda p: jnp.mean((pi(p, obs) - tgt) ** 2)))
    opt = optax.adam(lr); s = opt.init(pol0); p = pol0
    for _ in range(steps):
        l, g = loss(p); u, s = opt.update(g, s, p); p = optax.apply_updates(p, u)
    res = [scores(*run(p, sd, th0)) for sd, th0 in ((0, 0.0), (1, 0.03), (2, -0.03))]
    return dict(J=round(float(np.mean([r['J'] for r in res])), 4), stop_hits=float(np.mean([r['stop_hits'] for r in res])),
                th_rms=round(float(np.mean([r['th_rms'] for r in res])), 2), walks=res)


def hat(nk, m):
    if m <= 1:
        return np.eye(nk)
    knots = np.arange(0, nk - 1 + m, m)
    t = np.arange(nk)[:, None]
    return np.clip(1 - np.abs(t - knots[None]) / m, 0, None)


o0, end0 = run(pol0)
base = scores(o0, end0)
obs = jnp.asarray(o0['obs_state']); du_star = np.array(pi(pol0, obs.at[:, -5].add(-math.radians(a.off))) - pi(pol0, obs)); du_star[end0:] = 0
print('as flown', base, 'du* rms', np.sqrt(np.mean(du_star[:end0] ** 2)), flush=True)
gseq = GL[np.minimum(o0['gi'], len(GL) - 1)]
sw = np.where(o0['reach'][:end0] | o0['tmo'][:end0])[0]; segs, s = [], 0
for k in list(sw) + [end0 - 1]:
    if k + 1 - s > 2 * W:
        segs.append((s, k + 1))
    s = k + 1
SEG = []
for (s, e) in segs:
    n_keep = e - s; e2 = min(e + CROSS, end0); n_use = ((e2 - s - 1) // W) * W + 1
    Lb = int(np.ceil((n_use - 1) / BUCKET) * BUCKET) + 1
    idx = np.minimum(np.arange(s, s + Lb), n - 1)
    meas = dict(qpos=np.concatenate([o0['p'][idx], o0['quat'][idx], o0['qj'][idx], o0['th'][idx, None]], 1),
                qvel=np.concatenate([o0['v'][idx], o0['qd'][idx], o0['thd'][idx, None]], 1), a=o0['a'][idx], obs_state=o0['obs_state'][idx])
    rows, G = PG.make_G_pend(nom, nom, meas, gseq[idx], W=W, last_a0=o0['a'][s - 1] if s > 0 else None)
    G = np.nan_to_num(np.array(G, np.float64)).reshape(-1, Lb, 12); rows = np.array(rows, np.float64)
    nw = (n_use - 1) // W
    rows[nw * NR:] = 0; G[nw * NR:] = 0
    for j in range(len(rows) // NR):
        G[j * NR:(j + 1) * NR, :max(0, (j + 1) * W - MAX_LAG)] = 0
    SEG.append(dict(s=s, n_keep=n_keep, rows=rows[:nw * NR], G=G[:nw * NR, :n_keep]))
print('G done', len(SEG), 'segments', flush=True)
from jax.flatten_util import ravel_pytree
th0_vec, unravel = ravel_pytree(pol0)
OBS = jnp.asarray(o0['obs_state'][:end0])
print('params', th0_vec.shape, flush=True)
f_act = lambda tv: pi(unravel(tv), OBS)                     # (end0, 12)
_, vjp = jax.vjp(f_act, th0_vec)
# cotangents: row i of segment s -> G_s[i] at steps s .. s + n_keep
rows_all = np.concatenate([sg['rows'] for sg in SEG]); nrow = len(rows_all)
def J_chunk(i0, i1):
    Cs = np.zeros((i1 - i0, end0, 12), np.float32); r = 0; i = 0
    for sg in SEG:
        nr_ = len(sg['rows'])
        for q in range(nr_):
            if i0 <= i < i1:
                Cs[i - i0, sg['s']:sg['s'] + sg['n_keep']] = sg['G'][q]
            i += 1
    return np.asarray(jax.vmap(lambda c: vjp(c)[0])(jnp.asarray(Cs)))
JJ = np.zeros((nrow, nrow)); CH = 64; Jrows = []
for i0 in range(0, nrow, CH):
    Jrows.append(J_chunk(i0, min(nrow, i0 + CH)).astype(np.float32))
Jm = np.concatenate(Jrows); del Jrows
JJ = (Jm.astype(np.float64) @ Jm.T.astype(np.float64))
print('J', Jm.shape, flush=True)
R = dict(base=base, refit_zero=refit_eval(o0['obs_state'][:end0], o0['a'][:end0]))
print('refit zero', {k: v for k, v in R['refit_zero'].items() if k != 'walks'}, flush=True)
cosf = lambda x, y: float(np.sum(x * y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
_, jvp_lin = jax.linearize(f_act, th0_vec)
Gfull = [(sg['s'], sg['n_keep'], sg['G'].reshape(len(sg['rows']), -1), sg['rows']) for sg in SEG]
def pred_J(du):
    J0 = Jp = c = 0.0
    for s_, nk, Gm, rw in Gfull:
        J0 += np.sum(rw ** 2); Jp += np.sum((rw + Gm @ du[s_:s_ + nk].ravel()) ** 2); c += len(rw)
    return J0 / c, Jp / c
for delta in [float(x) for x in a.deltas.split(',')]:
    lam = delta * np.trace(JJ) / nrow
    alpha = np.linalg.solve(JJ + lam * np.eye(nrow), rows_all)
    dth = -BETA * (Jm.T.astype(np.float64) @ alpha)
    du = np.array(jvp_lin(jnp.asarray(dth, jnp.float32)))
    sc = min(1.0, a.cap / np.sqrt(np.mean(du ** 2))); du *= sc; dth *= sc
    duf = np.zeros((n, 12)); duf[:end0] = du
    J0, Jp = pred_J(duf)
    tgt = np.clip(o0['a'][:end0] + du, -1, 1)
    key = f'ntk_d{delta}'
    pol_direct = unravel(th0_vec + jnp.asarray(dth, jnp.float32))
    direct = [scores(*run(pol_direct, sd, t0)) for sd, t0 in ((0, 0.0), (1, 0.03), (2, -0.03))]
    R[key] = dict(cos_dustar=cosf(duf, du_star), rms=float(np.sqrt(np.mean(du ** 2))), J_lin=J0, J_pred=Jp, scale=sc,
                  refit=refit_eval(o0['obs_state'][:end0], tgt),
                  direct=dict(J=float(np.mean([r['J'] for r in direct])), stop_hits=float(np.mean([r['stop_hits'] for r in direct])),
                              th_rms=float(np.mean([r['th_rms'] for r in direct])), walks=direct))
    print(key, {k: v for k, v in R[key].items() if k not in ('refit', 'direct')}, 'refit', {k: v for k, v in R[key]['refit'].items() if k != 'walks'},
          'direct', {k: v for k, v in R[key]['direct'].items() if k != 'walks'}, flush=True)
# du* in the same terms: predicted J and its cap-scaled refit (reference)
duc = du_star * min(1.0, a.cap / np.sqrt(np.mean(du_star[:end0] ** 2)))
R['dustar_capped'] = dict(J_pred=pred_J(duc)[1], refit=refit_eval(o0['obs_state'][:end0], np.clip(o0['a'][:end0] + duc[:end0], -1, 1)))
print('du* capped', R['dustar_capped']['J_pred'], {k: v for k, v in R['dustar_capped']['refit'].items() if k != 'walks'}, flush=True)
json.dump(R, open(f'{a.out}_{a.course}.json', 'w'), indent=1, default=float)
print('DONE', flush=True)
