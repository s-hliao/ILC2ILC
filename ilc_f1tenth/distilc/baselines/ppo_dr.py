#!/usr/bin/env python3
"""
ppo_dr.py --plans ... --out DIR: the RL baselines in the same GPU sim (sim_jax), same observation, same network
size and the same warm start as ours (--init: the LQR-cloned network), trained over the domain-randomization family
(sim_jax.dr_params, --dr 1):
  --mode ppo  PPO+DR: the policy sees the observation only
  --mode rma  RMA: a teacher PPO policy also sees the (normalized) randomized parameters z; then an adaptation module
              phi(history of the last H observation deviations and actions) -> z_hat is regressed onto z on the
              teacher's own rollouts (Kumar et al. 2021, phase 2); deployed as pi(o, phi(history))
Reward per period: 1 - 0.1 min(|err / ERR_SCALE|^2, 10) while on track (the ILC error; a spin-out / departure ends
the lane). Exported as policy npz in the same format; RMA additionally exports the adaptation module (rma_adapt.npz)
and real_car.run handles it via policy dicts.
"""
import argparse
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument('--plans', nargs='+', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--init', default=None)
ap.add_argument('--resume', default=None, help='(2026-10-31, user: "maybe you just have to train longer") an agent_<tag>.npz of the same mode: '
                'also restore its critic and exploration log-std, so --init + --resume continues a run rather than restarting PPO')
ap.add_argument('--mode', default='ppo', choices=('ppo', 'rma'))
ap.add_argument('--dr', type=float, default=1.0)
ap.add_argument('--iters', type=int, default=300)
ap.add_argument('--save-at', type=int, nargs='*', default=None, help='(2026-11-06) also save these iterations (the figure-1 training curves); every 100 as before')
ap.add_argument('--lanes', type=int, default=1024)
ap.add_argument('--T', type=int, default=160)
ap.add_argument('--epochs', type=int, default=4)
ap.add_argument('--mb', type=int, default=16384)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--log-std', type=float, default=-2.5)
ap.add_argument('--gamma', type=float, default=0.98)
ap.add_argument('--lam', type=float, default=0.95)
ap.add_argument('--clip', type=float, default=0.2)
ap.add_argument('--hist', type=int, default=10)
ap.add_argument('--adapt-iters', type=int, default=40)
ap.add_argument('--reward', default='track', choices=('track', 'task'), help='the reward\'s error rows: track = '
                'sim_jax.ERR_SCALE (the plan\'s full drift state: e_y, e_psi, vx, vy, r), task = consts.TASK_SCALE (e_y and '
                'pace only: the objective of the headline network v3drBt; 2026-10-17: the track reward crashes every '
                'full-state tracker, LQR included, on figfast_b25 of the multi-body cars)')
ap.add_argument('--adapt-only', action='store_true', help='RMA: skip PPO; the teacher from --teacher, refit phase 2')
ap.add_argument('--teacher', default=None, help='RMA --adapt-only: the teacher policy npz (copied into DIR)')
ap.add_argument('--p2-onpolicy', type=int, default=0, help='RMA phase 2 on the STUDENT\'s rollouts pi(o, phi(h)) '
                '(DAgger: iteration 0 flies the teacher), data aggregated over --p2-keep iterations')
ap.add_argument('--p2-am', type=float, default=0.0, help='RMA phase 2: + w |pi(o, z_hat) - pi(o, z)|^2 (action matching)')
ap.add_argument('--p2-dr', type=float, default=None, help='RMA phase 2 DR scale (default --dr)')
ap.add_argument('--p2-keep', type=int, default=8)
ap.add_argument('--p2-sub', type=int, default=4, help='phase 2 on-policy: keep every p2-sub-th period')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--gpu', default=None)
a = ap.parse_args()
if a.gpu is not None:
    os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import distilc_paths                             # noqa: E402,F401  (distilc's folders)

import jax                                       # noqa: E402
import jax.numpy as jnp                          # noqa: E402
import numpy as np                               # noqa: E402
import optax                                     # noqa: E402

import bank                                      # noqa: E402
import car_model as cm                           # noqa: E402
import sim_jax as sj                             # noqa: E402
from consts import TASK_SCALE                    # noqa: E402

os.makedirs(a.out, exist_ok=True)
json.dump(vars(a), open(os.path.join(a.out, 'args.json'), 'w'), indent=1)
LOG = open(os.path.join(a.out, 'log.jsonl'), 'a')
plans = bank.load_bank(a.plans)
P = sj.Plans(plans, a.plans)
NP = len(plans)
rng = np.random.default_rng(a.seed)
key = jax.random.PRNGKey(a.seed)
T0 = time.time()
SIM_LAPS = 0.0
NZ = 8                                            # privileged parameters (RMA)
ZKEYS = ['m', 'muf', 'Cf', 'kt', 'tau_s', 'd_off', 'd_delay', 'i_delay']
ZNOM = np.array([cm.NOMINAL['m'], cm.NOMINAL['muf'], 250.0, 0.0258, 0.055, 0.0, 0.5, 0.5])
ZSC = np.array([0.6, 0.12, 50.0, 0.005, 0.025, 0.03, 0.5, 0.5])


def log(**kw):
    kw.update(t=round(time.time() - T0, 1), sim_laps=round(SIM_LAPS, 1))
    print(json.dumps(kw), flush=True)
    LOG.write(json.dumps(kw) + '\n')
    LOG.flush()


def zvec(p):
    return (jnp.stack([p[k].astype(jnp.float32) for k in ZKEYS], -1) - ZNOM) / ZSC


n_in = sj.NOBS + (NZ if a.mode == 'rma' else 0)
key, k0, k1 = jax.random.split(key, 3)
actor = sj.init_mlp(k0, [n_in, 256, 256, 2])
if a.init:
    d = np.load(a.init)
    W0 = np.asarray(d['W0'])
    W0 = np.concatenate([W0, np.zeros((n_in - W0.shape[0], W0.shape[1]))]) if n_in > W0.shape[0] else W0
    actor = [(jnp.array(W0), jnp.array(d['b0']))] + [(jnp.array(d[f'W{i}']), jnp.array(d[f'b{i}'])) for i in (1, 2)]
critic = sj.init_mlp(k1, [n_in, 256, 256, 1])
log_std = jnp.full(2, a.log_std)
if a.resume:                                          # continue: the run's own critic and exploration level
    _r = np.load(a.resume)
    _nc = len([k for k in _r.files if k.startswith('cW')])
    critic = [(jnp.array(_r[f'cW{i}']), jnp.array(_r[f'cb{i}'])) for i in range(_nc)]
    log_std = jnp.array(_r['log_std'], jnp.float32)
params = dict(actor=actor, critic=critic, log_std=log_std)
opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(a.lr))
opt_state = opt.init(params)


def sample_lanes(n):
    pid = rng.integers(0, NP, n)
    s0 = rng.uniform(0, 1, n) * np.asarray(P.L)[pid]
    xs, ids = [], []
    for k in range(n):
        x0, i0 = sj.start_states(P, jax.random.PRNGKey(int(rng.integers(1 << 30))), [pid[k]], [s0[k]],
                                 pert=float(rng.uniform(0, 1)))
        xs.append(x0[0]); ids.append(i0[0])
    return jnp.stack(xs), jnp.stack(ids), jnp.array(pid)


@jax.jit
def fly(params, x0, i0, pid, p, noise):
    z = zvec(p)

    def run(x0, i0, q, pp, nz, zz):
        pol = (lambda o: sj.mlp(params['actor'], jnp.concatenate([o, zz]))) if a.mode == 'rma' else \
            (lambda o: sj.mlp(params['actor'], o))
        return sj.rollout(P, pol, a.T, x0[None], i0[None], q[None], jax.tree_util.tree_map(lambda v: v[None], pp),
                          nz[None])
    out = jax.vmap(run)(x0, i0, pid, p, noise, z)
    return jax.tree_util.tree_map(lambda v: v[:, 0], out), z


RW_SCALE = jnp.array(sj.ERR_SCALE if a.reward == 'track' else TASK_SCALE)


def rewards(out):
    e = out['err'] / RW_SCALE
    r = 1.0 - 0.1 * jnp.minimum(jnp.sum(e ** 2, -1), 10.0)
    alive = ~out['failed']
    return r * alive, alive


@jax.jit
def gae(params, obs_in, r, alive):
    v = sj.mlp(params['critic'], obs_in)[..., 0]
    v_next = jnp.concatenate([v[:, 1:], v[:, -1:]], 1) * jnp.concatenate([alive[:, 1:], alive[:, -1:]], 1)

    def body(adv, t):
        d = r[:, t] + a.gamma * v_next[:, t] - v[:, t]
        adv = d + a.gamma * a.lam * adv * alive[:, t]
        return adv, adv
    _, advs = jax.lax.scan(body, jnp.zeros(r.shape[0]), jnp.arange(r.shape[1])[::-1])
    adv = advs[::-1].T
    return adv, adv + v


@jax.jit
def update(params, opt_state, o, act, logp_old, adv, ret, w):
    def loss(ps):
        mu = sj.mlp(ps['actor'], o)
        std = jnp.exp(ps['log_std'])
        logp = jnp.sum(-0.5 * ((act - mu) / std) ** 2 - ps['log_std'], -1)
        ratio = jnp.exp(logp - logp_old)
        an = (adv - jnp.mean(adv)) / (jnp.std(adv) + 1e-8)
        pl = -jnp.minimum(ratio * an, jnp.clip(ratio, 1 - a.clip, 1 + a.clip) * an)
        v = sj.mlp(ps['critic'], o)[:, 0]
        vl = (v - ret) ** 2
        return jnp.sum(w * (pl + 0.5 * vl)) / jnp.sum(w)
    l, g = jax.value_and_grad(loss)(params)
    u, opt_state = opt.update(g, opt_state, params)
    return optax.apply_updates(params, u), opt_state, l


def save(tag):
    act = params['actor']
    np.savez(os.path.join(a.out, f'policy_{tag}.npz'), **{f'W{i}': np.asarray(W) for i, (W, b) in enumerate(act)},
             **{f'b{i}': np.asarray(b) for i, (W, b) in enumerate(act)}, mode=a.mode)
    # the whole agent (critic, exploration std), for fine-tuning on the real cars (ppo_real_car.py)
    cr = params['critic']
    np.savez(os.path.join(a.out, f'agent_{tag}.npz'), log_std=np.asarray(params['log_std']), mode=a.mode, nz=NZ,
             **{f'cW{i}': np.asarray(W) for i, (W, b) in enumerate(cr)}, **{f'cb{i}': np.asarray(b) for i, (W, b) in enumerate(cr)})


if a.adapt_only:
    T_ = np.load(a.teacher)
    kk = sorted(int(f[1:]) for f in T_.files if f[0] == 'W')
    params['actor'] = [(jnp.array(T_[f'W{i}']), jnp.array(T_[f'b{i}'])) for i in kk]
for it in range(0 if a.adapt_only else a.iters):
    x0, i0, pid = sample_lanes(a.lanes)
    key, kn, kp = jax.random.split(key, 3)
    p = sj.dr_params(kp, a.lanes, a.dr) if a.dr > 0 else sj.nominal_params(a.lanes)
    noise = jax.random.normal(kn, (a.lanes, a.T, 2)) * jnp.exp(params['log_std'])
    out, z = fly(params, x0, i0, pid, p, noise)
    SIM_LAPS += float(np.sum(np.asarray(out['progress']) / np.asarray(P.L)[np.asarray(pid)]))
    r, alive = rewards(out)
    o_in = jnp.concatenate([out['obs'], jnp.broadcast_to(z[:, None], out['obs'].shape[:2] + (NZ,))], -1) \
        if a.mode == 'rma' else out['obs']
    adv, ret = gae(params, o_in, r, alive.astype(jnp.float32))
    std = jnp.exp(params['log_std'])
    logp = jnp.sum(-0.5 * ((out['a'] - out['mu']) / std) ** 2 - params['log_std'], -1)
    flat = lambda v: v.reshape((-1,) + v.shape[2:])
    O, A_, LP, AD, RT, W = map(flat, (o_in, out['a'], logp, adv, ret, alive.astype(jnp.float32)))
    n = O.shape[0]
    for ep in range(a.epochs):
        perm = jnp.array(rng.permutation(n))
        for s in range(0, n, a.mb):
            b = perm[s:s + a.mb]
            params, opt_state, l = update(params, opt_state, O[b], A_[b], LP[b], AD[b], RT[b], W[b])
    if it % 10 == 0 or it == a.iters - 1:
        log(event='ppo', it=it, reward=float(jnp.sum(r) / a.lanes), fail=float(np.asarray(out['failed'][:, -1]).mean()),
            ey=float(jnp.sqrt(jnp.sum(alive * out['err'][..., 0] ** 2) / jnp.sum(alive))), loss=float(l),
            std=np.asarray(jnp.exp(params['log_std'])).tolist())
    if (it + 1) % 100 == 0 or (a.save_at and it + 1 in a.save_at):
        if a.save_at and it % 10 != 0:
            log(event='ckpt', it=it + 1)
        save(f'it{it + 1:03d}')
save('final')

if a.mode == 'rma':
    # phase 2: the adaptation module, history of (obs deviations, actions) -> z, on the teacher's rollouts
    H = a.hist
    nh = H * (8 + 2)
    key, k2 = jax.random.split(key)
    adapt = sj.init_mlp(k2, [nh, 256, 128, NZ])
    opt2 = optax.adam(3e-4)
    st2 = opt2.init(adapt)

    actor = params['actor']
    p2dr = a.dr if a.p2_dr is None else a.p2_dr

    @jax.jit
    def adapt_step(ad, st, x, y, o):
        def loss(q):
            zh = sj.mlp(q, x)
            l = jnp.mean((zh - y) ** 2)
            if a.p2_am > 0:
                at = sj.mlp(actor, jnp.concatenate([o, y], -1))
                ah = sj.mlp(actor, jnp.concatenate([o, zh], -1))
                l = l + a.p2_am * jnp.mean(jnp.sum((ah - at) ** 2, -1))
            return l
        l, g = jax.value_and_grad(loss)(ad)
        u, st = opt2.update(g, st, ad)
        return optax.apply_updates(ad, u), st, l

    def histories(out):
        """(n, T, H*10): at period t the last H of [obs_t[:8], a_{t-1}] -- what the deployed buffer holds (real_car /
        policy_runtime: hist.append(obs[:8], last_a)). Before 2026-10-17 this used a_t (one period ahead of deployment)."""
        a_prev = jnp.concatenate([jnp.zeros_like(out['a'][:, :1]), out['a'][:, :-1]], 1)
        f = jnp.concatenate([out['obs'][..., :8], a_prev], -1)              # (n, T, 10)
        f = jnp.pad(f, ((0, 0), (H - 1, 0), (0, 0)))
        idx = jnp.arange(a.T)[:, None] + jnp.arange(H)[None]
        return f[:, idx].reshape(f.shape[0], a.T, nh)

    @jax.jit
    def student_fly(ad, x0, i0, pid, p, teach):
        """The deployed RMA loop in sim (real_car's buffer): z_hat = phi(last H of [obs[:8], a_prev]), a = pi(o, z_hat);
        `teach` lanes use the true z (iteration 0)."""
        z = zvec(p)

        def run(x0, i0, q, pp, zz, tl):
            def pol(o, ps):
                buf, ap_ = ps
                buf = jnp.concatenate([buf[1:], jnp.concatenate([o[:8], ap_])[None]], 0)
                zh = sj.mlp(ad, buf.reshape(-1))
                mu = sj.mlp(actor, jnp.concatenate([o, jnp.where(tl, zz, zh)]))
                return mu, (buf, mu)
            ps0 = (jnp.zeros((1, H, 10)), jnp.zeros((1, 2)))
            return sj.rollout(P, pol, a.T, x0[None], i0[None], q[None], jax.tree_util.tree_map(lambda v: v[None], pp),
                              None, pstate=ps0)
        out = jax.vmap(run)(x0, i0, pid, p, z, teach)
        return jax.tree_util.tree_map(lambda v: v[:, 0], out), z

    buf = []
    for it in range(a.adapt_iters):
        nl = a.lanes // 2
        x0, i0, pid = sample_lanes(nl)
        key, kn, kp = jax.random.split(key, 3)
        p = sj.dr_params(kp, nl, p2dr)
        if a.p2_onpolicy:
            out, z = student_fly(adapt, x0, i0, pid, p, jnp.full((nl,), it == 0))
        else:
            out, z = fly(params, x0, i0, pid, p, jnp.zeros((nl, a.T, 2)))
        SIM_LAPS += float(np.sum(np.asarray(out['progress']) / np.asarray(P.L)[np.asarray(pid)]))
        sel = jnp.arange(0, a.T, a.p2_sub if a.p2_onpolicy else 1)
        X = histories(out)[:, sel].reshape(-1, nh)
        O = out['obs'][:, sel].reshape(-1, out['obs'].shape[-1])
        Y = jnp.broadcast_to(z[:, None], (z.shape[0], len(sel), NZ)).reshape(-1, NZ)
        ok = jnp.asarray(np.where(~np.asarray(out['failed'][:, sel]).reshape(-1))[0])
        if a.p2_onpolicy:
            buf.append((X[ok], Y[ok], O[ok]))
            buf = buf[-a.p2_keep:]
            X, Y, O = [jnp.concatenate([b_[i] for b_ in buf]) for i in range(3)]
        else:
            X, Y, O = X[ok], Y[ok], O[ok]
        for s_ in range(200):
            b = jnp.array(rng.integers(0, X.shape[0], 8192))
            adapt, st2, l = adapt_step(adapt, st2, X[b], Y[b], O[b])
        if it % 5 == 0 or it == a.adapt_iters - 1:
            log(event='adapt', it=it, loss=float(l), var=float(jnp.mean(jnp.var(Y, 0))),
                fail=float(np.asarray(out['failed'][:, -1]).mean()),
                ey=float(jnp.sqrt(jnp.mean(jnp.where(out['failed'], 0.0, out['err'][..., 0]) ** 2))))
    np.savez(os.path.join(a.out, 'rma_adapt.npz'), **{f'W{i}': np.asarray(W) for i, (W, b) in enumerate(adapt)},
             **{f'b{i}': np.asarray(b) for i, (W, b) in enumerate(adapt)}, hist=H)
log(event='done')
