#!/usr/bin/env python3
"""
lotf_stage.py (2026-12-06, user: "add a baseline" -> LOTF-style, AskUserQuestion answer): the "learning on the fly" baseline
(Pan et al., RA-L 2025, arXiv 2508.21065) on the car, with the SAME trials as our stage (hw_stage.py): per car, per iteration one trial
of --trial-laps laps from the start line (slow rolling launch, seed + 100 it), the same lap budget, the same its/it<k>_<car>_policy.npz
output, so ladder_eval.py scores it exactly as our arms. Only the update between trials differs:

  1. residual dynamics: an ensemble of --ens MLPs fitted to the MEASURED transitions of every trial so far (replay of all data): the
     residual acceleration of (vx, vy, yaw rate), (x_{k+1} - f_nom(x_k, a_k))[3:6] / dt, from the measured state and the commanded action
     (warm-started across iterations);
  2. policy: back-propagation through time through the differentiable nominal model PLUS the ensemble-mean residual (treated as a
     constant: no gradient through the residual, as LOTF), short horizon (--horizon periods) from measured trial states, loss = our task
     error (e_y / 0.1, speed / 0.24: the stage's --err-scale rows), Adam.

The model used for BPTT and for the residual target is car_model.dynamics with RK4 at --sub substeps per 25 ms period (10 -> 2.5 ms;
the stage's sim uses 100; the residual absorbs the difference since it is fitted against this same model).
PPO + DR (MLP) networks only; RMA not supported (the adaptation module's history path would need BPTT through it).
Settings chosen once, before any result, not tuned on the evaluation.
"""
import argparse
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument('--policy', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--cars', nargs='+', required=True)
ap.add_argument('--goal', required=True)
ap.add_argument('--iters', type=int, default=8)
ap.add_argument('--trial-laps', type=float, default=2.0)
ap.add_argument('--seed', type=int, default=9001)
ap.add_argument('--launch', type=float, nargs=2, default=[1.0, 8.0])
ap.add_argument('--skip-launch', type=float, default=0.5)
ap.add_argument('--err-scale', type=float, nargs=6, default=[0.1, 1e9, 1e9, 1e9, 1e9, 0.24])
ap.add_argument('--horizon', type=int, default=20, help='BPTT periods (0.5 s)')
ap.add_argument('--batch', type=int, default=64, help='BPTT start states per car per step')
ap.add_argument('--pol-steps', type=int, default=25, help='BPTT Adam steps per trial. 2026-12-06 sanity check (3 cars, no residual): the nominal-model loss falls with every step but the real rms e_y rises (10: 0.033, 25: 0.029-0.032, 50: 0.045-0.057, 300: 0.073-0.095 vs base 0.022-0.029; 300 with the residual crashed all 3 smoke cars), so the least harmful, 25')
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--ens', type=int, default=3)
ap.add_argument('--res-hidden', type=int, default=64)
ap.add_argument('--res-steps', type=int, default=1500)
ap.add_argument('--res-lr', type=float, default=1e-3)
ap.add_argument('--sub', type=int, default=10)
a = ap.parse_args()
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import distilc_paths                             # noqa: E402,F401  (distilc's folders)

import jax                                       # noqa: E402
import jax.numpy as jnp                          # noqa: E402
import numpy as np                               # noqa: E402
import optax                                     # noqa: E402

import bank                                      # noqa: E402
import car_model as cm                           # noqa: E402
import real_car as rc                            # noqa: E402
import sim_jax as sj                             # noqa: E402

PER_STEP = ('x', 'x_true', 'obs', 'obs_true', 'mu', 'a', 'err', 'err_true', 'idx', 'applied')
O = cm.jax_ops()
DT = sj.DT
PNOM = {k: v[0] for k, v in sj.nominal_params(1).items()}
A_SCALE, A_OFF = jnp.array(cm.A_SCALE), jnp.array(cm.A_OFF)
W_ERR = jnp.array([0.0 if s > 1e8 else 1.0 / s ** 2 for s in a.err_scale])
RES_IN_SC = jnp.array([3.0, 1.0, 3.0, 40.0, 0.4, 20.0, 1.0, 1.0])     # vx, vy, r, w, delta, I, a_n (2)
RES_OUT_SC = jnp.array([5.0, 5.0, 20.0])


def f_nom(x, a_phys):
    h = DT / a.sub

    def body(_, x):
        k1 = cm.dynamics(x, a_phys, PNOM, O)
        k2 = cm.dynamics(x + h / 2 * k1, a_phys, PNOM, O)
        k3 = cm.dynamics(x + h / 2 * k2, a_phys, PNOM, O)
        k4 = cm.dynamics(x + h * k3, a_phys, PNOM, O)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x.at[6].set(jnp.maximum(x[6], 0.0))
    return jax.lax.fori_loop(0, a.sub, body, x)


def res_in(x, an):
    return jnp.concatenate([x[3:9], an]) / RES_IN_SC


def mlp(ps, o):
    h = o
    for W, b in ps[:-1]:
        h = jnp.tanh(h @ W + b)
    W, b = ps[-1]
    return h @ W + b


def ens_mean(E, x, an):                       # E: stacked ensemble params (leading axis = member)
    return jnp.mean(jax.vmap(lambda q: mlp(q, res_in(x, an)))(E), 0) * RES_OUT_SC


def init_ens(key):
    def one(k):
        ks = jax.random.split(k, 3)
        sz = [8, a.res_hidden, a.res_hidden, 3]
        return [(jax.random.normal(kk, (i, o)) * np.sqrt(1.0 / i) * (0.1 if j == 2 else 1.0), jnp.zeros(o))
                for j, (kk, i, o) in enumerate(zip(ks, sz[:-1], sz[1:]))]
    return jax.vmap(one)(jax.random.split(key, a.ens))


def main():
    rs = np.random.default_rng(a.seed)
    plan = bank.load_bank([a.goal])[0]
    P = sj.Plans([plan], [plan['name']])
    d = np.load(a.policy)
    nl = len([k for k in d.files if k.startswith('W')])
    assert not ('mode' in d.files and str(d['mode']) == 'rma'), 'LOTF baseline: MLP (PPO + DR) networks only'
    base = [(jnp.array(d[f'W{i}'], jnp.float32), jnp.array(d[f'b{i}'], jnp.float32)) for i in range(nl)]
    C = len(a.cars)
    stack = lambda trees: jax.tree_util.tree_map(lambda *z: jnp.stack(z), *trees)
    params = stack([base] * C)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(a.lr))
    ost = jax.vmap(opt.init)(params)
    E = jax.vmap(init_ens)(jax.random.split(jax.random.PRNGKey(a.seed), C))
    ropt = optax.adam(a.res_lr)
    rst = jax.vmap(ropt.init)(E)
    its_dir = os.path.join(a.out, 'its')
    os.makedirs(its_dir, exist_ok=True)

    def save_its(k):
        for ci, c in enumerate(a.cars):
            np.savez(os.path.join(its_dir, f'it{k}_{c}_policy.npz'),
                     **{f'W{i}': np.asarray(params[i][0][ci]) for i in range(nl)}, **{f'b{i}': np.asarray(params[i][1][ci]) for i in range(nl)})

    # ---- residual fit (all cars at once): minibatch MSE per ensemble member, each on its own bootstrap order
    @jax.jit
    def res_step(E, rst, X, AN, Y, Wt, key):
        def loss(Ec, x, an, y, w, k):
            def member(q, kk):
                ii = jax.random.randint(kk, (512,), 0, x.shape[0])
                pred = jax.vmap(lambda xx, aa: mlp(q, res_in(xx, aa)))(x[ii], an[ii])
                return jnp.sum(w[ii, None] * (pred - y[ii] / RES_OUT_SC) ** 2) / (jnp.sum(w[ii]) * 3 + 1e-6)
            return jnp.sum(jax.vmap(member)(Ec, jax.random.split(k, a.ens)))
        ks = jax.random.split(key, C)
        l, g = jax.vmap(jax.value_and_grad(loss))(E, X, AN, Y, Wt, ks)
        u, rst = jax.vmap(ropt.update)(g, rst, E)
        return optax.apply_updates(E, u), rst, l

    # ---- BPTT through nominal + residual (residual stop-gradient), from measured states
    def bptt_loss(ps, Ec, x0, i0):
        def one(x, i):
            def body(c, _):
                x, i = c
                i = sj.project(P, 0, i, x[:2])
                obs, err = sj.features(P, 0, i, x)
                an = mlp(ps, obs)
                xn = f_nom(x, an * A_SCALE + A_OFF)
                r = jax.lax.stop_gradient(ens_mean(Ec, x, an))
                xn = xn.at[3:6].add(DT * r)
                return (xn, i), jnp.sum(W_ERR * err ** 2)
            _, ls = jax.lax.scan(body, (x, i), None, length=a.horizon)
            return jnp.mean(ls)
        return jnp.mean(jax.vmap(one)(x0, i0))

    @jax.jit
    def pol_step(params, ost, E, X0, I0):
        l, g = jax.vmap(jax.value_and_grad(bptt_loss))(params, E, X0, I0)
        u, ost = jax.vmap(opt.update)(g, ost, params)
        return optax.apply_updates(params, u), ost, l

    f_nom_b = jax.jit(jax.vmap(f_nom))
    buf = {c: dict(x=[], an=[], y=[], idx=[]) for c in a.cars}
    log, real_laps, crashes = [], {c: 0.0 for c in a.cars}, {c: 0 for c in a.cars}
    t0 = time.time()
    save_its(0)
    key = jax.random.PRNGKey(a.seed + 1)
    for it in range(a.iters):
        jobs = []
        for ci, c in enumerate(a.cars):
            pol = [(np.asarray(params[i][0][ci]), np.asarray(params[i][1][ci])) for i in range(nl)]
            jobs.append(dict(car_name=c, plan=plan, policy=pol, laps=a.trial_laps + 0.05, s0=0.0, pert=rs.uniform(-0.1, 0.1, 5),
                             seed=a.seed + 100 * it, launch=dict(v0=0.6, v_hand=float(a.launch[0]), current=float(a.launch[1]))))
        res = rc.run_many(jobs)
        stats = {}
        for c, r in zip(a.cars, res):
            h = max(int(r.get('handover', 0)), 0)
            for n in PER_STEP:
                if n in r:
                    r[n] = r[n][h:]
            real_laps[c] += max(float(r['laps']), 0.0)
            crashes[c] += int(bool(r['failed']))
            x, an, err = np.asarray(r['x']), np.asarray(r['a']), np.asarray(r['err'])
            n = len(x)
            ok = np.nonzero(np.abs(err[:, 5]) < a.skip_launch)[0] if a.skip_launch > 0 else np.arange(n)
            k0 = ok[0] if len(ok) else n
            if n - k0 >= 3:
                xk, ak, xk1 = x[k0:n - 1], an[k0:n - 1], x[k0 + 1:n]
                pred = np.asarray(f_nom_b(jnp.array(xk), jnp.array(ak) * A_SCALE + A_OFF))
                buf[c]['x'].append(xk); buf[c]['an'].append(ak); buf[c]['idx'].append(np.asarray(r['idx'])[k0:n - 1])
                buf[c]['y'].append((xk1[:, 3:6] - pred[:, 3:6]) / DT)
            lm = rc.lap_metrics(r, plan)
            stats[c] = dict(ey=lm.get('rms_ey'), fail=bool(r['failed']), laps=round(float(r['laps']), 2))
        # pad the per-car buffers to one length (weights 0 on padding) for the vmapped fits
        Nmax = max(sum(len(v) for v in buf[c]['x']) for c in a.cars)
        def padcat(c, k, dim):
            z = np.concatenate(buf[c][k]) if buf[c][k] else np.zeros((0, dim))
            return np.concatenate([z, np.zeros((Nmax - len(z),) + z.shape[1:])]), len(z)
        X, AN, Y, I, Wt = [], [], [], [], []
        for c in a.cars:
            xx, m = padcat(c, 'x', 9); X.append(xx)
            AN.append(padcat(c, 'an', 2)[0]); Y.append(padcat(c, 'y', 3)[0])
            ii = np.concatenate(buf[c]['idx']) if buf[c]['idx'] else np.zeros(0, int)
            I.append(np.concatenate([ii, np.zeros(Nmax - len(ii), int)]))
            Wt.append((np.arange(Nmax) < m).astype(np.float32))
        X, AN, Y, I, Wt = (jnp.array(np.stack(z)) for z in (X, AN, Y, I, Wt))
        X, AN, Y = X.astype(jnp.float32), AN.astype(jnp.float32), Y.astype(jnp.float32)
        for s in range(a.res_steps):
            key, k = jax.random.split(key)
            E, rst, rl = res_step(E, rst, X, AN, Y, Wt, k)
        # policy BPTT: start states drawn from each car's valid buffer
        cnt = np.asarray(Wt.sum(1)).astype(int)
        for s in range(a.pol_steps):
            sel = np.stack([rs.integers(0, max(cn, 1), a.batch) for cn in cnt])
            X0 = jnp.take_along_axis(X, jnp.array(sel)[..., None], 1)
            I0 = jnp.take_along_axis(I, jnp.array(sel), 1).astype(jnp.int32)
            params, ost, pl_ = pol_step(params, ost, E, X0, I0)
            if s == 0:
                l_first = np.asarray(pl_)
        save_its(it + 1)
        rec = dict(it=it, t=round(time.time() - t0, 1), res_loss=float(np.mean(np.asarray(rl))),
                   bptt_loss=[float(np.mean(l_first)), float(np.mean(np.asarray(pl_)))],
                   ey=float(np.nanmean([v['ey'] if v['ey'] is not None else np.nan for v in stats.values()])),
                   fails=int(sum(v['fail'] for v in stats.values())))
        log.append(dict(rec, cars=stats))
        print(json.dumps(rec), flush=True)
    json.dump(dict(args=vars(a), log=log, real_laps=real_laps, crashes=crashes, seconds=time.time() - t0),
              open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
