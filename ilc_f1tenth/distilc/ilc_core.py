"""
The closed-loop Gauss-Newton ILC step on a batch of measured (or simulated) runs, from the NOMINAL model's
Jacobians along the given states (sim_jax): G[t, j] = C_t Phi_cl(t, j+1) B_j with Phi_cl built from A_t + B_t K_t
(K_t the network's own feedback through its observation, or the LQR's, or none), errors scaled by ERR_SCALE,
step = -beta (G'G + delta tr(G'G)/n I)^-1 G'e with its rms capped. Rows are masked by `valid`.
jac_mode: 'closed' (default), 'open' (K = 0), 'flip' (the 180-degree control: G negated).
"""
import jax
import jax.numpy as jnp
import numpy as np

import car_model as cm
import sim_jax as sj


def _box_qp(Hl, g, lo, hi, x0, iters, polish=4):
    """min 1/2 x'Hl x + g'x  s.t. lo <= x <= hi (Hl symmetric positive definite): FISTA (projected Nesterov gradient) with
    step 1 / L, L = the largest eigenvalue of Hl (power iteration, +5 %). Returns x and the KKT residual
    |x - clip(x - grad, lo, hi)|_inf (0 at the exact solution)."""
    v = jnp.ones(Hl.shape[0]) / jnp.sqrt(Hl.shape[0])

    def pw(v, _):
        w = Hl @ v
        return w / (jnp.linalg.norm(w) + 1e-30), None
    v, _ = jax.lax.scan(pw, v, None, length=40)
    L = 1.05 * (v @ (Hl @ v)) + 1e-12

    def body(c, _):
        x, y, t = c
        xn = jnp.clip(y - (Hl @ y + g) / L, lo, hi)
        tn = 0.5 * (1.0 + jnp.sqrt(1.0 + 4.0 * t * t))
        return (xn, xn + ((t - 1.0) / tn) * (xn - x), tn), None
    x0 = jnp.clip(x0, lo, hi)
    (x, _, _), _ = jax.lax.scan(body, (x0, x0, jnp.asarray(1.0, x0.dtype)), None, length=iters)
    # projected-Newton polish (Bertsekas 1982), 2026-12-06: FISTA alone stops ~0.3 % from the exact solution on real G's
    # (536 commands, cond ~1e3); fixing the active set it found and solving the free block exactly reaches the solution
    # (KKT residual ~1e-14 offline vs scipy BVLS). A round is kept if it does not raise the QP objective beyond float
    # rounding (1e-6 relative; a strict test rejects good rounds in float32); the returned point is the FISTA or polished
    # point with the smaller KKT residual, so the polish can never make the step worse.
    res = lambda z: jnp.max(jnp.abs(z - jnp.clip(z - (Hl @ z + g), lo, hi)))
    obj = lambda z: 0.5 * z @ (Hl @ z) + g @ z
    x_f = x
    for _ in range(polish):
        gr = Hl @ x + g
        act = ((x <= lo + 1e-9) & (gr > 0)) | ((x >= hi - 1e-9) & (gr < 0))
        f = (~act).astype(Hl.dtype)
        xa = jnp.where(act, x, 0.0)
        M = Hl * jnp.outer(f, f) + jnp.diag(1.0 - f)
        xn = jnp.clip(jnp.linalg.solve(M, jnp.where(act, xa, -(g + Hl @ xa))), lo, hi)
        x = jnp.where(obj(xn) <= obj(x) + 1e-6 * jnp.abs(obj(x)), xn, x)
    x = jnp.where(res(x) <= res(x_f), x, x_f)
    kkt = jnp.max(jnp.abs(x - jnp.clip(x - (Hl @ x + g), lo, hi)))
    return x, kkt


_GN_DUMP = __import__('os').environ.get('F1T_GN_DUMP')
_GN_N = [0]


def _dump_gn(G, e, Ap, Vf, lam, lo, hi, d, kkt):
    import os
    os.makedirs(_GN_DUMP, exist_ok=True)
    np.savez(f'{_GN_DUMP}/gn_{os.getpid()}_{_GN_N[0]:03d}.npz', G=G, e=e, Ap=Ap, Vf=Vf, lam=lam, lo=lo, hi=hi, d=d, kkt=kkt)
    _GN_N[0] += 1


def _gn_step(G, e, Ap, Vf, beta, delta, cap, box, box_iters, box_out='move'):
    """The damped GN step of the lifted problem. box None: -beta (G'G + lam I)^-1 G'e, rms-capped (as before).
    box (b_steer, b_current) (2026-12-04, user: "change the update law in a principled way to account for actuation limits"):
    the step is the solution of the SAME regularized least squares restricted to the actuator box, |u + du| <= b per channel
    (normalized units, 1 = the steering lock / current limit), i.e. constrained norm-optimal ILC (a box QP) instead of the
    unconstrained solve followed by the plant's clamp. A measured command already past the box is first moved onto it
    (u0 = clip(u); the smooth clamp applies it the same to within its knee, and the linear prediction carries that move),
    so 0 is feasible for the remaining step d and beta * d and the rms cap keep it feasible: targets u0 + beta s d stay inside."""
    H = G.T @ G
    n = H.shape[0]
    lam = delta * jnp.trace(H) / n + 1e-9
    if box is None:
        step = -beta * jnp.linalg.solve(H + lam * jnp.eye(n), G.T @ e)
        rms = jnp.sqrt(jnp.sum(step ** 2) / (2 * jnp.maximum(jnp.sum(Vf), 1.0)))
        step = step * jnp.minimum(1.0, cap / (rms + 1e-12))
        return step, jnp.asarray(0.0)
    b = jnp.tile(jnp.asarray(box, H.dtype), Ap.shape[0])
    u = Ap.reshape(-1)
    vrow = jnp.repeat(Vf, 2) > 0
    if box_out == 'hold':
        # (2026-12-06 fix) a command measured past the box is NOT moved onto it: the step may move it inward, never further out
        # (bounds [min(-b - u, 0), max(b - u, 0)], so 0 stays feasible). 'move' (the first version) put such rows on the box for
        # free and carried G d0 in the prediction; for the sim-trained networks (|u| up to 1.8, closed-loop G columns up to 4e6)
        # that prediction was meaningless (|G d0| 1.3e4 vs |e| 10, J_pred ~1e16) and the forced move retrained saturated outputs.
        u0 = u
        lo = jnp.minimum(-b - u, 0.0)
        hi = jnp.maximum(b - u, 0.0)
    else:
        u0 = jnp.where(vrow, jnp.clip(u, -b, b), u)
        lo = jnp.where(vrow, -b - u0, jnp.minimum(-b - u0, 0.0))
        hi = jnp.where(vrow, b - u0, jnp.maximum(b - u0, 0.0))
    d0 = u0 - u                                       # 'move': the free move onto the box (rows past the limit only); 'hold': 0
    e0 = e + G @ d0
    Hl = H + lam * jnp.eye(n)
    g = G.T @ e0
    x_unc = -jnp.linalg.solve(Hl, g)
    d, kkt = _box_qp(Hl, g, lo, hi, x_unc, box_iters)
    if _GN_DUMP:                                      # debug only (F1T_GN_DUMP=dir): the step's inputs, to check the solver offline
        jax.debug.callback(_dump_gn, G, e, Ap, Vf, lam, lo, hi, d, kkt)
    rms = jnp.sqrt(jnp.sum((beta * d) ** 2) / (2 * jnp.maximum(jnp.sum(Vf), 1.0)))
    step = d0 + beta * d * jnp.minimum(1.0, cap / (rms + 1e-12))
    return step, kkt


def make_gn(P, T, policy_fn, beta=0.5, delta=0.05, cap=0.05, jac_mode='closed', feedback='policy', err_scale=None, nz=0,
            zphi=None, zh=0, box=None, box_iters=600, box_out='move'):
    """Returns gn(params, xs (n, T+1, 10), idx (n, T), a (n, T, 2) normalized, pid (n,), valid (n, T), err (n, T, NE))
    -> step (n, T, 2), J, J_pred. feedback: 'policy' (K from policy_fn(params, obs)), 'expert' (the plan's LQR,
    for the per-track ILC baseline), 'none'. nz > 0: the network also takes a per-step context z (n, T, nz), appended
    to the observation and held FIXED in K (RMA: z_hat = phi(measured history), part of the input); gn(..., Z)."""
    p0 = sj.nominal_params(1)
    p1 = {k: v[0] for k, v in p0.items()}

    def lane(params, X, I, Ap, q, V, E, Z=None):
        def one(x, i, a, z=None):
            A = jax.jacfwd(lambda xx: sj.step(xx, a * sj.A_SCALE + sj.A_OFF, p1))(x)
            B = jax.jacfwd(lambda aa: sj.step(x, aa * sj.A_SCALE + sj.A_OFF, p1))(a)
            C = jax.jacfwd(lambda xx: sj.features(P, q, i, xx)[1])(x)
            if jac_mode == 'open' or feedback == 'none':
                K = jnp.zeros((2, sj.NXS))
            elif feedback == 'expert':
                K = jax.jacfwd(lambda xx: (sj.expert_action(P, q, i, xx) - sj.A_OFF) / sj.A_SCALE)(x)
            else:
                obs = (lambda xx: sj.features(P, q, i, xx)[0]) if z is None else \
                    (lambda xx: jnp.concatenate([sj.features(P, q, i, xx)[0], z]))
                K = jax.jacfwd(lambda xx: policy_fn(params, obs(xx)))(x)
            return A, B, C, K
        A, B, C, K = jax.vmap(one)(X[:-1], I, Ap) if Z is None else jax.vmap(one)(X[:-1], I, Ap, Z)
        Acl = A + jnp.einsum('tij,tjk->tik', B, K)

        def body(Vc, t):
            rows = jnp.einsum('ij,kjl->kil', C[t], Vc)
            Vn = jnp.einsum('ij,kjl->kil', Acl[t], Vc)
            Vn = Vn.at[t].set(B[t])
            return Vn, rows
        _, rows = jax.lax.scan(body, jnp.zeros((T, sj.NXS, 2)), jnp.arange(T))
        w = 1.0 / jnp.array(sj.ERR_SCALE if err_scale is None else err_scale)
        Vf = V.astype(jnp.float32)
        G = rows * w[None, None, :, None] * Vf[:, None, None, None] * Vf[None, :, None, None]
        G = jnp.transpose(G, (0, 2, 1, 3)).reshape(T * sj.NE, T * 2)
        if jac_mode == 'flip':
            G = -G
        e = (E * w[None, :] * Vf[:, None]).reshape(-1)
        step, _kkt = _gn_step(G, e, Ap, Vf, beta, delta, cap, box, box_iters, box_out)
        e_pred = e + G @ step
        return step.reshape(T, 2) * Vf[:, None], 0.5 * jnp.sum(e ** 2), 0.5 * jnp.sum(e_pred ** 2)

    if zphi is not None:
        # (2026-11-06, runs/screen/CAR_SIGNIF_1106.md B) RMA: the policy reaction through z_hat = phi(h_t), h_t the last zh entries of
        # [obs_k[:8], a_{k-1}] (oldest first), not held fixed: the chain carries each impulse's history of observation and action changes,
        # du_t = K_t dx_t + Kz_t Jphi(h_t) dh_t (+ the impulse itself), dx_{t+1} = A_t dx_t + B_t du_t. HV (n, T, zh*10): the measured h_t.
        jphi_ = [(jnp.asarray(W), jnp.asarray(b)) for W, b in zphi]

        def lane_z(params, X, I, Ap, q, V, E, Z, HV):
            def one(x, i, a, z):
                A = jax.jacfwd(lambda xx: sj.step(xx, a * sj.A_SCALE + sj.A_OFF, p1))(x)
                B = jax.jacfwd(lambda aa: sj.step(x, aa * sj.A_SCALE + sj.A_OFF, p1))(a)
                C = jax.jacfwd(lambda xx: sj.features(P, q, i, xx)[1])(x)
                K = jax.jacfwd(lambda xx: policy_fn(params, jnp.concatenate([sj.features(P, q, i, xx)[0], z])))(x)
                Kz = jax.jacfwd(lambda zz: policy_fn(params, jnp.concatenate([sj.features(P, q, i, x)[0], zz])))(z)
                Co = jax.jacfwd(lambda xx: sj.features(P, q, i, xx)[0][:8])(x)
                return A, B, C, K, Kz, Co
            A, B, C, K, Kz, Co = jax.vmap(one)(X[:-1], I, Ap, Z)
            Jp = jax.vmap(jax.jacfwd(lambda h: sj.mlp(jphi_, h)))(HV)              # (T, nz, zh*10)

            def body(carry, t):
                Vc, Ob, Ab, dp = carry
                do8 = jnp.einsum('ij,kjl->kil', Co[t], Vc)
                Ob = jnp.concatenate([Ob[:, 1:], do8[:, None]], 1)
                Ab = jnp.concatenate([Ab[:, 1:], dp[:, None]], 1)
                dh = jnp.concatenate([Ob, Ab], 2).reshape(T, zh * 10, 2)
                dz = jnp.einsum('ij,kjl->kil', Jp[t], dh)
                du = jnp.einsum('ij,kjl->kil', K[t], Vc) + jnp.einsum('ij,kjl->kil', Kz[t], dz)
                du = du.at[t].set(jnp.eye(2))
                rows = jnp.einsum('ij,kjl->kil', C[t], Vc)
                Vn = jnp.einsum('ij,kjl->kil', A[t], Vc) + jnp.einsum('ij,kjl->kil', B[t], du)
                return (Vn, Ob, Ab, du), rows
            init = (jnp.zeros((T, sj.NXS, 2)), jnp.zeros((T, zh, 8, 2)), jnp.zeros((T, zh, 2, 2)), jnp.zeros((T, 2, 2)))
            _, rows = jax.lax.scan(body, init, jnp.arange(T))
            w = 1.0 / jnp.array(sj.ERR_SCALE if err_scale is None else err_scale)
            Vf = V.astype(jnp.float32)
            G = rows * w[None, None, :, None] * Vf[:, None, None, None] * Vf[None, :, None, None]
            G = jnp.transpose(G, (0, 2, 1, 3)).reshape(T * sj.NE, T * 2)
            e = (E * w[None, :] * Vf[:, None]).reshape(-1)
            step, _kkt = _gn_step(G, e, Ap, Vf, beta, delta, cap, box, box_iters, box_out)
            e_pred = e + G @ step
            return step.reshape(T, 2) * Vf[:, None], 0.5 * jnp.sum(e ** 2), 0.5 * jnp.sum(e_pred ** 2)
        lane_z.raw = lane_z
        return jax.jit(jax.vmap(lane_z, in_axes=(None, 0, 0, 0, 0, 0, 0, 0, 0)))
    if nz:
        return jax.jit(jax.vmap(lane, in_axes=(None, 0, 0, 0, 0, 0, 0, 0)))
    return jax.jit(jax.vmap(lane, in_axes=(None, 0, 0, 0, 0, 0, 0)))


def pad_runs(runs, T, nx=9):
    """Stack real runs (real_car.run dicts) to (n, T+1, ...) arrays with a validity mask (rows before the end of the
    run, minus 8 periods before a failure)."""
    n = len(runs)
    xs = np.zeros((n, T + 1, nx))
    idx = np.zeros((n, T), np.int32)
    a = np.zeros((n, T, 2))
    err = np.zeros((n, T, sj.NE))
    valid = np.zeros((n, T), bool)
    for k, r in enumerate(runs):
        m = min(len(r['x']), T)
        if m == 0:
            continue
        xs[k, :m] = r['x'][:m]
        xs[k, m:] = r['x'][m - 1]
        idx[k, :m] = r['idx'][:m]
        idx[k, m:] = r['idx'][m - 1]
        a[k, :m] = r['a'][:m]
        err[k, :m] = r['err'][:m]
        mv = m - 8 if r['failed'] else m
        valid[k, :max(mv, 0)] = True
    return xs, idx, a, err, valid
