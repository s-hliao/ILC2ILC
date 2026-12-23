"""(2026-12-19) EXPLORATORY (not the paper's step): the Gauss-Newton step taken in the NETWORK's function space.

The stage's step is time-indexed: du_k per control step, regularized by ||du||^2. On the pendulum (encoder zero +2 deg) the fix is a
state-feedback change (du* = pi(true angle) - pi(seen angle)); a time-indexed step barely points at it (cos 0.12-0.20) and its
refit does little, while the refit of du* removes the fault (diagnostics/diag_1218/pend_step_decomp.py). Here the same linearized
rows r + G du are minimized over the network parameters at first order,
    du_k = dpi/dtheta(o_k) dtheta,     min ||r + G du||^2 + lam ||dtheta||^2
    dtheta = -beta J' (J J' + lam I)^-1 r,   J = G dpi/dtheta  (rows x params, by vector-Jacobian products),  lam = delta tr(JJ') / rows
(the action-space regularizer becomes the network's tangent kernel: corrections are shared between steps with similar observations,
i.e. they belong to STATES, which is what the refit can represent). One solve over ALL segments of the iteration (they share theta).
Then du on the measured observations (jvp), scaled to rms <= cap over all steps; the stage's targets a + du and refit are unchanged.
diagnostics/diag_1218/pend_ntk.py: cos(du, du*) 0.63-0.65 on room_c0 (time-indexed 0.20), refit stop hits 47 -> 27-32.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree


def ntk_step(pi, pol, segs, delta=1.0, beta=0.5, cap=0.03, chunk=64):
    """pi(pol, obs (N, D)) -> actions (N, 12). segs: list of dict(obs (nk, D), G (rows, nk * 12), rows (rows,)).
    Returns the list of du (nk, 12) per segment and info."""
    th0, unravel = ravel_pytree(pol)
    offs = np.cumsum([0] + [len(s['obs']) for s in segs])
    OBS = jnp.asarray(np.concatenate([s['obs'] for s in segs]), jnp.float32)
    Ntot = len(OBS)
    f = lambda tv: pi(unravel(tv), OBS)
    _, vjp = jax.vjp(f, th0)
    vj = jax.jit(jax.vmap(lambda c: vjp(c)[0]))
    rows = np.concatenate([s['rows'] for s in segs]).astype(np.float64)
    owner = np.concatenate([np.full(len(s['rows']), i) for i, s in enumerate(segs)])
    local = np.concatenate([np.arange(len(s['rows'])) for s in segs])
    nrow = len(rows)
    Jm = np.zeros((nrow, th0.shape[0]), np.float32)
    for i0 in range(0, nrow, chunk):
        i1 = min(nrow, i0 + chunk)
        C = np.zeros((chunk, Ntot, 12), np.float32)
        for q, i in enumerate(range(i0, i1)):
            sg = segs[owner[i]]; nk = len(sg['obs'])
            C[q, offs[owner[i]]:offs[owner[i]] + nk] = sg['G'][local[i]].reshape(nk, 12)
        Jm[i0:i1] = np.asarray(vj(jnp.asarray(C)))[:i1 - i0]
    JJ = Jm.astype(np.float64) @ Jm.T.astype(np.float64)
    lam = delta * np.trace(JJ) / nrow
    alpha = np.linalg.solve(JJ + lam * np.eye(nrow), rows)
    dth = -beta * (Jm.T.astype(np.float64) @ alpha)
    _, jvp_lin = jax.linearize(f, th0)
    du = np.array(jvp_lin(jnp.asarray(dth, jnp.float32)), np.float64)
    r = float(np.sqrt(np.mean(du ** 2)))
    sc = min(1.0, cap / max(r, 1e-12))
    du *= sc
    pred = 0.0
    for i, sg in enumerate(segs):
        pred += float(np.sum((sg['rows'] + sg['G'] @ du[offs[i]:offs[i + 1]].ravel()) ** 2))
    return [du[offs[i]:offs[i + 1]] for i in range(len(segs))], dict(rms=r * sc, scale=sc, nrow=nrow, J_pred=pred / max(nrow, 1),
                                                                    J_lin=float(np.sum(rows ** 2)) / max(nrow, 1))
