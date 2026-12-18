"""(2026-12-06) The Gauss-Newton step under the action box, numpy version of the car's ilc_core._gn_step(box, box_out='hold').

    d* = argmin_{lo <= d <= hi}  1/2 ||e + G d||^2 + lam/2 ||d||^2,     u_opt = u + beta d*

lo = min(-b - u, 0), hi = max(b - u, 0): an action inside the box may move anywhere inside it; one already past it (the
policy's raw output) may only move inward ('hold'). Without active bounds d* = -(G'G + lam I)^-1 G'e, the old step.
Feasible set convex and u + d* feasible -> u + t d* feasible for every t in [0, 1], so beta and the rms cap keep it.
Solver: FISTA (projected accelerated gradient, step 1/L, L by power iteration), then projected Newton
(Bertsekas 1982: Newton step on the free block, scaled gradient on the active set, Armijo search along the projection
arc; until the KKT residual < tol, at most 60 rounds); returns whichever of the two has the
smaller KKT residual ||d - clip(d - grad)||.
"""
import numpy as np


def kkt(H, g0, d, lo, hi):
    gr = H @ d + g0
    return float(np.linalg.norm(d - np.clip(d - gr, lo, hi)))


def box_gn(G, e, lam, u, b=1.0, iters=600, polish=60, N=None, tol=1e-9):
    u = np.asarray(u, np.float64).ravel()
    lo = np.minimum(-b - u, 0.0)
    hi = np.maximum(b - u, 0.0)
    N = G.T @ G if N is None else N
    H = N + lam * np.eye(N.shape[0])
    g0 = G.T @ e
    v = np.random.default_rng(0).standard_normal(H.shape[0])
    for _ in range(30):
        v = H @ v; v /= np.linalg.norm(v)
    L = float(v @ H @ v) * 1.01
    x = np.zeros_like(g0); y = x.copy(); t = 1.0
    for _ in range(iters):
        xn = np.clip(y - (H @ y + g0) / L, lo, hi)
        tn = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        y = xn + (t - 1) / tn * (xn - x)
        x, t = xn, tn
    best, rb = x, kkt(H, g0, x, lo, hi)
    f = lambda z: 0.5 * z @ (H @ z) + g0 @ z
    z, fz = x.copy(), None
    for _ in range(polish):                      # projected Newton with an Armijo search along the projection arc
        if rb < tol:
            break
        gr = H @ z + g0
        fz = f(z) if fz is None else fz
        eps = min(1e-6, kkt(H, g0, z, lo, hi))
        act = ((z <= lo + eps) & (gr > 0)) | ((z >= hi - eps) & (gr < 0))
        F = ~act
        p = -gr / L
        if F.any():
            p[F] = -np.linalg.solve(H[np.ix_(F, F)], gr[F])
        a_ = 1.0
        for _ in range(40):
            zn = np.clip(z + a_ * p, lo, hi)
            fn = f(zn)
            if fn <= fz + 1e-4 * gr @ (zn - z):
                break
            a_ *= 0.5
        z, fz = zn, fn
        r = kkt(H, g0, z, lo, hi)
        if r < rb:
            best, rb = z, r
    return best, dict(kkt=rb, at_bound=float(np.mean((best <= lo + 1e-9) | (best >= hi - 1e-9))), L=L)
