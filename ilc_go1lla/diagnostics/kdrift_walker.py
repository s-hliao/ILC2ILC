"""kdrift_walker.py, with the LINEARITY check (lin error by quartile of |o'_t - o_t|) of the old kdrift_walker_lin.py.
(2026-12-07; reviewer: least squares on point labels fixes values, not d pi/dx) = car_kdrift.py / kdrift_pogo.py for the goal walker.
Refit k -> k+1 (pi_0 = --params, pi_{k+1} = RUN/policy_it{k}.pkl): fly pi_k and pi_{k+1} on the deployment --case, 8 bearings x 1 m (the
practised distance), same start -> obs_state o_t, o'_t (aligned by step, up to the earlier fall); du_t = pi_{k+1}(o_t) - pi_k(o_t);
dJ_t = J_{k+1}(o_t) - J_k(o_t) with J = d pi / d obs_state (jax); m_t = dJ_t (o'_t - o_t). Prints per k: rms |du|, rms |m|, ratio,
median / 90th pct of |dJ|_F / |J|_F.   python diagnostics/kdrift_walker.py --params P --case C RUN [RUN ...]"""
import argparse, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax, jax.numpy as jnp                              # noqa: E402
from ilc_go1lla import srb as S, goalstage as GS          # noqa: E402
from ilc_go1lla.zeroshot_cases import parse_case                    # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument('--params', required=True)
ap.add_argument('--case', required=True)
ap.add_argument('runs', nargs='+')
a = ap.parse_args()
W = GS.GoalSimWalker(a.params, 'vel2', **parse_case(a.case))
KIN = S.LegKin(W.env.mj_model)
norm0, pol0 = W.params[0], W.params[1]
net = W.net
pi = lambda pol, o: jnp.tanh(jnp.split(net.policy_network.apply(norm0, pol, {'state': o}), 2, axis=-1)[0])
Jf = jax.jit(jax.vmap(jax.jacfwd(pi, argnums=1), in_axes=(None, 0)))
pif = jax.jit(pi)
BEAR = np.arange(8) * 45.0 + 22.5
GOALS = [np.array([np.cos(np.radians(b)), np.sin(np.radians(b))], np.float32) for b in BEAR]


def fly(pol):
    W.params = (norm0, pol) + tuple(W.params[2:]); W._roll = jax.jit(W._rollout, static_argnames=('n',))
    outs = []
    for g in GOALS:
        o = W.rollout(g, GS.walk_steps(g)); kf = S.fall_index_feet(o, KIN)
        outs.append((o['obs_state'], len(o['obs_state']) if kf is None else kf))
    return outs


for run in a.runs:
    pols = [pol0] + [pickle.load(open(os.path.join(run, f'policy_it{k}.pkl'), 'rb'))['pol'] for k in range(10)
                     if os.path.exists(os.path.join(run, f'policy_it{k}.pkl'))]
    rows = []
    for k in range(len(pols) - 1):
        f0, f1 = fly(pols[k]), fly(pols[k + 1])
        du, mm, rel = [], [], []; LIN, DIST = [], []
        for (o0, n0), (o1, n1) in zip(f0, f1):
            n = min(n0, n1)
            if n < 2:
                continue
            x = jnp.asarray(o0[:n])
            d = np.asarray(pif(pols[k + 1], x) - pif(pols[k], x))
            J0, J1 = np.asarray(Jf(pols[k], x)), np.asarray(Jf(pols[k + 1], x))
            dJ = J1 - J0
            dp = np.asarray(pif(pols[k], jnp.asarray(o1[:n])) - pif(pols[k], x)); lp = np.einsum('tij,tj->ti', J0, o1[:n] - o0[:n])
            LIN.append(np.linalg.norm(dp - lp, axis=1) / np.maximum(np.linalg.norm(dp, axis=1), 1e-9)); DIST.append(np.linalg.norm(o1[:n] - o0[:n], axis=1))
            du.append(d); mm.append(np.einsum('tij,tj->ti', dJ, o1[:n] - o0[:n]))
            rel.append(np.linalg.norm(dJ, axis=(1, 2)) / np.maximum(np.linalg.norm(J0, axis=(1, 2)), 1e-9))
        du, mm, rel = np.concatenate(du), np.concatenate(mm), np.concatenate(rel)
        row = dict(k=k, rms_du=float(np.sqrt(np.mean(du ** 2))), rms_m=float(np.sqrt(np.mean(mm ** 2))),
                   ratio=float(np.sqrt(np.mean(mm ** 2)) / max(np.sqrt(np.mean(du ** 2)), 1e-12)),
                   med_rel_dJ=float(np.median(rel)), p90_rel_dJ=float(np.percentile(rel, 90)))
        LIN, DIST = np.concatenate(LIN), np.concatenate(DIST); qs = np.quantile(DIST, [0.25, 0.5, 0.75]); bins = np.digitize(DIST, qs)
        row['lin_err_median_by_dist_quartile'] = [float(np.median(LIN[bins == b])) for b in range(4)]; row['dist_quartile_edges'] = [float(q) for q in qs]
        rows.append(row); print(os.path.basename(run.rstrip('/')), json.dumps({q: round(v, 4) if isinstance(v, float) else v for q, v in row.items()}), flush=True)
    json.dump(rows, open(run.rstrip('/') + '.kdrift.json', 'w'), indent=1)
