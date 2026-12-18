"""(2026-12-06) Why does the box step (--box 1) do worse than the old step on the walker when <= 2 % of the coordinates bind?
Same walks, same G, both steps; reports per walk, BEFORE and AFTER the rms cap (beta, cap as stage_goalwalk defaults):
  rms of the old raw step, of the box step; share of the old step's squared norm on coordinates where u + du leaves |a| <= 1;
  whether the cap binds; cosine and rms ratio of the FINAL target changes (old: clip(u + capped du) - u; box: capped d*).
    ~/venvs/pg0/bin/python scripts/diag_boxstep.py --params runs/goalwalk/A3ck/s00026214400/params.pkl --case foamE:0.1,0.05,2.0
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ilc_go1lla import srb as S, goalstage as GS, boxgn as BG   # noqa: E402
from zeroshot_cases import parse_case                           # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--params', required=True)
ap.add_argument('--case', required=True)
ap.add_argument('--rows', default='progress')
ap.add_argument('--policy', default='', help='optional policy_itK.pkl from a stage run (dict norm, pol)')
ap.add_argument('--dist', type=float, default=1.0)
ap.add_argument('--beta', type=float, default=0.5)
ap.add_argument('--delta', type=float, default=0.05)
ap.add_argument('--cap', type=float, default=0.03)
ap.add_argument('--max-lag', type=int, default=25)
ap.add_argument('--n', type=int, default=8)
ap.add_argument('--out', default='')
a = ap.parse_args()

real = GS.GoalSimWalker(a.params, 'vel2', **parse_case(a.case))
nom = GS.GoalSimWalker(a.params, 'vel2')
if a.policy:
    import pickle, jax
    d = pickle.load(open(a.policy, 'rb'))
    real.params = (d['norm'], d['pol']) + tuple(real.params[2:])
    real._roll = jax.jit(real._rollout, static_argnames=('n',))
KIN = S.LegKin(real.env.mj_model)
W, NR = 10, GS.NRS[a.rows]
res = []
for b in np.arange(a.n) * 360.0 / a.n + 7.5:
    g = np.array([a.dist * np.cos(np.radians(b)), a.dist * np.sin(np.radians(b))], np.float32)
    n = GS.walk_steps(g, W)
    ref = GS.reference(nom.rollout(g, n))
    out = real.rollout(g, n)
    kf = S.fall_index_feet(out, KIN)
    n_use = n if kf is None else min(n, ((kf - 10 - 1) // W) * W + 1)
    if n_use < 2 * W + 1:
        continue
    cut = {k: v[:n_use] for k, v in out.items()}
    rows, G = S.make_G(real, cut, g, W=W, cmd_fn=GS.cmd_fn_for(g), row_fn=GS.row_fn_for(a.rows, g, ref), nr=NR)
    G = np.array(G, np.float64); rows = np.asarray(rows, np.float64)
    nr = G.shape[0] // NR
    Gr = G.reshape(nr, NR, n_use, 12)
    for j in range(nr):
        Gr[j, :, :max(0, (j + 1) * W - a.max_lag)] = 0.0
    G = Gr.reshape(G.shape)
    N = G.T @ G
    lam = a.delta * np.trace(N) / N.shape[0]
    u = np.asarray(cut['a'], np.float64).ravel()
    d_old = -np.linalg.solve(N + lam * np.eye(N.shape[0]), G.T @ rows)
    d_box, info = BG.box_gn(G, rows, lam, u, b=1.0, N=N)
    out_ = np.abs(u + a.beta * d_old) > 1
    rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
    fin = {}
    for name, d in (('old', d_old), ('box', d_box)):
        du = a.beta * d
        r = rms(du)
        capped = r > a.cap
        if capped:
            du = du * a.cap / r
        fin[name] = (np.clip(u + du, -1, 1) - u, r, capped)
        # predicted objective after the final change (linear model)
    pred = {k: float(np.mean((rows + G @ v[0]) ** 2)) for k, v in fin.items()}
    c = float(fin['old'][0] @ fin['box'][0] / (np.linalg.norm(fin['old'][0]) * np.linalg.norm(fin['box'][0]) + 1e-30))
    r_ = dict(bearing=round(float(b), 1), fell=kf is not None, n_use=n_use, J0=float(np.mean(rows ** 2)),
              rms_old_raw=r_old if (r_old := fin['old'][1]) else None, rms_box_raw=fin['box'][1],
              cap_old=fin['old'][2], cap_box=fin['box'][2],
              frac_out_coords=float(out_.mean()), frac_old_sq_on_out=float(np.sum((a.beta * d_old[out_]) ** 2) / np.sum((a.beta * d_old) ** 2)),
              at_bound_box=info['at_bound'], rms_final_old=rms(fin['old'][0]), rms_final_box=rms(fin['box'][0]),
              cos_final=c, Jpred_old=pred['old'], Jpred_box=pred['box'])
    res.append(r_)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r_.items()}), flush=True)
if a.out:
    json.dump(res, open(a.out, 'w'), indent=1)
