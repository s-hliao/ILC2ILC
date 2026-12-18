"""diag_tilt_pred_1208.py (2026-12-08): why do tilt / fall rows (stage_goalwalk_tilt.py) not stop the nominal walker's falls on the realistic
grade mid (foamE:0.1,0.02,1,0.5)? Per zero-shot-falling bearing: ONE GN step exactly as stage_goalwalk_tilt.py --fall-rows 1 --tilt-w TW
(progress rows, rows up to the fall window, tilt clipped 0.6 rad, beta 0.5, delta 0.05, max_lag 25, cap 0.03, unconstrained step), then
feeds du back (same walk) and compares the PREDICTED row change G du with the REALIZED one, per row type (cosine, ratio of norms),
over the windows both walks have (up to the earlier fall). Also: does the walk still fall, and when. Inspect-only.
    python scripts/diag_tilt_pred_1208.py PARAMS CASE TW BEARINGS"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ilc_go1lla import srb as S, goalstage as GS            # noqa: E402
import jax.numpy as jnp                                      # noqa: E402
from zeroshot_cases import parse_case                        # noqa: E402
P, CASE, TW = sys.argv[1], sys.argv[2], float(sys.argv[3]); BS = [float(x) for x in sys.argv[4].split(',')]
W, NR, BETA, DELTA, LAG, CAP, CLIP = 10, 5, 0.5, 0.05, 25, 0.03, 0.6
CP = parse_case(CASE); CP.setdefault('cone', 'elliptic')
real = GS.GoalSimWalker(P, 'vel2', **CP); nom = GS.GoalSimWalker(P, 'vel2'); KIN = S.LegKin(real.env.mj_model)
NAMES = ['lateral', 'heading', 'lag', 'roll', 'pitch']


def rowfn(g, ref):
    base = GS.row_fn_for('progress', g, ref); lim = CLIP / S.ATT_SCALE
    def f(p, R, t):
        r = base(p, R, t); return jnp.concatenate([r[:-2], TW * jnp.clip(r[-2:], -lim, lim)])
    return f


tot = {k: [] for k in NAMES}
for b in BS:
    g = np.array([np.cos(np.radians(b)), np.sin(np.radians(b))], np.float32); n = GS.walk_steps(g, W)
    out = real.rollout(g, n); kf = S.fall_index_feet(out, KIN)
    if kf is None:
        print(json.dumps(dict(bearing=b, fell=False))); continue
    n_use = min(n, ((kf - 1) // W) * W + 1)
    ref = GS.reference(nom.rollout(g, GS.walk_steps(g, W)))
    cut = {k: v[:n_use] for k, v in out.items()}
    rows, G = S.make_G(real, cut, g, W=W, cmd_fn=GS.cmd_fn_for(g), row_fn=rowfn(g, ref), nr=NR)
    rows, G = np.asarray(rows), np.array(G); nw = G.shape[0] // NR
    Gr = G.reshape(nw, NR, n_use, 12)
    for j in range(nw):
        Gr[j, :, :max(0, (j + 1) * W - LAG)] = 0.0
    G = Gr.reshape(G.shape); N = G.T @ G
    du = -BETA * np.linalg.solve(N + DELTA * np.trace(N) / N.shape[0] * np.eye(N.shape[0]), G.T @ rows)
    du *= min(1.0, CAP / np.sqrt(np.mean(du ** 2)))
    pred = (G @ du).reshape(nw, NR)
    full = np.zeros((n, 12)); full[:n_use] = du.reshape(n_use, 12)
    out2 = real.rollout(g, n, du=full); kf2 = S.fall_index_feet(out2, KIN)
    m = min(n_use, kf2 if kf2 is not None else n)
    r2 = np.asarray(S.measured_rows({k: v[:m] for k, v in out2.items()}, g, W=W, row_fn=rowfn(g, ref), nr=NR)).reshape(-1, NR)
    r1 = rows.reshape(nw, NR); k = min(len(r2), nw)
    real_d = r2[:k] - r1[:k]; pd = pred[:k]
    res = dict(bearing=b, fall=int(kf), fall_after=None if kf2 is None else int(kf2), windows=int(k),
               roll_rows_last3=[round(float(x), 1) for x in r1[-3:, 3]])
    for i, nm in enumerate(NAMES):
        a_, c_ = pd[:, i], real_d[:, i]
        cos = float(a_ @ c_ / max(np.linalg.norm(a_) * np.linalg.norm(c_), 1e-9))
        res[nm] = dict(cos=round(cos, 2), ratio_real_over_pred=round(float(np.linalg.norm(c_) / max(np.linalg.norm(a_), 1e-9)), 2))
        tot[nm].append(cos)
    print(json.dumps(res), flush=True)
print('MEAN cos pred vs real row change:', {k: round(float(np.mean(v)), 2) for k, v in tot.items() if v})
