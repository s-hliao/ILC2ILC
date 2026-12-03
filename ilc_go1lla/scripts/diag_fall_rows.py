"""(2026-11-27) Diagnostic for the falls -> no-falls case (comboW20FE, A3): what does ONE stage GN step see and do on a falling walk?
Per falling bearing (zero-shot): fall step, rows kept (n_use as stage_goalwalk.py), per-window roll/pitch rows before the cut, motor
saturation per leg in the kept part and in the last 0.5 s before the fall, the GN step's predicted row change (rows + G du) and the
REALIZED effect of feeding du back (same walk, du added as in practice), uncapped and capped at 0.03 rms. Copies stage_goalwalk.py's
step exactly (beta 0.5, delta 0.05, max_lag 25, W 10, FALL_MARGIN 10). Nothing here changes the method; it only inspects.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ilc_go1lla import srb as S, goalstage as GS          # noqa: E402
from zeroshot_cases import parse_case                    # noqa: E402

KIND = sys.argv[1] if len(sys.argv) > 1 else 'time'
W, NR, FM, BETA, DELTA, LAG, CAP = 10, GS.NRS[KIND], 10, 0.5, 0.05, 25, 0.03
P = os.environ.get('DIAG_PARAMS', 'runs/goalwalk/L_ax_A3_motors/params.pkl')
CASE = sys.argv[2] if len(sys.argv) > 2 else 'comboW20FE'
CP = parse_case(CASE)
CP.setdefault('cone', 'elliptic')
real = GS.GoalSimWalker(P, 'vel2', **CP)
nom = GS.GoalSimWalker(P, 'vel2')
KIN = S.LegKin(real.env.mj_model)
LEG = ['FR', 'FL', 'RR', 'RL']


def step(out, g, n_use):
    ref = GS.reference(nom.rollout(g, GS.walk_steps(g, W)))
    cut = {k: v[:n_use] for k, v in out.items()}
    rows, G = S.make_G(real, cut, g, W=W, cmd_fn=GS.cmd_fn_for(g), row_fn=GS.row_fn_for(KIND, g, ref), nr=NR)
    rows, G = np.asarray(rows), np.array(G)
    nr = G.shape[0] // NR
    Gr = G.reshape(nr, NR, n_use, 12)
    for j in range(nr):
        Gr[j, :, :max(0, (j + 1) * W - LAG)] = 0.0
    G = Gr.reshape(G.shape)
    N = G.T @ G
    du = -BETA * np.linalg.solve(N + DELTA * np.trace(N) / N.shape[0] * np.eye(N.shape[0]), G.T @ rows)
    return rows, G, du, ref


BS = [float(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else (-82.5, -52.5, -97.5, -142.5, -112.5, -37.5)
for b in BS:
    g = np.array([np.cos(np.radians(b)), np.sin(np.radians(b))], np.float32)
    n = GS.walk_steps(g, W)
    out = real.rollout(g, n)
    kf = S.fall_index_feet(out, KIN)
    if kf is None:
        print(json.dumps(dict(bearing=b, fell=False))); continue
    n_use = min(n, ((kf - FM - 1) // W) * W + 1)
    sat = S.saturation(out, real.env)
    sat_kept = {LEG[i]: round(float(sat[:n_use, 3 * i:3 * i + 3].mean()), 2) for i in range(4)}
    sat_end = {LEG[i]: round(float(sat[max(0, kf - 25):kf, 3 * i:3 * i + 3].mean()), 2) for i in range(4)}
    res = dict(bearing=b, fall_step=int(kf), n_use=int(n_use), windows=max(0, (n_use - 1) // W), sat_kept=sat_kept, sat_last_0p5s=sat_end)
    if n_use >= 2 * W + 1:
        rows, G, du, ref = step(out, g, n_use)
        R = rows.reshape(-1, NR)
        res['rows_rms'] = round(float(np.sqrt(np.mean(rows ** 2))), 3)
        res['roll_rows'] = [round(float(x), 2) for x in R[:, 3]]
        res['pitch_rows'] = [round(float(x), 2) for x in R[:, 4]]
        r = float(np.sqrt(np.mean(du ** 2)))
        res['du_rms_uncapped'] = round(r, 4)
        for tag, sc in (('uncapped', 1.0), ('capped', min(1.0, CAP / r))):
            d = (du * sc).reshape(n_use, 12)
            pred = rows + G @ (du * sc)
            full = np.zeros((n, 12)); full[:n_use] = d
            out2 = real.rollout(g, n, du=full)
            kf2 = S.fall_index_feet(out2, KIN)
            res[tag] = dict(pred_rows_rms=round(float(np.sqrt(np.mean(pred ** 2))), 3), realized_fall_step=None if kf2 is None else int(kf2),
                            du_FR_share=round(float(np.sum(d[:, 0:3] ** 2) / max(np.sum(d ** 2), 1e-12)), 2))
    print(json.dumps(res), flush=True)
