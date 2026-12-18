"""(2026-12-07) reeval_goalwalk_push.py = reeval_goalwalk.py + ONE mid-walk shove (paper H2, perturbations during execution): at sim time
--t-push (default 1.0 s, mid-walk) the trunk's world-frame velocity jumps by (--dvx, --dvy) m/s, on the deployment robot only, every walk,
zero-shot and staged networks alike. --dvx 0 --dvy 0 = reeval_goalwalk.py exactly.
Original header:
(2026-11-26) Re-evaluate stage runs with PER-WALK metrics on many DISTINCT held-out goals, for paired confidence intervals.
Why: stage_goalwalk.py's eval = 8 bearings x 3 copies and rollouts are deterministic (seed 0, noise 0), so its "24 walks" are
8 distinct goals (the copies differ only by GPU float noise). Here: --bearings evenly spaced bearings offset by half a step from 0
(so none is one of the 8 eval bearings), the base network (zero-shot) and each run's final policy on the SAME goals.
Per-walk metrics exactly as stage_goalwalk.score (copied): fell, t_goal, path_cm, final_cm, rms_{time,progress,goal}.
    python scripts/reeval_goalwalk.py --params runs/goalwalk/L_ax_A3_motors/params.pkl --case foamE:0.1,0.05,2.0 \
        --runs runs/gstage/long2_A3_time_s0,... --it 53 --out runs/gstage/reeval_A3.json
"""
import argparse, json, os, pickle, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ilc_go1lla import srb as S, goalstage as GS, goalwalk as GW   # noqa: E402
import jax                                               # noqa: E402
import jax.numpy as jnp                                   # noqa: E402
from zeroshot_cases import parse_case                    # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--params', required=True)
ap.add_argument('--case', required=True)
ap.add_argument('--variant', default='vel2')
ap.add_argument('--runs', default='', help='comma-separated stage run dirs (policy_it{it}.pkl), all from --params; empty = zero-shot only')
ap.add_argument('--cone', default='', choices=['', 'elliptic'], help='force elliptic cones on the perturbed robot (any case)')
ap.add_argument('--it', type=int, default=53)
ap.add_argument('--dist', type=float, default=1.0)
ap.add_argument('--bearings', type=int, default=48)
ap.add_argument('--rma-mode', default='', choices=['', 'teacher', 'student'])
ap.add_argument('--rma-adapt', default='')
ap.add_argument('--out', required=True)
ap.add_argument('--dvx', type=float, default=0.0)
ap.add_argument('--dvy', type=float, default=0.0)
ap.add_argument('--t-push', type=float, default=1.0)
a = ap.parse_args()
W = 10
CASE_P = parse_case(a.case)
if a.cone:
    CASE_P['cone'] = a.cone
if a.rma_mode:
    from ilc_go1lla import rmasim as RM
    real = RM.RMASimWalker(a.params, a.rma_adapt or None, a.rma_mode, a.variant, **CASE_P)
    nom = RM.RMASimWalker(a.params, a.rma_adapt or None, a.rma_mode, a.variant)
else:
    real = GS.GoalSimWalker(a.params, a.variant, **CASE_P)
    nom = GS.GoalSimWalker(a.params, a.variant)
_step0 = real.env.step


def _step_push(state, action):                                  # (12-07) the shove: trunk velocity jumps once, at t_push
    st2 = _step0(state, action)
    hit = (state.data.time < a.t_push) & (st2.data.time >= a.t_push)
    dv = jnp.array([a.dvx, a.dvy]) * hit
    return st2.replace(data=st2.data.replace(qvel=st2.data.qvel.at[0:2].add(dv)))


real.env.step = _step_push
KIN = S.LegKin(real.env.mj_model)
norm_p, pol0 = real.params[0], real.params[1]
step = 360.0 / a.bearings
BEARS = [-180 + step / 2 + i * step for i in range(a.bearings)]
GOALS = [np.array([a.dist * np.cos(np.radians(b)), a.dist * np.sin(np.radians(b))], np.float32) for b in BEARS]
_REF = {}


def ref_for(g):
    key = tuple(np.round(g, 5))
    if key not in _REF:
        _REF[key] = GS.reference(nom.rollout(g, GS.walk_steps(g, W)))
    return _REF[key]


def rows_of(out, g, kind):
    return S.measured_rows(out, g, W=W, row_fn=GS.row_fn_for(kind, g, ref_for(g)), nr=GS.NRS[kind])


def set_policy(pol):
    real.params = (norm_p, pol) + tuple(real.params[2:])
    real._roll = jax.jit(real._rollout, static_argnames=('n',))


def walks():
    rows = []
    for b, g in zip(BEARS, GOALS):
        n = GS.walk_steps(g, W)
        out = real.rollout(g, n)
        kf = S.fall_index_feet(out, KIN)
        end = n if kf is None else kf
        p = out['p'][:end, :2]
        d = np.linalg.norm(p - g[:2], axis=1)
        arr = np.where(d < GW.ARRIVE)[0]
        u = g[:2] / np.linalg.norm(g[:2])
        cross = np.abs(u[0] * p[:, 1] - u[1] * p[:, 0])
        k_end = arr[0] + 1 if len(arr) else end
        cut = {k: v[:end] for k, v in out.items()}
        rms = {f'rms_{k}': (float(np.sqrt(np.mean(rows_of(cut, g, k) ** 2))) if end > 2 * W + 1 else None) for k in GS.NRS}
        rows.append(dict(bearing=b, fell=kf is not None, fall_step=None if kf is None else int(kf),
                         t_goal=None if (kf is not None or not len(arr)) else float(arr[0] * 0.02),
                         path_cm=float(100 * np.sqrt(np.mean(cross[:k_end] ** 2))),
                         final_cm=None if kf is not None else float(100 * d[-1]), **rms))
    return rows


res = dict(args=vars(a), bearings=BEARS, policies={})
t0 = time.time()
set_policy(pol0)
res['policies']['zero_shot'] = walks()
print('zero_shot', round(time.time() - t0), flush=True)
for r in [x for x in a.runs.split(',') if x]:
    d = pickle.load(open(os.path.join(r, f'policy_it{a.it}.pkl'), 'rb'))
    set_policy(d['pol'])
    res['policies'][os.path.basename(r.rstrip('/'))] = walks()
    print(r, round(time.time() - t0), flush=True)
json.dump(res, open(a.out, 'w'))
print('saved', a.out, flush=True)
