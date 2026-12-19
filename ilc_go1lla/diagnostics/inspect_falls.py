"""inspect_falls.py (2026-12-18: one file from inspect_quad_falls_1207.py and inspect_quad_rma_1208.py = with --rma-mode / --rma-adapt; why does the stage make the NOMINAL walker fall more on foam while ck026 never falls?)
Re-flies reeval_goalwalk.py's walks (48 bearings, --dist, same start, deterministic) for the base network (zero-shot) and each stage
iterate policy_it{k}.pkl of --run, on --case. Saves every trajectory (p, quat, qj, v, a, tau, contact) to OUT/<tag>.npz and prints per policy:
falls, fall cause (tilt > 45 deg vs trunk < 12 cm above lowest foot), tilt axis at the fall (roll vs pitch), fall time vs the reference end,
mean forward speed over the first 1 s, |action|, fraction of steps with any motor at its torque limit (|tau| >= 0.98 forcerange),
and for walks that fall staged but not zero-shot: where the two first differ.
    python diagnostics/inspect_falls.py --params P --case C --run RUN --its 0 1 2 3 4 --out runs/inspect1207/TAG"""
import argparse, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ilc_go1lla import srb as S, goalstage as GS, walkenv as WE   # noqa: E402
import jax                                                        # noqa: E402
from ilc_go1lla.zeroshot_cases import parse_case                            # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument('--params', required=True); ap.add_argument('--case', required=True); ap.add_argument('--run', required=True)
ap.add_argument('--its', type=int, nargs='+', default=[0, 1, 2, 3, 4]); ap.add_argument('--dist', type=float, default=1.0)
ap.add_argument('--bearings', type=int, default=48); ap.add_argument('--rma-mode', default=''); ap.add_argument('--rma-adapt', default=''); ap.add_argument('--out', required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
if a.rma_mode:
    from ilc_go1lla import rmasim as RM
    W = RM.RMASimWalker(a.params, a.rma_adapt or None, a.rma_mode, 'vel2', **parse_case(a.case))
else:
    W = GS.GoalSimWalker(a.params, 'vel2', **parse_case(a.case))
KIN = S.LegKin(W.env.mj_model)
FR = np.abs(np.asarray(W.env.mj_model.actuator_forcerange)[:, 1])
norm_p, pol0 = W.params[0], W.params[1]
step = 360.0 / a.bearings
BEARS = [-180 + step / 2 + i * step for i in range(a.bearings)]
GOALS = [np.array([a.dist * np.cos(np.radians(b)), a.dist * np.sin(np.radians(b))], np.float32) for b in BEARS]


def setp(pol):
    W.params = (norm_p, pol) + tuple(W.params[2:]); W._roll = jax.jit(W._rollout, static_argnames=('n',))


def rpy(q):
    w, x, y, z = q.T
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)); pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    return np.degrees(roll), np.degrees(pitch)


def fly(tag, pol):
    setp(pol); T = {}; rows = []
    for b, g in zip(BEARS, GOALS):
        n = GS.walk_steps(g, 10); o = W.rollout(g, n); kf = S.fall_index_feet(o, KIN)
        r, p = rpy(o['quat'])
        yaw = np.arctan2(g[1], g[0]); c, s = np.cos(yaw), np.sin(yaw)
        vfwd = o['v'][:, 0] * c + o['v'][:, 1] * s
        up = 1 - 2 * (o['quat'][:, 1] ** 2 + o['quat'][:, 2] ** 2)
        cause = None
        if kf is not None:
            cause = 'tilt' if up[kf] < np.cos(np.radians(45)) else 'low'
        end = n if kf is None else kf
        rows.append(dict(bearing=b, fell=kf is not None, k_fall=kf, t_fall=None if kf is None else kf * 0.02, cause=cause,
                         axis=None if kf is None else ('roll' if abs(r[kf]) > abs(p[kf]) else 'pitch'),
                         roll_fall=None if kf is None else float(r[kf]), pitch_fall=None if kf is None else float(p[kf]),
                         v1s=float(vfwd[:50].mean()), vmax=float(vfwd[:end].max()), absa=float(np.abs(o['a'][:end]).mean()),
                         tausat=float(np.mean(np.any(np.abs(o['tau'][:end]) >= 0.98 * FR, axis=1))),
                         t_ref_end=float(WE.ref_end_time(np.asarray(g)))))
        for k in ('p', 'quat', 'qj', 'v', 'a', 'tau', 'contact'):
            T.setdefault(k, []).append(o[k])
    np.savez_compressed(os.path.join(a.out, f'{tag}.npz'), bearings=np.array(BEARS), goals=np.array(GOALS),
                        fall=np.array([-1 if r['k_fall'] is None else r['k_fall'] for r in rows]), **{k: np.stack(v) for k, v in T.items()})
    return rows


def summ(tag, rows, ref=None):
    f = [r for r in rows if r['fell']]
    m = lambda k, rr: float(np.mean([r[k] for r in rr])) if rr else float('nan')
    line = dict(policy=tag, falls=len(f), tilt=sum(r['cause'] == 'tilt' for r in f), low=sum(r['cause'] == 'low' for r in f),
                roll_axis=sum(r['axis'] == 'roll' for r in f), pitch_axis=sum(r['axis'] == 'pitch' for r in f),
                t_fall_med=float(np.median([r['t_fall'] for r in f])) if f else None,
                v1s=round(m('v1s', rows), 3), vmax=round(m('vmax', rows), 3), absa=round(m('absa', rows), 3), tausat=round(m('tausat', rows), 4))
    if ref is not None:
        new = [i for i, (r0, r1) in enumerate(zip(ref, rows)) if r1['fell'] and not r0['fell']]
        line['new_falls'] = len(new); line['new_fall_bearings'] = [rows[i]['bearing'] for i in new]
        line['v1s_newfall_vs_zs'] = (round(m('v1s', [rows[i] for i in new]), 3), round(m('v1s', [ref[i] for i in new]), 3)) if new else None
    print(json.dumps(line), flush=True)
    return line


R = {'zs': fly('zs', pol0)}; out = [summ('zs', R['zs'])]
for k in a.its:
    pol = pickle.load(open(os.path.join(a.run, f'policy_it{k}.pkl'), 'rb'))['pol']
    R[f'it{k}'] = fly(f'it{k}', pol); out.append(summ(f'it{k}', R[f'it{k}'], R['zs']))
json.dump(dict(args=vars(a), summary=out, walks=R), open(os.path.join(a.out, 'inspect.json'), 'w'), indent=1)
