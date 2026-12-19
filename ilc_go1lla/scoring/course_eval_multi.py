"""course_eval_multi.py (2026-12-13; 12-15: repeated runs): CONTINUOUS goal-to-goal course in sim (user 12-13: "don't worry about stabilization, just about
continuous walking-to-goal behavior ... just like as in drone soccer"). The robot walks the course's goals back to back:
  - the next goal is given the step the trunk is within GW.ARRIVE of the current one (+ --hold s; default 0 = switch on reach);
  - a goal not reached within its budget (straight-line time at VMAX + --extra s) is MISSED and the next goal is given (no stop);
  - FALL (srb.fall_index_feet) or the trunk leaving the course bounds: the operator stands it up where it stopped (clipped
    --reset-inset inside the bounds, same heading) and it walks to the SAME goal again; after --max-falls on one goal it is MISSED.
Reported: reached, missed, falls, left, time walking, goals per minute, median time to reach (from the goal's switch step).
    python scoring/course_eval_multi.py --params P --case C --course courses/foam_c0.json [--runs RUN,... --it 4] --out X.json
(2026-12-18) --reps 1 --jitter 0 0 = the old course_eval_cont.py: one run per policy, with every goal in the output file.
"""
import argparse, json, math, os, pickle, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ilc_go1lla import srb as S, goalstage as GS, goalwalk as GW   # noqa: E402
import jax                                               # noqa: E402
from ilc_go1lla.zeroshot_cases import parse_case                    # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--params', required=True)
ap.add_argument('--case', required=True)
ap.add_argument('--course', required=True)
ap.add_argument('--variant', default='vel2')
ap.add_argument('--runs', default='', help='comma-separated stage run dirs (policy_it{it}.pkl); empty = zero-shot only')
ap.add_argument('--it', type=int, default=4)
ap.add_argument('--hold', type=float, default=0.0, help='s within ARRIVE before the next goal (0 = switch on reach)')
ap.add_argument('--extra', type=float, default=3.0)
ap.add_argument('--max-falls', type=int, default=3)
ap.add_argument('--reset-inset', type=float, default=0.15)
ap.add_argument('--gyro-delay', type=int, default=0, help='(12-13) the REAL robot stand-in sees the gyro 1 step late (hw IMU path)')
ap.add_argument('--reps', type=int, default=10, help='(12-15) course runs per policy, each from a jittered start')
ap.add_argument('--jitter', type=float, nargs=2, default=[0.03, 3.0], help='start jitter: position (m, uniform +-), yaw (deg, +-)')
ap.add_argument('--pols', default='', help='name=policy.pkl,... (instead of --runs/--it)')
ap.add_argument('--no-zs', type=int, default=0, help='(12-15) skip the zero-shot policy (measured 6x already)')
ap.add_argument('--out', required=True)
a = ap.parse_args()
DT = 0.02
real = GS.ChainSimWalker(a.params, a.variant, gyro_delay=a.gyro_delay, **parse_case(a.case))
KIN = S.LegKin(real.env.mj_model)
norm_p, pol0 = real.params[0], real.params[1]
C = json.load(open(a.course))
lo_x, hi_x, lo_y, hi_y = C['bounds']
HOLD_N = int(round(a.hold / DT))


def set_policy(pol):
    real.params = (norm_p, pol) + tuple(real.params[2:])
    real._chain = jax.jit(real._rollout_chain, static_argnames=('n', 'hold_n'))


def yaw_of(q):
    return math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))


def chatter(A_all):
    """(12-13) action chatter: rms step-to-step change, share of action power above 8 Hz, share of steps that reverse direction."""
    A_all = [x for x in A_all if len(x) > 20]
    if not A_all:
        return {}
    da = np.concatenate([np.diff(x, axis=0) for x in A_all])
    hf = []
    for x in A_all:
        P = np.abs(np.fft.rfft(x - x.mean(0), axis=0)) ** 2; fr = np.fft.rfftfreq(len(x), DT); hf.append((P[fr > 8].sum(), P[fr > 0.5].sum()))
    flip = np.concatenate([(np.sign(np.diff(x, axis=0)[1:]) != np.sign(np.diff(x, axis=0)[:-1])).ravel() for x in A_all])
    return dict(rms_da=round(float(np.sqrt(np.mean(da ** 2))), 3), hf=round(float(sum(h for h, _ in hf) / max(sum(t for _, t in hf), 1e-9)), 3),
                flip=round(float(flip.mean()), 3))


def course(rep=0):
    G = np.asarray(C['goals'], np.float32)
    pose = np.array(C['start'][:3], np.float32); pose[2] = math.radians(C['start'][2])
    jr = np.random.default_rng(10_000 + rep)                                  # same jitter for every policy at a given rep
    pose[:2] += jr.uniform(-a.jitter[0], a.jitter[0], 2); pose[2] += math.radians(jr.uniform(-a.jitter[1], a.jitter[1]))
    rec = [dict(goal=g.tolist(), reached=False, falls=0, left=0, t_reach=None, missed=False) for g in G]
    A_all = []
    gi0, walk_t, n_flights = 0, 0.0, 0
    while gi0 < len(G):
        rem = G[gi0:]
        prev = np.concatenate([[pose[:2]], rem[:-1]])
        budget = np.array([GS.goal_budget_steps(np.linalg.norm(g - p), a.extra) for g, p in zip(rem, prev)])
        n = int(np.ceil((budget.sum() + 10) / 500) * 500)                   # few distinct lengths -> few recompiles
        out = real.rollout_chain(rem, budget, pose, n, hold_n=HOLD_N, seed=rep); n_flights += 1
        done = np.where(out['gi'] >= len(rem))[0]
        end = int(done[0]) if len(done) else n
        kf = S.fall_index_feet({k: v[:end] for k, v in out.items()}, KIN)
        P = out['p'][:end, :2]
        outside = np.where((P[:, 0] < lo_x) | (P[:, 0] > hi_x) | (P[:, 1] < lo_y) | (P[:, 1] > hi_y))[0]
        left = len(outside) > 0 and (kf is None or outside[0] < kf)
        stop = int(outside[0]) if left else (int(kf) if kf is not None else end)
        # goal events up to the stop
        k_sw = 0
        for k in range(stop):
            j = gi0 + int(out['gi'][k])
            if out['reach'][k]:
                rec[j]['reached'] = True; rec[j]['t_reach'] = round((k + 1 - k_sw) * DT - a.hold, 2); k_sw = k + 1
            elif out['tmo'][k]:
                rec[j]['missed'] = True; k_sw = k + 1
        walk_t += stop * DT
        A_all.append(out['a'][:stop])
        if stop >= end:                                                   # course finished without a fall
            break
        j = gi0 + int(out['gi'][stop])
        rec[j]['falls' if not left else 'left'] += 1
        q = out['quat'][stop]
        pose = np.array([*np.clip(out['p'][stop, :2], [lo_x + a.reset_inset, lo_y + a.reset_inset], [hi_x - a.reset_inset, hi_y - a.reset_inset]),
                         yaw_of(q)], np.float32)
        if rec[j]['falls'] + rec[j]['left'] >= a.max_falls:
            rec[j]['missed'] = True; gi0 = j + 1
        else:
            gi0 = j
    tr = [r['t_reach'] for r in rec if r['t_reach'] is not None]
    reached = sum(r['reached'] for r in rec)
    summ = dict(goals=len(rec), reached=reached, missed=sum(not r['reached'] for r in rec), falls=sum(r['falls'] for r in rec),
                left=sum(r['left'] for r in rec), resets=sum(r['falls'] + r['left'] for r in rec),
                reached_no_reset=sum(r['reached'] and r['falls'] + r['left'] == 0 for r in rec),
                walk_time_s=round(walk_t, 1), goals_per_min=round(60 * reached / max(walk_t, 1e-6), 2),
                median_t_reach=float(np.median(tr)) if tr else None, flights=n_flights, **chatter(A_all))
    return dict(summary=summ, goals=rec)


res = dict(args=vars(a), course=C, policies={})
t0 = time.time()
pols = [] if a.no_zs else [('zero_shot', pol0)]
if a.pols:
    pols += [(nm, pickle.load(open(pth, 'rb'))['pol']) for nm, pth in (x.split('=') for x in a.pols.split(','))]
for r in a.runs.split(','):
    if r:
        pols.append((os.path.basename(r.rstrip('/')), pickle.load(open(os.path.join(r, f'policy_it{a.it}.pkl'), 'rb'))['pol']))
for name, pol in pols:
    set_policy(pol)
    runs = [course(r) for r in range(a.reps)]
    if a.reps == 1:                                                           # one run: its summary and every goal
        res['policies'][name] = runs[0]
        print(name, runs[0]['summary'], f'{time.time() - t0:.0f} s', flush=True)
        continue
    F = np.array([x['summary']['falls'] for x in runs], float); V = np.array([x['summary']['goals_per_min'] for x in runs])
    ci = lambda x: float(1.96 * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None
    per_goal = [float(np.mean([x['goals'][j]['falls'] > 0 for x in runs])) for j in range(len(C['goals']))]
    res['policies'][name] = dict(falls_mean=float(F.mean()), falls_ci95=ci(F), falls_per_run=F.tolist(), gpm_mean=float(V.mean()), gpm_ci95=ci(V),
                                 fall_rate_per_goal=per_goal, runs=[x['summary'] for x in runs])
    print(f"{name:24s} falls/run {F.mean():.2f} +- {ci(F):.2f} | goals/min {V.mean():.1f} +- {ci(V):.1f} | per-goal fall rate " +
          ' '.join(f'{p:.1f}' for p in per_goal) + f' | {time.time() - t0:.0f} s', flush=True)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(res, open(a.out, 'w'), indent=1)
print('saved', a.out)
