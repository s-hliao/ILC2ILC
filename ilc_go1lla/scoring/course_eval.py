"""course_eval.py (2026-12-13): the hardware COURSE protocol in sim (user 12-13: "when it falls, we are asked to reset it, and it keeps
walking. otherwise, continue until it reaches all goals"), for the zero-shot network and stage runs, on the SAME course file the robot
walks (scoring/make_course.py; hw ~/go1_walk/hw/walker_node_course.py).

Per goal, from where the robot stands (world pose carried walk to walk, as on the robot):
  - one walk = the robot's walk: goal in the robot frame, GS.walk_steps steps; ARRIVED = within GW.ARRIVE for HOLD_S (the hw controller's
    rule); the walk ends POST_S after arrival (hw: the network stands POST_S, then the stand controller) or at the step limit.
  - FALL (srb.fall_index_feet) or the trunk leaving the course bounds (hw abort -> damping): counted; the robot is reset standing where it
    stopped (clipped --reset-inset m inside the bounds; the operator), same heading, and walks to the SAME goal again.
  - not arrived, no fall (stopped short / timed out): walks to the same goal again (a try).
  - after --max-tries walks to one goal without arriving: the goal is MISSED and the course goes on (hw: the same rule).
Sim walks always start from a fresh stand (the rollout's reset); position and heading are carried in the world frame.
    python scoring/course_eval.py --params runs/goalwalk/A3ck/s00026214400/params.pkl --case foamE:0.1,0.02,1,0.5 \
        --course courses/foam_c0.json [--runs RUN,... --it 4] --out results/course_ck026_mid.json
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
ap.add_argument('--max-tries', type=int, default=3, help='walks to one goal (falls included) before it is MISSED')
ap.add_argument('--reset-inset', type=float, default=0.15)
ap.add_argument('--rma-mode', default='', choices=['', 'teacher', 'student'])
ap.add_argument('--rma-adapt', default='')
ap.add_argument('--out', required=True)
a = ap.parse_args()
DT, W = 0.02, 10
HOLD_S, POST_S = 1.0, 2.0                                  # hw walker_core_goal.py
CASE_P = parse_case(a.case)
if a.rma_mode:
    from ilc_go1lla import rmasim as RM
    real = RM.RMASimWalker(a.params, a.rma_adapt or None, a.rma_mode, a.variant, **CASE_P)
else:
    real = GS.GoalSimWalker(a.params, a.variant, **CASE_P)
KIN = S.LegKin(real.env.mj_model)
norm_p, pol0 = real.params[0], real.params[1]
C = json.load(open(a.course))
lo_x, hi_x, lo_y, hi_y = C['bounds']


def set_policy(pol):
    real.params = (norm_p, pol) + tuple(real.params[2:])
    real._roll = jax.jit(real._rollout, static_argnames=('n',))


def yaw_of(q):
    return math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))


def walk(pw, yaw, gw):
    """One walk from world pose (pw, yaw) to world goal gw -> dict + the world pose where it stops."""
    c, s = math.cos(yaw), math.sin(yaw)
    d = np.asarray(gw) - pw
    g = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]], np.float32)
    dist_q = math.ceil(float(np.linalg.norm(g)) / 0.5) * 0.5              # few distinct lengths -> few recompiles
    n = GS.walk_steps(np.array([dist_q, 0.0]), W)
    out = real.rollout(g, n)
    kf = S.fall_index_feet(out, KIN)
    P = pw + out['p'][:, :2] @ np.array([[c, s], [-s, c]])                  # walk frame -> world
    outside = np.where((P[:, 0] < lo_x) | (P[:, 0] > hi_x) | (P[:, 1] < lo_y) | (P[:, 1] > hi_y))[0]
    left = len(outside) > 0 and (kf is None or outside[0] < kf)
    stop = int(outside[0]) if left else (int(kf) if kf is not None else n - 1)
    inside = np.linalg.norm(out['p'][:stop + 1, :2] - g, axis=1) < GW.ARRIVE
    hold, k_arr = int(round(HOLD_S / DT)), None
    run = 0
    for k, ins in enumerate(inside):
        run = run + 1 if ins else 0
        if run >= hold:
            k_arr = k; break
    if k_arr is not None and kf is None and not left:
        stop = min(n - 1, k_arr + int(round(POST_S / DT)))
    end_p = P[stop].copy()
    end_yaw = yaw + yaw_of(out['quat'][stop])
    status = 'fell' if (kf is not None and not left) else ('left' if left else ('arrived' if k_arr is not None else 'short'))
    return dict(status=status, t_arrive=None if k_arr is None else round((k_arr - hold + 1) * DT, 2),
                t_walk=round(stop * DT, 2), final_cm=round(100 * float(np.linalg.norm(end_p - gw)), 1),
                start=[round(float(pw[0]), 3), round(float(pw[1]), 3), round(math.degrees(yaw), 1)]), end_p, end_yaw


def course():
    pw, yaw = np.array(C['start'][:2], float), math.radians(C['start'][2])
    goals = []
    for gi, gw in enumerate(C['goals']):
        gw = np.asarray(gw, float); tries = []
        while len(tries) < a.max_tries:
            r, pw, yaw = walk(pw, yaw, gw); tries.append(r)
            if r['status'] in ('fell', 'left'):                                 # operator reset: stand it up where it stopped
                pw = np.clip(pw, [lo_x + a.reset_inset, lo_y + a.reset_inset], [hi_x - a.reset_inset, hi_y - a.reset_inset])
            if r['status'] == 'arrived':
                break
        goals.append(dict(goal=gw.tolist(), reached=tries[-1]['status'] == 'arrived', walks=tries))
    W_ = [w for g in goals for w in g['walks']]
    summ = dict(goals=len(goals), reached=sum(g['reached'] for g in goals), walks=len(W_),
                falls=sum(w['status'] == 'fell' for w in W_), left=sum(w['status'] == 'left' for w in W_),
                short=sum(w['status'] == 'short' for w in W_), resets=sum(w['status'] in ('fell', 'left') for w in W_),
                first_try=sum(g['walks'][0]['status'] == 'arrived' for g in goals),
                walk_time_s=round(sum(w['t_walk'] for w in W_), 1),
                median_t_arrive=float(np.median([w['t_arrive'] for w in W_ if w['t_arrive'] is not None])) if any(
                    w['t_arrive'] is not None for w in W_) else None)
    return dict(summary=summ, goals=goals)


res = dict(args=vars(a), course=C, policies={})
t0 = time.time()
pols = [('zero_shot', pol0)] + [(os.path.basename(r.rstrip('/')), pickle.load(open(os.path.join(r, f'policy_it{a.it}.pkl'), 'rb'))['pol'])
                               for r in a.runs.split(',') if r]
for name, pol in pols:
    set_policy(pol)
    res['policies'][name] = course()
    print(name, res['policies'][name]['summary'], f'{time.time() - t0:.0f} s', flush=True)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(res, open(a.out, 'w'), indent=1)
print('saved', a.out)
