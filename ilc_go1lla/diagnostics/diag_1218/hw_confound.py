"""(12-18, test 2) Hardware confounds of the payload falls.
 A. Direction of each fall: lean of the body z-axis (yaw frame: forward / left) when the tilt first passes 20 deg, vs
    (i) the payload side and (ii) the CoM velocity direction 0.3 s earlier. Offset-driven falls lean to the payload side whatever the
    velocity; momentum-driven falls lean along the velocity. Reference: the same numbers on payload-sim falls (dy = +0.4 m, left).
 B. Standing bias: mean roll / pitch while walking straight (|wz| < 0.3 rad/s, speed > 0.15 m/s, >= 1.5 s from any fall),
    payload walks vs bare walks (any network), per-walk means +- 95 % CI."""
import os, sys, glob, json, math, numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'); sys.path.insert(0, ROOT); os.chdir(ROOT)
from ilc_go1lla import srb as S, goalstage as GS
from ilc_go1lla.zeroshot_cases import parse_case
DT = 0.02
def Rq(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
def lean_and_vel(p, quat, kf):
    R = np.array([Rq(q) for q in quat[:kf + 1]]); tilt = np.degrees(np.arccos(np.clip(R[:, 2, 2], -1, 1)))
    j = int(np.argmax(tilt > 20)) if (tilt > 20).any() else kf
    yaw = math.atan2(R[j, 1, 0], R[j, 0, 0]); c, s = math.cos(yaw), math.sin(yaw); Ry = np.array([[c, s], [-s, c]])
    zb = Ry @ R[j, :2, 2]; lean = math.degrees(math.atan2(zb[1], zb[0]))            # 0 = forward, +90 = left
    jv = max(1, j - 15); v = Ry @ ((p[jv, :2] - p[jv - 1, :2]) / DT); vd = math.degrees(math.atan2(v[1], v[0]))
    return lean, vd, float(np.hypot(*v))
def quad(a):
    a = (a + 180) % 360 - 180
    return 'fwd' if -45 <= a < 45 else 'left' if 45 <= a < 135 else 'right' if -135 <= a < -45 else 'back'
def angdiff(a, b): return abs((a - b + 180) % 360 - 180)
KIN = None
def hw_walks(patterns):
    out = []
    for f in sorted(set(sum([glob.glob(p) for p in patterns], []))):
        z = np.load(f, allow_pickle=True); meta = json.loads(str(z['meta'])); ab = meta.get('abort')
        if ab and str(ab.get('reason', '')).startswith('mocap stale'): continue
        kf = S.fall_index_feet(dict(p=z['p'], quat=z['quat'], qj=z['qj']), KIN)
        if ab and 'tilt' in str(ab.get('reason', '')): kf = ab['step'] if kf is None else min(kf, ab['step'])
        out.append((f, z['p'], z['quat'], z['v'], kf))
    return out
def report_falls(name, W):
    L = []
    for f, p, q, v, kf in W:
        if kf is None or kf < 20: continue
        lean, vd, sp = lean_and_vel(p, q, kf); L.append((lean, vd, sp))
    if not L: print(f'{name}: no falls'); return
    L = np.array(L); qs = [quad(x) for x in L[:, 0]]
    print(f'{name}: {len(L)} falls | lean direction: ' + ', '.join(f'{k} {qs.count(k)}' for k in ('left', 'right', 'fwd', 'back'))
          + f' | lean within 45 deg of the velocity 0.3 s before: {np.mean([angdiff(a, b) < 45 for a, b in L[:, :2]]):.0%}'
          f' (median speed {np.median(L[:, 2]):.2f} m/s)', flush=True)
def report_bias(name, W):
    per = []
    for f, p, q, v, kf in W:
        n = len(p) if kf is None else max(0, kf - int(1.5 / DT))
        if n < 50: continue
        R = np.array([Rq(x) for x in q[:n]]); roll = np.degrees(np.arctan2(R[:, 2, 1], R[:, 2, 2])); pitch = np.degrees(-np.arcsin(np.clip(R[:, 2, 0], -1, 1)))
        sp = np.linalg.norm(np.gradient(p[:n, :2], DT, axis=0), axis=1); wz = v[:n, 5]
        m = (sp > 0.15) & (np.abs(wz) < 0.3)
        if m.sum() >= 25: per.append((roll[m].mean(), pitch[m].mean(), m.sum()))
    if not per: print(f'{name}: no straight walking'); return
    P = np.array(per); ci = lambda x: 1.96 * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float('nan')
    print(f'{name}: {len(P)} walks, {int(P[:, 2].sum())} straight steps | roll {P[:, 0].mean():+.2f} +- {ci(P[:, 0]):.2f} deg (+ = left side UP; payload is on the left)'
          f' | pitch {P[:, 1].mean():+.2f} +- {ci(P[:, 1]):.2f} deg', flush=True)
if __name__ == '__main__':
    nom = GS.GoalSimWalker('runs/goalwalk/run_full_lambda/lightF_s0.pkl', 'run'); KIN = S.LegKin(nom.env.mj_model)
    PAY = hw_walks(['runs/hw/q1213/*book2*/walks/*.npz', 'runs/hw/q1213/*book2*/it*/walks/*.npz'])
    BARE13 = hw_walks(['runs/hw/q1213/NF_bare/walks/*.npz'])
    BARE11 = hw_walks(['runs/hw/eval_nominal_zs/**/*.npz', 'runs/hw/goal_vel2_nominal_zs/**/*.npz', 'runs/hw/goal_vel2_floor_outback/**/*.npz'])
    print('== A. fall direction'); report_falls('HW payload', PAY); report_falls('HW bare (12-13)', BARE13)
    # sim reference: payload sim falls (left offset) and nominal sim
    for case, nm in (('fricE:0.6,1.8,0.4,0.10', 'SIM payload dy=+0.4 (left)'),):
        wk = GS.ChainSimWalker('runs/goalwalk/run_full_lambda/lightF_s0.pkl', 'run', **parse_case(case)); W = []
        for cf in ('room_c0', 'room_rev_c0'):
            C = json.load(open(f'courses/{cf}.json')); G = np.asarray(C['goals'], np.float32)
            for rep in range(10):
                st = np.array(C['start'][:3], np.float32); st[2] = math.radians(C['start'][2])
                jr = np.random.default_rng(10_000 + rep); st[:2] += jr.uniform(-0.03, 0.03, 2); st[2] += math.radians(jr.uniform(-3, 3))
                prev = np.concatenate([[st[:2]], G[:-1]]); bud = np.array([GS.goal_budget_steps(np.linalg.norm(g - p), 3.0) for g, p in zip(G, prev)])
                n = int(np.ceil((bud.sum() + 10) / 500) * 500); o = wk.rollout_chain(G, bud, st, n, hold_n=0, seed=rep)
                kf = S.fall_index_feet({k: o[k] for k in ('p', 'quat', 'qj')}, KIN); W.append(('sim', o['p'], o['quat'], o['v'], kf))
        report_falls(nm, W); report_bias(nm, W)
    print('== B. straight-walking bias'); report_bias('HW payload', PAY); report_bias('HW bare (12-13, nomF net)', BARE13); report_bias('HW bare (11-xx sessions)', BARE11)
