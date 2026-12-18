"""Signal-by-signal look at the switch to a target goal, eval protocol (resets after falls, jittered starts)."""
import sys, json, math, pickle, numpy as np, jax
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from ilc_go1lla import goalstage as GS, srb as S
from zeroshot_cases import parse_case
P = 'runs/goalwalk/run_full_lambda/lightF_s0.pkl'
course_f, TG, reps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
pols = [x.split('=') for x in sys.argv[4].split(',')]
real = GS.ChainSimWalker(P, 'run', **parse_case('fricE:0.6,1.8,0.4,0.10')); KIN = S.LegKin(real.env.mj_model)
norm_p, pol0 = real.params[0], real.params[1]
C = json.load(open(course_f)); lo_x, hi_x, lo_y, hi_y = C['bounds']
def setp(pol):
    real.params = (norm_p, pol) + tuple(real.params[2:]); real._chain = jax.jit(real._rollout_chain, static_argnames=('n', 'hold_n'))
def yaw_of(q): return math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
def rpy(q):
    r = math.degrees(math.atan2(2*(q[0]*q[1]+q[2]*q[3]), 1-2*(q[1]**2+q[2]**2))); p = math.degrees(math.asin(max(-1, min(1, 2*(q[0]*q[2]-q[3]*q[1])))))
    return r, p
def run(rep):
    G = np.asarray(C['goals'], np.float32)
    pose = np.array(C['start'][:3], np.float32); pose[2] = math.radians(C['start'][2])
    jr = np.random.default_rng(10_000 + rep); pose[:2] += jr.uniform(-0.03, 0.03, 2); pose[2] += math.radians(jr.uniform(-3, 3))
    gi0, falls = 0, np.zeros(len(G), int)
    while gi0 < len(G):
        rem = G[gi0:]; prev = np.concatenate([[pose[:2]], rem[:-1]])
        budget = np.array([GS.goal_budget_steps(np.linalg.norm(g - p), 3.0) for g, p in zip(rem, prev)])
        n = int(np.ceil((budget.sum() + 10) / 500) * 500)
        out = real.rollout_chain(rem, budget, pose, n, hold_n=0, seed=rep)
        done = np.where(out['gi'] >= len(rem))[0]; end = int(done[0]) if len(done) else n
        kf = S.fall_index_feet({k: v[:end] for k, v in out.items()}, KIN)
        stop = int(kf) if kf is not None else end
        gi = np.asarray(out['gi']) + gi0
        w = np.where(gi[:stop + 1] == TG)[0]
        if len(w) and gi0 <= TG:
            sw = int(w[0]) if gi0 < TG else 0
            fell_here = kf is not None and gi[stop] == TG
            yield sw, stop if fell_here else None, out, gi0 == TG
            if gi0 < TG or fell_here or stop >= end:
                pass
        if stop >= end: return
        j = int(gi[stop]); falls[j] += 1
        q = out['quat'][stop]
        pose = np.array([*np.clip(out['p'][stop, :2], [lo_x + .15, lo_y + .15], [hi_x - .15, hi_y - .15]), yaw_of(q)], np.float32)
        if falls[j] >= 3: gi0 = j + 1
        else: gi0 = j
        if gi0 > TG: return
for name, pk in pols:
    setp(pol0 if pk == 'zs' else pickle.load(open(pk, 'rb'))['pol'])
    for rep in range(reps):
        for sw, kf, o, retry in run(rep):
            q = np.asarray(o['quat']); v = np.asarray(o['v']); p = np.asarray(o['p']); qj = np.asarray(o['qj']); con = np.asarray(o['contact'])
            g = np.asarray(C['goals'][TG]); y = yaw_of(q[sw]); gb = math.degrees((math.atan2(g[1]-p[sw,1], g[0]-p[sw,0]) - y + math.pi) % (2*math.pi) - math.pi)
            print(f'\n[{name} rep{rep}{" retry" if retry else ""}] switch step {sw}, goal bearing at switch {gb:+.0f} deg, '
                  f'{"FALL at +%.2f s" % ((kf - sw) * 0.02) if kf is not None else "no fall"}')
            ks = list(range(max(0, sw - 10), min(len(q) - 1, (kf if kf is not None else sw + 60) + 1), 5))
            feet_prev = None; lines = {k: [] for k in ('t', 'vx', 'vy', 'wz', 'roll', 'pitch', 'h', 'cont', 'slip', '|a|')}
            for k in ks:
                R = np.asarray(S.quat_R(q[k])); vb = R.T @ v[k, :3]; wb = R.T @ v[k, 3:6]
                pos, _ = KIN.at(qj[k]); fw = p[k] + (R @ pos.T).T
                pos1, _ = KIN.at(qj[k + 1]); R1 = np.asarray(S.quat_R(q[k + 1])); fw1 = p[k + 1] + (R1 @ pos1.T).T
                fv = np.linalg.norm((fw1 - fw)[:, :2], axis=1) / 0.02; c = con[k].astype(bool) if con.ndim == 2 else np.ones(4, bool)
                r_, p_ = rpy(q[k])
                lines['t'].append(f'{(k - sw) * 0.02:+.2f}'); lines['vx'].append(f'{vb[0]:+.2f}'); lines['vy'].append(f'{vb[1]:+.2f}')
                lines['wz'].append(f'{wb[2]:+.2f}'); lines['roll'].append(f'{r_:+.0f}'); lines['pitch'].append(f'{p_:+.0f}')
                lines['h'].append(f'{-(R @ pos.T)[2].min():.2f}'); lines['cont'].append(''.join('x' if b else '.' for b in c[:4]))
                lines['slip'].append(f'{(fv[c[:4]].max() if c[:4].any() else 0):.2f}'); lines['|a|'].append(f'{np.sqrt(np.mean(np.asarray(o["a"])[k] ** 2)):.2f}')
            for kk, vv in lines.items(): print(f'  {kk:5s} ' + ' '.join(f'{x:>5s}' for x in vv))
