import sys, json, math, pickle, numpy as np, jax
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from ilc_go1lla import goalstage as GS, srb as S
from zeroshot_cases import parse_case
P = 'runs/goalwalk/run_full_lambda/lightF_s0.pkl'
real = GS.ChainSimWalker(P, 'run', **parse_case('fricE:0.6,1.8,0.4,0.10')); KIN = S.LegKin(real.env.mj_model)
course, GOAL = sys.argv[1], int(sys.argv[2])
C = json.load(open(f'courses/{course}.json')); G = np.asarray(C['goals'], np.float32)
start = np.array(C['start'][:3], np.float32); start[2] = math.radians(C['start'][2])
prev = np.concatenate([[start[:2]], G[:-1]]); budget = np.array([GS.goal_budget_steps(np.linalg.norm(g - p), 3.0) for g, p in zip(G, prev)])
pol0 = real.params[1]
def rp(q):
    r = np.degrees(np.arctan2(2*(q[:,0]*q[:,1]+q[:,2]*q[:,3]), 1-2*(q[:,1]**2+q[:,2]**2)))
    p = np.degrees(np.arcsin(np.clip(2*(q[:,0]*q[:,2]-q[:,3]*q[:,1]), -1, 1))); return r, p
tags = [('zero_shot', None)] + [(f's{k}', f'runs/cont/FB_lF_rk2_s{k}/policy_it4.pkl') for k in (0, 3, 4, 5)]
for seed in (0, 1):
  for tag, pk in tags:
    pol = pol0 if pk is None else pickle.load(open(pk, 'rb'))['pol']
    real.params = (real.params[0], pol) + tuple(real.params[2:]); real._chain = jax.jit(real._rollout_chain, static_argnames=('n', 'hold_n'))
    o = real.rollout_chain(G[:GOAL + 1], budget[:GOAL + 1], start, int(budget[:GOAL + 1].sum()) + 50, hold_n=0, seed=seed)
    kf = S.fall_index_feet(o, KIN); gi = np.asarray(o['gi'])
    w = np.where(gi == GOAL)[0]
    if not len(w): print(tag, 'never reached goal', GOAL, 'fall', kf); continue
    sw = int(w[0]); q = np.asarray(o['quat']); r, p = rp(q)
    v = np.asarray(o['v']); wz = v[:, 5]; sp = np.linalg.norm(v[:, :2], axis=1)
    yaw = np.arctan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]), 1-2*(q[:,2]**2+q[:,3]**2))
    gb = np.degrees((np.arctan2(G[GOAL][1]-np.asarray(o['p'])[sw,1], G[GOAL][0]-np.asarray(o['p'])[sw,0]) - yaw[sw] + np.pi) % (2*np.pi) - np.pi)
    print(f'seed{seed} {tag:9s} switch->goal{GOAL} step {sw}, goal bearing {gb:+.0f} deg, fall {kf if kf is not None and kf>=sw else None}')
    ks = range(sw - 10, min(sw + 41, len(sp)), 5)
    print('   t(s)   ' + ' '.join(f'{(k - sw) * 0.02:+5.2f}' for k in ks))
    for nm, x, f in [('speed', sp, '{:+5.2f}'), ('wz', wz, '{:+5.2f}'), ('roll', r, '{:+5.1f}'), ('pitch', p, '{:+5.1f}')]:
        print(f'   {nm:7s}' + ' '.join(f.format(x[k]) for k in ks))
