"""(12-18) Which stability margin predicts payload falls best, and how early? Per step: label 'falls within H s'.
AUC (higher = margin lower before falls) at H = 0.3 / 0.6 / 1.0 s; lead time at a 5 % false-alarm threshold (5th percentile of the
margin on steps >= 2 s from any fall); hardware payload walks (q1213 book2) and payload sim (fricE:0.6,1.8,0.4,0.10, 10 runs x 2 courses)."""
import sys, glob, json, math, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts'); sys.path.insert(0, '/tmp/claude-1009/-home-henry-ilc-ws/7d0b8e2b-7de4-4a0e-8e5f-5066c296f188/scratchpad/metrics')
from common import traj_metrics, DT
from stabmetrics import NAMES
from ilc_go1lla import srb as S, goalstage as GS
from zeroshot_cases import parse_case
P = 'runs/goalwalk/run_full_lambda/lightF_s0.pkl'
nom = GS.GoalSimWalker(P, 'run'); M = nom.env.mj_model; FS = np.asarray(nom.env._feet_site_id); KIN = S.LegKin(M)
def auc(x, y):                                 # P(margin on a pre-fall step < margin on a safe step)
    from scipy.stats import mannwhitneyu
    if y.sum() == 0 or (~y).sum() == 0: return float('nan')
    return 1 - mannwhitneyu(x[y], x[~y]).statistic / (y.sum() * (~y).sum())
def collect_hw():
    T = []
    for f in sorted(set(glob.glob('runs/hw/q1213/*book2*/walks/*.npz') + glob.glob('runs/hw/q1213/*book2*/it*/walks/*.npz'))):
        z = np.load(f, allow_pickle=True); meta = json.loads(str(z['meta'])); ab = meta.get('abort')
        if ab and ab['reason'].startswith('mocap stale'): continue
        kf = S.fall_index_feet(dict(p=z['p'], quat=z['quat'], qj=z['qj']), KIN)
        if ab: kf = ab['step'] if kf is None else min(kf, ab['step'])
        n = len(z['p']) if kf is None else kf + 1
        T.append((traj_metrics(M, FS, z['p'][:n], z['quat'][:n], z['qj'][:n]), kf))
    return T
def collect_sim():
    wk = GS.ChainSimWalker(P, 'run', **parse_case('fricE:0.6,1.8,0.4,0.10')); T = []
    for cf in ('courses/room_c0.json', 'courses/room_rev_c0.json'):
        C = json.load(open(cf)); G = np.asarray(C['goals'], np.float32)
        for rep in range(10):
            st = np.array(C['start'][:3], np.float32); st[2] = math.radians(C['start'][2])
            jr = np.random.default_rng(10_000 + rep); st[:2] += jr.uniform(-0.03, 0.03, 2); st[2] += math.radians(jr.uniform(-3, 3))
            prev = np.concatenate([[st[:2]], G[:-1]]); bud = np.array([GS.goal_budget_steps(np.linalg.norm(g - p), 3.0) for g, p in zip(G, prev)])
            n = int(np.ceil((bud.sum() + 10) / 500) * 500)
            o = wk.rollout_chain(G, bud, st, n, hold_n=0, seed=rep)
            done = np.where(o['gi'] >= len(G))[0]; end = int(done[0]) if len(done) else n
            kf = S.fall_index_feet({k: v[:end] for k, v in o.items()}, KIN)
            e = end if kf is None else kf + 1          # course continues after a sim fall? only use up to the first fall
            T.append((traj_metrics(M, FS, o['p'][:e], o['quat'][:e], o['qj'][:e]), kf))
    return T
def report(name, T):
    nf = sum(kf is not None for _, kf in T)
    print(f'== {name}: {len(T)} walks, {nf} falls, {sum(len(x) for x, _ in T)} steps', flush=True)
    for i, nm in enumerate(NAMES):
        out = []
        for H in (0.3, 0.6, 1.0):
            xs, ys = [], []
            for X, kf in T:
                k = np.arange(len(X)); y = np.zeros(len(X), bool)
                if kf is not None: y = (kf - k) <= H / DT
                xs.append(X[:, i]); ys.append(y)
            out.append(auc(np.concatenate(xs), np.concatenate(ys)))
        safe = np.concatenate([X[:, i][(np.arange(len(X)) < kf - 2 / DT) if kf is not None else slice(None)] for X, kf in T])
        thr = np.percentile(safe, 5); leads = []
        for X, kf in T:
            if kf is None: continue
            below = X[:, i] < thr; j = kf
            while j > 0 and below[j - 1]: j -= 1
            leads.append((kf - j) * DT if below[min(kf, len(X) - 1)] or below[kf - 1] else 0.0)
        leads = np.array(leads)
        print(f'  {nm:5s} AUC 0.3 s {out[0]:.2f} | 0.6 s {out[1]:.2f} | 1.0 s {out[2]:.2f} | 5%-FA lead: median {np.median(leads):.2f} s, '
              f'flagged >= 0.2 s ahead {np.mean(leads >= 0.2):.0%} of falls', flush=True)
report('HARDWARE payload walks', collect_hw())
report('SIM payload (nominal policy)', collect_sim())
