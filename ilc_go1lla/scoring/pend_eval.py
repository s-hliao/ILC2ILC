"""(12-19) Score PENDULUM-walker networks on a real pole: room_c0 + room_rev_c0, 10 jittered starts each (as course_eval_multi).
    python scoring/pend_eval.py --params BASE_params.pkl --real-pole M L FRIC [--real-th-offset D --real-th-delay K] \
        --pols name=stage_dir/policy_it3.pkl,... --out X.json        (zero-shot = the base network, always scored)
Per network: falls/run, pole stop hits/run, share of time on a stop, rms pole angle, goals/min (mean +- 95% CI)."""
import argparse, os, sys, json, math, pickle, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from ilc_go1lla import srb as S, goalstage as GS, pendwalk as PW, pendstage as PS
import jax
ap = argparse.ArgumentParser()
ap.add_argument('--params', required=True); ap.add_argument('--real-pole', type=float, nargs=3, default=[0.30, 0.40, 0.0])
ap.add_argument('--real-th-offset', type=float, default=0.0); ap.add_argument('--real-th-delay', type=int, default=0)
ap.add_argument('--pols', default=''); ap.add_argument('--reps', type=int, default=10); ap.add_argument('--out', required=True)
a = ap.parse_args()
wk = PS.PendChainWalker(a.params, PW.PendCfg(m_tip=a.real_pole[0], L=a.real_pole[1], frictionloss=a.real_pole[2]),
                        th_offset_deg=a.real_th_offset, th_delay=a.real_th_delay)
KIN = S.LegKin(GS.GoalSimWalker('runs/goalwalk/run_full_lambda/lightF_s0.pkl', 'run').env.mj_model)
base = wk.params
pols = [('zero_shot', None)] + [tuple(x.split('=', 1)) for x in a.pols.split(',') if x]
res = {}
for name, path in pols:
    if path is None:
        wk.params = base
    else:
        d = pickle.load(open(path, 'rb')); wk.params = (d['norm'], d['pol']) + tuple(base[2:])
    wk._chain = jax.jit(wk._rollout_chain, static_argnames=('n',))
    R = []
    for cf in ('room_c0', 'room_rev_c0'):
        C = json.load(open(f'courses/{cf}.json')); G = np.asarray(C['goals'], np.float32)
        for rep in range(a.reps):
            st = np.array(C['start'][:3], np.float32); st[2] = math.radians(C['start'][2])
            jr = np.random.default_rng(10_000 + rep); st[:2] += jr.uniform(-0.03, 0.03, 2); st[2] += math.radians(jr.uniform(-3, 3))
            prev = np.concatenate([[st[:2]], G[:-1]]); bud = np.array([GS.goal_budget_steps(np.linalg.norm(g - p), 3.0) for g, p in zip(G, prev)])
            n = int(np.ceil((bud.sum() + 10) / 500) * 500); o = wk.rollout_chain(G, bud, st, n, seed=rep)
            dn = np.where(o['gi'] >= len(G))[0]; end = int(dn[0]) if len(dn) else n
            kf = S.fall_index_feet({k: o[k][:end] for k in ('p', 'quat', 'qj')}, KIN); stop = end if kf is None else kf
            sc = PS.pole_scores(o, wk.pend.theta_max_deg, stop)
            R.append(dict(course=cf, fell=kf is not None, goals=int(o['reach'][:stop].sum()), t=stop * 0.02, **sc))
    f = lambda k: np.array([r[k] for r in R], float)
    ci = lambda x: float(1.96 * x.std(ddof=1) / math.sqrt(len(x)))
    gpm = f('goals') / f('t') * 60
    res[name] = dict(falls=float(f('fell').mean()), stop_hits=float(f('stop_hits').mean()), stop_hits_ci=ci(f('stop_hits')),
                     stop_share=float(f('stop_share').mean()), th_rms=float(f('th_rms').mean()), th_rms_ci=ci(f('th_rms')),
                     gpm=float(gpm.mean()), gpm_ci=ci(gpm), runs=R)
    r = res[name]
    print(f"{name:16s} falls/run {r['falls']:.2f} | stop hits/run {r['stop_hits']:.1f} +- {r['stop_hits_ci']:.1f} | on-stop {100*r['stop_share']:.1f}% "
          f"| pole rms {r['th_rms']:.2f} +- {r['th_rms_ci']:.2f} deg | goals/min {r['gpm']:.1f} +- {r['gpm_ci']:.1f}", flush=True)
json.dump(res, open(a.out, 'w'), indent=1)
