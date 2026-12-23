"""(12-19) GAP SCREEN (C1) over more real poles incl. pole-sensor faults (encoder zero offset, 1-step delay). From pend_zs.py.
(12-18) Pendulum walker, ILC-ability C1 (is there a gap?): the network trained on the NOMINAL pole, zero-shot on the nominal
pole and on 'real' poles (tip x1.5, shorter L 0.30, sticky pivot 0.03 N m), courses room_c0 / room_rev_c0, 10 jittered starts.
Per run: robot falls (first fall ends the run), pole stop hits, share of time on a stop, rms pole angle, goals reached per minute."""
import os, sys, json, math, numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'); sys.path.insert(0, ROOT); os.chdir(ROOT)
from ilc_go1lla import srb as S, goalstage as GS, pendwalk as PW, pendstage as PS
P = sys.argv[1]
POLES = dict(nominal=(PW.PendCfg(), {}), tip_x2=(PW.PendCfg(m_tip=0.60), {}), short_L25=(PW.PendCfg(L=0.25), {}),
             stiff_pivot=(PW.PendCfg(frictionloss=0.08), {}), enc_off2=(PW.PendCfg(), dict(th_offset_deg=2.0)),
             enc_off4=(PW.PendCfg(), dict(th_offset_deg=4.0)), enc_delay1=(PW.PendCfg(), dict(th_delay=1)),
             tip_x2_off2=(PW.PendCfg(m_tip=0.60), dict(th_offset_deg=2.0)))
KIN = S.LegKin(GS.GoalSimWalker('runs/goalwalk/run_full_lambda/lightF_s0.pkl', 'run').env.mj_model)
res = {}
for name, (pc, sens) in POLES.items():
    wk = PS.PendChainWalker(P, pc, **sens); R = []
    for cf in ('room_c0', 'room_rev_c0'):
        C = json.load(open(f'courses/{cf}.json')); G = np.asarray(C['goals'], np.float32)
        for rep in range(10):
            st = np.array(C['start'][:3], np.float32); st[2] = math.radians(C['start'][2])
            jr = np.random.default_rng(10_000 + rep); st[:2] += jr.uniform(-0.03, 0.03, 2); st[2] += math.radians(jr.uniform(-3, 3))
            prev = np.concatenate([[st[:2]], G[:-1]]); bud = np.array([GS.goal_budget_steps(np.linalg.norm(g - p), 3.0) for g, p in zip(G, prev)])
            n = int(np.ceil((bud.sum() + 10) / 500) * 500); o = wk.rollout_chain(G, bud, st, n, seed=rep)
            dn = np.where(o['gi'] >= len(G))[0]; end = int(dn[0]) if len(dn) else n
            kf = S.fall_index_feet({k: o[k][:end] for k in ('p', 'quat', 'qj')}, KIN); stop = end if kf is None else kf
            sc = PS.pole_scores(o, pc.theta_max_deg, stop)
            R.append(dict(course=cf, fell=kf is not None, goals=int(o['reach'][:stop].sum()), t=stop * 0.02, **sc))
    f = lambda k: np.array([r[k] for r in R], float)
    ci = lambda x: 1.96 * x.std(ddof=1) / math.sqrt(len(x))
    gpm = f('goals') / f('t') * 60
    res[name] = R
    print(f'{name:13s} falls/run {f("fell").mean():.2f} | stop hits/run {f("stop_hits").mean():.1f} +- {ci(f("stop_hits")):.1f} | on-stop share {100*f("stop_share").mean():.1f}% '
          f'| pole rms {f("th_rms").mean():.2f} deg | goals/min {gpm.mean():.1f} +- {ci(gpm):.1f}', flush=True)
json.dump(res, open('diagnostics/diag_1218/pend_gap_screen.json', 'w'), indent=1)
