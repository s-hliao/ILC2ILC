"""(12-19) Encoder zero +2 deg: how big is the ideal action correction? Along the real (biased) walk: du* = pi(obs with the TRUE
angle) - pi(obs as seen, angle + 2 deg). rms per step vs the stage's per-iteration cap 0.03; and what the walk looks like with du*."""
import os, sys, json, math, numpy as np, jax, jax.numpy as jnp
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'); sys.path.insert(0, ROOT); os.chdir(ROOT)
from ilc_go1lla import goalstage as GS, pendwalk as PW, pendstage as PS, walkenv as WE
P = 'runs/pend_1218/pend_L40_s0b/params.pkl'
wk = PS.PendChainWalker(P, PW.PendCfg(), th_offset_deg=2.0)
for cf in ('room_c0', 'room_rev_c0'):
    C = json.load(open(f'courses/{cf}.json')); G = np.asarray(C['goals'], np.float32)
    st = np.array([C['start'][0], C['start'][1], math.radians(C['start'][2])], np.float32)
    prev = np.concatenate([[st[:2]], G[:-1]]); bud = np.array([GS.goal_budget_steps(np.linalg.norm(g - p), 3.0) for g, p in zip(G, prev)])
    n = 1500; o = wk.rollout_chain(G, bud, st, n)
    obs = jnp.asarray(o['obs_state']); obs_true = obs.at[:, -5].add(-np.radians(2.0))
    pi = jax.vmap(lambda x: WE.policy_apply(wk.net, wk.params, {'state': x}))
    du = np.asarray(pi(obs_true) - pi(obs))
    rms = np.sqrt(np.mean(du ** 2, 1))
    print(f'{cf}: ideal correction rms per step: median {np.median(rms):.3f}, mean {np.sqrt(np.mean(du ** 2)):.3f}, p90 {np.percentile(rms, 90):.3f} (stage cap per iteration 0.03)', flush=True)
    sc = PS.pole_scores(o, 10.0)
    o2 = wk.rollout_chain(G, bud, st, n, du=du)                    # open-loop replay of du* on the same walk (policy in the loop)
    sc2 = PS.pole_scores(o2, 10.0)
    print(f'   walk as flown: stop hits {sc["stop_hits"]}, pole rms {sc["th_rms"]:.2f} | with du* replayed open-loop: stop hits {sc2["stop_hits"]}, pole rms {sc2["th_rms"]:.2f}', flush=True)
