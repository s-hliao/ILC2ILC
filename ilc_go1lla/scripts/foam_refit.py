"""(2026-12-06) Re-fit the deployment foam so it is PHYSICAL as well as falling at the hardware rate.
Measured problem (scratchpad foamphys/): the fitted foam foamE:0.1,0.05,2.0 lets the feet sit 7-9 cm deep while walking and 13-18 cm
when standing, still sinking 0.4-0.7 cm/s after 3 s (any solver iteration count), deeper than the 10 cm mat. Hardware (11-24 runbook):
on the 10 cm foam the robot stood ~6 cm higher than on the floor -> ~4 cm sink; goal_vel2_s0 fell ~9/11 (~1.5 s); floor 0/2.
Candidates: floor solref [tc, dr], solimp [d0, 0.95, width, 0.5, 2], elliptic cones (as foamE). d0 > 0 = stiff from the first mm
(the old fit had d0 = 0: zero impedance at zero penetration).
Candidates looped, 8 goals batched (floor contact params are traced inputs: one compile), per candidate:
  nominal walker vel2_s0 (the network that fell on the real foam), 8 bearings x 1 m: falls, time to fall
  full-DR walker A3 (does not fall): walking stance depth (median), standing depth 0.5 s after arrival and at the end, creep rate.
Target (fixed before running): standing sink 2.5-5.5 cm, creep <= 0.1 cm/s, vel2_s0 falls >= 6/8. Output JSON per candidate.
    ~/venvs/pg0/bin/python scripts/foam_refit.py --out results/foam_refit_1206.json
"""
import argparse, itertools, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import jax                                             # noqa: E402
import jax.numpy as jnp                                # noqa: E402
from ilc_go1lla import srb as S, goalstage as GS, goalwalk as GW, walkenv as WE   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--nom', default='runs/goalwalk/L_vel2_s0/params.pkl')
ap.add_argument('--dr', default='runs/goalwalk/L_ax_A3_motors/params.pkl')
ap.add_argument('--tc', type=float, nargs='+', default=[0.02, 0.04, 0.06, 0.1])
ap.add_argument('--width', type=float, nargs='+', default=[0.01, 0.02, 0.03, 0.05])
ap.add_argument('--damp', type=float, nargs='+', default=[1.0, 2.0])
ap.add_argument('--d0', type=float, nargs='+', default=[0.0, 0.5, 0.8])
ap.add_argument('--chunk', type=int, default=24, help='candidates per batched call')
ap.add_argument('--out', required=True)
a = ap.parse_args()

CANDS = list(itertools.product(a.tc, a.width, a.damp, a.d0)) + [(0.1, 0.05, 2.0, 0.0)]      # last = the current fit (reference)
BEAR = np.arange(8) * 45.0
GOALS = np.stack([[np.cos(np.radians(b)), np.sin(np.radians(b))] for b in BEAR]).astype(np.float32)
FLOOR = WE.FLOOR


def walker(p):
    return GS.GoalSimWalker(p, 'vel2', cone='elliptic', foam=(0.1, 0.05, 2.0))


W_nom, W_dr = walker(a.nom), walker(a.dr)
KIN = S.LegKin(W_nom.env.mj_model)
N = GS.walk_steps(GOALS[0])


def make(w):
    m0 = w.env._mjx_model

    def one(sr, si, g):
        w.env._mjx_model = m0.replace(geom_solref=m0.geom_solref.at[FLOOR].set(sr), geom_solimp=m0.geom_solimp.at[FLOOR].set(si))
        try:
            return w._rollout(g, jnp.zeros((N, 12)), jax.random.PRNGKey(0), N)
        finally:
            w.env._mjx_model = m0
    # (12-06) goals batched, candidates LOOPED: a vmap over candidate model fields returned identical near-rigid walks for every
    # candidate (MJX warp backend; checked in scratchpad foamphys/batch_check.py), while the goal-only vmap equals the direct rollout
    f = jax.jit(lambda sr, si, gs: {k: v for k, v in jax.vmap(one, in_axes=(None, None, 0))(sr, si, gs).items() if k in ('p', 'quat', 'qj')})
    return lambda SR, SI, gs: jax.tree.map(lambda *xs: np.stack(xs), *[jax.tree.map(np.asarray, f(SR[i], SI[i], gs)) for i in range(len(SR))])


roll_nom, roll_dr = make(W_nom), make(W_dr)


def feet_depth(o):
    F = np.stack([o['p'][k] + (np.asarray(S.quat_R(o['quat'][k])) @ KIN.at(o['qj'][k])[0].T).T for k in range(len(o['p']))])
    return 100 * (0.023 - F[:, :, 2])


res = []
for c0 in range(0, len(CANDS), a.chunk):
    C = CANDS[c0:c0 + a.chunk]
    sr = jnp.asarray([[tc, dr] for tc, w_, dr, d0 in C], jnp.float32)
    si = jnp.asarray([[d0, 0.95, w_, 0.5, 2.0] for tc, w_, dr, d0 in C], jnp.float32)
    on = jax.tree.map(np.asarray, roll_nom(sr, si, jnp.asarray(GOALS)))
    od = jax.tree.map(np.asarray, roll_dr(sr, si, jnp.asarray(GOALS)))
    for i, (tc, w_, dr, d0) in enumerate(C):
        falls, tf = 0, []
        for j in range(len(GOALS)):
            o = {k: v[i, j] for k, v in on.items()}
            kf = S.fall_index_feet(o, KIN)
            if kf is not None:
                falls += 1; tf.append(kf * 0.02)
        walk_d, st0, st1, creep, dfalls = [], [], [], [], 0
        for j in range(len(GOALS)):
            o = {k: v[i, j] for k, v in od.items()}
            kf = S.fall_index_feet(o, KIN)
            if kf is not None:
                dfalls += 1; continue
            dep = feet_depth(o)
            d = np.linalg.norm(o['p'][:, :2] - GOALS[j], axis=1)
            ka = int(np.argmax(d < GW.ARRIVE)) if (d < GW.ARRIVE).any() else N - 100
            wd = dep[:ka][dep[:ka] > 0.3]
            walk_d.append(float(np.median(wd)) if len(wd) else 0.0)
            s0, s1 = min(ka + 25, N - 1), N - 1
            st0.append(float(dep[s0].mean())); st1.append(float(dep[s1].mean()))
            creep.append((dep[s1].mean() - dep[s0].mean()) / max((s1 - s0) * 0.02, 0.02))
        r = dict(tc=tc, width=w_, damp=dr, d0=d0, nom_falls=falls, nom_t_fall=round(float(np.mean(tf)), 2) if tf else None,
                 dr_falls=dfalls, walk_depth_cm=round(float(np.mean(walk_d)), 2) if walk_d else None,
                 stand_depth_cm=round(float(np.mean(st0)), 2) if st0 else None, stand_depth_end_cm=round(float(np.mean(st1)), 2) if st1 else None,
                 creep_cm_s=round(float(np.mean(creep)), 3) if creep else None)
        r['pass'] = bool(r['stand_depth_cm'] is not None and 2.5 <= r['stand_depth_cm'] <= 5.5 and r['creep_cm_s'] <= 0.1 and falls >= 6)
        res.append(r)
        print(json.dumps(r), flush=True)
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
json.dump(res, open(a.out, 'w'), indent=1)
