#!/usr/bin/env python3
"""screen_tracks_1208.py (2026-12-08): find car tracks where a zero-shot network visibly struggles (user: square2fast / oval show
barely any change). Same env as inspect_car_1207.py (camp_anchor.sh: mu 0.6, plans_nom06). For each plan: every tier car, its it-0
policy from RUN, 2 laps, start r0 and r2, perturbation seed 701. Per plan: fails, median / p90 lateral error (distance to plan point
idx), pace (mean v / mean plan v), plan peak lateral accel v^2 |kappa| (feasibility vs mu g = 5.9 m/s^2).
    python screen_tracks_1208.py --run RUN --out OUT.json PLAN [PLAN ...]"""
import argparse, json, os, sys
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)
for k, v in dict(F1T_MU='0.6', F1T_PLANS=D + '/plans_nom06', F1T_DEV_TIME='1', F1T_SPIN_RHO='3', NUMBA_NUM_THREADS='1',
                 OMP_NUM_THREADS='1', JAX_PLATFORMS='cpu').items():
    os.environ[k] = v
import bank, policy_runtime as pr, real_car as rc, mb_car   # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--it', type=int, default=0)
    ap.add_argument('--procs', type=int, default=16); ap.add_argument('--out', required=True); ap.add_argument('plans', nargs='+')
    a = ap.parse_args()
    CARS = sorted(k for k in mb_car.REAL_CARS if k[:5] in ('tiera', 'tierb', 'tierc'))
    perts = np.random.default_rng(701).normal(size=(len(CARS), 1, 4, 5)) * 0.5
    pols = {c: pr.load_policy(f'{a.run}/its/it{a.it}_{c}_policy.npz') for c in CARS}
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for name in a.plans:
        if name in out:
            continue
        plan = bank.load_bank([name])[0]; L = float(plan['length']); zp = np.asarray(plan['z']); xy = np.asarray(plan['xy'])
        vplan = np.hypot(zp[:, 2], zp[:, 3]); kap = np.asarray(plan['kappa'])
        jobs, meta = [], []
        for ci, c in enumerate(CARS):
            for r in (0, 2):
                jobs.append(dict(car_name=c, plan=plan, policy=pols[c], laps=2.0, s0=r / 4 * L, pert=perts[ci, 0, r], seed=701 + r)); meta.append((c, r))
        res = rc.run_many(jobs, procs=a.procs); rows = []
        for (c, r), o in zip(meta, res):
            x, idx = np.asarray(o['x']), np.asarray(o['idx']) % len(xy)
            ey = np.linalg.norm(x[:, :2] - xy[idx], axis=1); v = np.hypot(x[:, 3], x[:, 4])
            rows.append(dict(car=c, r=r, failed=bool(o['failed']), ey_rms=float(np.sqrt(np.mean(ey ** 2))), ey_max=float(ey.max()),
                             pace=float(np.mean(v) / np.mean(vplan[idx])), beta_peak=float(np.degrees(np.max(np.abs(np.arctan2(x[:, 4], x[:, 3])))))))
        ok = [q for q in rows if not q['failed']]
        s = dict(n=len(rows), fails=sum(q['failed'] for q in rows), fail_cars=sorted({q['car'] for q in rows if q['failed']}),
                 ey_med_cm=round(100 * np.median([q['ey_rms'] for q in ok]), 1) if ok else None,
                 ey_p90_cm=round(100 * np.percentile([q['ey_rms'] for q in ok], 90), 1) if ok else None,
                 ey_max_cm=round(100 * np.median([q['ey_max'] for q in ok]), 1) if ok else None,
                 pace=round(float(np.median([q['pace'] for q in ok])), 3) if ok else None,
                 vmax=round(float(vplan.max()), 2), alat_peak=round(float(np.max(vplan ** 2 * np.abs(kap))), 2), length=round(L, 1))
        out[name] = dict(summary=s, runs=rows); print(name, json.dumps(s), flush=True)
        json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
