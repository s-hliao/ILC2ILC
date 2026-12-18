#!/usr/bin/env python3
"""inspect_car_1208_fixspin.py (2026-12-08: = inspect_car_1208_fix.py with the spin rule back on (F1T_SPIN_RHO 3));
inspect_car_1208_fix.py (2026-12-08: = inspect_car_1208_noend.py with the mb_fiala slide fix F1T_MB_SLIDEFIX=1);
inspect_car_1208_noend.py (2026-12-08: = inspect_car_1208.py with NO run end (no spin rule, no wall: F1T_SPIN_RHO 0, F1T_NO_CRASH 1));
inspect_car_1208.py (2026-12-08: = inspect_car_1207.py + saves the TRUE state __xt and crash type; 1207 saved only the measured state)
inspect_car_1207.py (2026-12-07): why the anchor-0 car stage loses on held-out figfast, and why DistILC base nets do not move.
Re-flies ladder_eval_runs.py's held-out runs exactly (env of camp_anchor.sh, LADDER_LAPS 2, 4 starts at k/4 of the lap, perturbation
N(0, 0.5) seed 701 per car index, seed 701 + r): for each RUN in argv, its --its, every tier car, plan --plan.
Per run: failed, crash type, lap fraction and plan curvature at the failure, speed / plan speed over the 1 s before it, peak |sideslip|,
fraction of steering commands past the limit (|mu_steer| > 1), throttle command. Saves every trajectory to OUT/<run>_it<k>.npz.
    python inspect_car_1207.py --plan mocap_figfast_b0_free --its 0 8 --out runs/inspect1207 RUN [RUN ...]"""
import argparse, json, os, sys
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D)
for k, v in dict(F1T_MU='0.6', F1T_PLANS=D + '/plans_nom06', F1T_DEV_TIME='1', F1T_SPIN_RHO='3', F1T_MB_SLIDEFIX='1', NUMBA_NUM_THREADS='1',
                 OMP_NUM_THREADS='1', JAX_PLATFORMS='cpu').items():
    os.environ[k] = v
import bank, policy_runtime as pr, real_car as rc, mb_car   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', default='mocap_figfast_b0_free'); ap.add_argument('--its', type=int, nargs='+', default=[0, 8])
    ap.add_argument('--laps', type=float, default=2.0); ap.add_argument('--procs', type=int, default=4); ap.add_argument('--out', required=True)
    ap.add_argument('runs', nargs='+')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    CARS = sorted(k for k in mb_car.REAL_CARS if k[:5] in ('tiera', 'tierb', 'tierc'))
    plan = bank.load_bank([a.plan])[0]; L = float(plan['length'])
    perts = np.random.default_rng(701).normal(size=(len(CARS), 1, 4, 5)) * 0.5
    zp = np.asarray(plan['z']); vplan = np.hypot(zp[:, 2], zp[:, 3]); kap = np.asarray(plan['kappa'])
    summary = {}
    for run in a.runs:
        for k in a.its:
            jobs, meta = [], []
            for ci, c in enumerate(CARS):
                f = f'{run}/its/it{k}_{c}_policy.npz'
                if not os.path.exists(f):
                    continue
                pol = pr.load_policy(f)
                for r in range(4):
                    jobs.append(dict(car_name=c, plan=plan, policy=pol, laps=a.laps, s0=r / 4 * L, pert=perts[ci, 0, r], seed=701 + r)); meta.append((c, r))
            res = rc.run_many(jobs, procs=a.procs)
            rows, T = [], {}
            for (c, r), o in zip(meta, res):
                x, idx, mu = np.asarray(o['x']), np.asarray(o['idx']), np.asarray(o['mu'])
                beta = np.degrees(np.arctan2(x[:, 4], x[:, 3])); v = np.hypot(x[:, 3], x[:, 4])
                n = len(x); w = slice(max(0, n - 40), n)
                rows.append(dict(car=c, start=r, failed=bool(o['failed']), crash=o.get('crash'), laps=float(o['laps']),
                                 s_frac_end=float((idx[-1] % len(zp)) / len(zp)), kappa_end=float(kap[idx[-1] % len(zp)]),
                                 v_over_plan_last1s=float(np.mean(v[w]) / max(np.mean(vplan[idx[w] % len(zp)]), 1e-6)),
                                 v_over_plan=float(np.mean(v) / max(np.mean(vplan[idx % len(zp)]), 1e-6)),
                                 beta_peak=float(np.max(np.abs(beta))), steer_past=float(np.mean(np.abs(mu[:, 0]) > 1.0)),
                                 steer_abs=float(np.mean(np.abs(mu[:, 0]))), thr=float(np.mean(mu[:, 1]))))
                key = f'{c}_r{r}'
                T[key + "__x"] = x[:, :6]; T[key + "__xt"] = np.asarray(o["x_true"])[:, :6]; T[key + "__crash"] = np.array(str(o.get("crash"))); T[key + '__idx'] = idx; T[key + '__mu'] = mu; T[key + '__failed'] = np.array(o['failed'])
            tag = f'{os.path.basename(run.rstrip("/"))}_it{k}'
            np.savez_compressed(os.path.join(a.out, tag + '.npz'), plan_xy=np.asarray(plan['xy']), plan_beta=np.degrees(np.arctan2(zp[:, 3], zp[:, 2])), **T)
            f = [q for q in rows if q['failed']]
            m = lambda key, rr: round(float(np.mean([q[key] for q in rr])), 3) if rr else None
            s = dict(n=len(rows), fails=len(f), fail_cars=sorted({q['car'] for q in f}), fail_s_frac=[round(q['s_frac_end'], 2) for q in f],
                     fail_kappa=[round(q['kappa_end'], 2) for q in f], v_over_plan_all=m('v_over_plan', rows), v_last1s_fail=m('v_over_plan_last1s', f),
                     beta_peak_fail=m('beta_peak', f), beta_peak_ok=m('beta_peak', [q for q in rows if not q['failed']]),
                     steer_past=m('steer_past', rows), steer_abs=m('steer_abs', rows), thr=m('thr', rows))
            summary[tag] = dict(summary=s, runs=rows); print(tag, json.dumps(s), flush=True)
    json.dump(summary, open(os.path.join(a.out, 'inspect_' + os.path.basename(a.runs[0].rstrip('/')) + f'_{a.plan}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
