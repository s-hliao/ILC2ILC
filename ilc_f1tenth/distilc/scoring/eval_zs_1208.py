#!/usr/bin/env python3
"""eval_zs_1208.py (2026-12-08): zero-shot of base networks on the 36 tier cars, FIXED car model (F1T_MB_SLIDEFIX=1), NO run end
(F1T_NO_CRASH=1, F1T_SPIN_RHO=0: no wall / spin / stall stop; user 12-08: walls only exist on the real car).
Protocol as ladder_eval.py --runs: seed 701, 4 starts at the quarter points, perturbation N(0, 0.5) per car index, LAPS laps.
Per run: rms_ey, pace, score_comb = rms_ey / 0.1 + max(0, 1 - pace) / 0.1 (no failure term: no run ends), plus diagnostics measured
on the true state: off_frac (time with |e_y| > 0.5 m), t_beta90 (s with |sideslip| > 90 deg: turned around), stopped (final speed
< 0.3 m/s), max_ey.
    python scoring/eval_zs_1208.py --out runs/zs1208 --laps 2 --plans P [P ...] --nets NAME=PATH [NAME=PATH ...]"""
import argparse, json, os, sys
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, D)   # distilc/
import distilc_paths                             # noqa: E402,F401  (distilc's folders)
for k, v in dict(F1T_MU='0.6', F1T_PLANS=D + '/plans_nom06', F1T_TRACKS=D + '/../tracks/tight',
                 F1T_SAFETY_EY='0.5', F1T_DEV_TIME='1', F1T_SPIN_RHO='0', F1T_NO_CRASH='1', F1T_MB_SLIDEFIX='1',
                 NUMBA_NUM_THREADS='1', OMP_NUM_THREADS='1', JAX_PLATFORMS='cpu').items():
    os.environ[k] = v
import numpy as np  # noqa: E402
import bank, policy_runtime as pr, real_car as rc, mb_car  # noqa: E402



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--laps', type=float, default=2.0)
    ap.add_argument('--plans', nargs='+', required=True); ap.add_argument('--nets', nargs='+', required=True)
    ap.add_argument('--procs', type=int, default=24)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    CARS = sorted(k for k in mb_car.REAL_CARS if k[:5] in ('tiera', 'tierb', 'tierc'))
    plans = {p['name']: p for p in bank.load_bank(a.plans)}
    perts = np.random.default_rng(701).normal(size=(len(CARS), 1, 4, 5)) * 0.5
    for spec in a.nets:
        name, path = spec.split('=', 1)
        out = os.path.join(a.out, name + '.json')
        if os.path.exists(out):
            continue
        pol = pr.load_policy(path)
        jobs, meta = [], []
        for pn, plan in plans.items():
            L = float(plan['length'])
            for ci, c in enumerate(CARS):
                for r in range(4):
                    jobs.append(dict(car_name=c, plan=plan, policy=pol, laps=a.laps, s0=r / 4 * L, pert=perts[ci, 0, r], seed=701 + r))
                    meta.append((pn, c, r))
        res = rc.run_many(jobs, procs=a.procs)
        o = {}
        for (pn, c, r), x in zip(meta, res):
            lm = rc.lap_metrics(x, plans[pn])
            xt, e = np.asarray(x['x_true']), np.asarray(x['err_true'])
            beta = np.degrees(np.arctan2(xt[:, 4], xt[:, 3])); v = np.hypot(xt[:, 3], xt[:, 4])
            q = dict(car=c, start=r, rms_ey=float(lm['rms_ey']), pace=float(lm['pace']),
                     score_comb=float(lm['rms_ey'] / 0.1 + max(0.0, 1 - lm['pace']) / 0.1),
                     off_frac=float(np.mean(np.abs(e[:, 0]) > 0.5)), t_beta90=float(np.sum(np.abs(beta) > 90) * rc.DT),
                     stopped=bool(v[-1] < 0.3), max_ey=float(np.max(np.abs(e[:, 0]))), laps=float(x['laps']), failed=bool(x['failed']))
            o.setdefault(pn, []).append(q)
        summ = {pn: dict(score_comb_mean=float(np.mean([q['score_comb'] for q in v])),
                         score_comb_median=float(np.median([q['score_comb'] for q in v])),
                         rms_ey_median=float(np.median([q['rms_ey'] for q in v])), pace_median=float(np.median([q['pace'] for q in v])),
                         n_off=int(sum(q['off_frac'] > 0 for q in v)), n_turned=int(sum(q['t_beta90'] > 0.25 for q in v)),
                         n_stopped=int(sum(q['stopped'] for q in v)), n=len(v)) for pn, v in o.items()}
        json.dump(dict(net=name, path=path, laps=a.laps, summary=summ, runs=o), open(out, 'w'), indent=1)
        print(name, json.dumps({pn: {k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()} for pn, s in summ.items()}), flush=True)


if __name__ == '__main__':
    main()
