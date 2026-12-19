"""fig1_eval.py [--practised] OUT.json POLICY [POLICY ...] [--no-end PLAN [PLAN ...]]:
each policy file scored zero-shot (2026-11-06, paper/FIGURE_PLAN_1106.md figure 1), as
ladder_eval.py scores the main tables (4 starts at k/4 of the lap, perturbation N(0, 0.5) from seed 701, sensing noise; score max(rms
e_y / 0.1, (1 - pace) / 0.1), a spin-out = 5; F1T_DEV_TIME=1; set F1T_SPIN_RHO=3 for the yaw-rate spin rule), on the figure's panels:
  A / B / C   mb_car.py's pre-registered coverage tiers (2026-10-29; 12 cars each), the held-out peanut at the plan speed
  plastic     the 12 plastic cars of the main tables, held-out peanut _a33
  rubber      the 2 rubber cars, held-out peanut _x120
--practised (2026-11-08, the practice-only protocol; was fig1_eval_prac.py): the plans the networks practised, as figure 2's panels:
square2fast for A / B / C, square2fast _a45 for plastic, fig8R100 _x120 for rubber. Use a separate OUT.json: the two are not told apart.
FIG1_LAPS (default 5) laps per run, F1T_PROCS workers. Existing entries in OUT.json are kept (resumable).
-> OUT.json {policy path: {panel: {car: {score, rms_ey, pace, fail}}}}, each the mean over the 4 runs.

--no-end PLAN [PLAN ...] (2026-12-08, was eval_zs_1208.py; give it last): instead of the panels, the 36 tier cars on each PLAN with NO run
end (no wall, spin or stall stop) and the simulator fix for sliding backwards (F1T_MB_SLIDEFIX=1), 2 laps unless FIG1_LAPS says otherwise.
No failure term: score_comb = rms_ey / 0.1 + max(0, 1 - pace) / 0.1. Every run is kept, with diagnostics of the true state: off_frac (time
with |e_y| > 0.5 m), t_beta90 (s with |sideslip| > 90 deg: turned around), stopped (final speed < 0.3 m/s), max_ey.
-> OUT.json {policy path: {laps, summary: {plan: ...}, runs: {plan: [...]}}}. Use a separate OUT.json for this, too."""
import argparse
import json
import os
import sys

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--practised', action='store_true')
ap.add_argument('--no-end', nargs='+', default=None, metavar='PLAN')
ap.add_argument('out', metavar='OUT.json')
ap.add_argument('policies', nargs='+', metavar='POLICY')
A = ap.parse_args()

D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # distilc/
os.environ['F1T_DEV_TIME'] = '1'
for k, v in dict(F1T_MU='0.6', F1T_PLANS=D + '/plans_nom06', F1T_TRACKS=D + '/../tracks/tight',
                 F1T_SAFETY_EY='0.5', NUMBA_NUM_THREADS='1', OMP_NUM_THREADS='1', JAX_PLATFORMS='cpu').items():
    os.environ[k] = v
if A.no_end:
    os.environ.update(F1T_SPIN_RHO='0', F1T_NO_CRASH='1', F1T_MB_SLIDEFIX='1')
sys.path.insert(0, D)
import distilc_paths                             # noqa: E402,F401  (distilc's folders)
import numpy as np  # noqa: E402

import bank  # noqa: E402
import mb_car  # noqa: E402
import policy_runtime as pr  # noqa: E402
import real_car as rc  # noqa: E402

SEED = 701
LAPS = float(os.environ.get('FIG1_LAPS', '2' if A.no_end else '5'))
TIER = {t: sorted(k for k in mb_car.REAL_CARS if k.startswith(f'tier{t.lower()}_')) for t in 'ABC'}
TIER_PLAN, PLASTIC_PLAN, RUBBER_PLAN = (
    ('mocap_square2fast_b0_free', 'mocap_square2fast_b0_free_a45', 'mocap_fig8R100_b0_free_x120') if A.practised else
    ('mocap_peanutM_b0_free', 'mocap_peanutM_b0_free_a33', 'mocap_peanutM_b0_free_x120'))
PANELS = {**{t: (cs, TIER_PLAN) for t, cs in TIER.items()},
          'plastic': (list(mb_car.PLASTIC_N04), PLASTIC_PLAN),
          'rubber': (list(mb_car.RUBBER_N06), RUBBER_PLAN)}
if A.no_end:
    PANELS = {pn: (TIER['A'] + TIER['B'] + TIER['C'], pn) for pn in A.no_end}


def no_end_summary(runs, plans):
    """--no-end: runs = [((panel, plan name, car), run)] -> {laps, summary, runs}."""
    o = {}
    for i, ((_, pn, c), x) in enumerate(runs):
        lm = rc.lap_metrics(x, plans[pn])
        xt, e = np.asarray(x['x_true']), np.asarray(x['err_true'])
        beta, v = np.degrees(np.arctan2(xt[:, 4], xt[:, 3])), np.hypot(xt[:, 3], xt[:, 4])
        o.setdefault(pn, []).append(dict(
            car=c, start=i % 4, rms_ey=float(lm['rms_ey']), pace=float(lm['pace']),
            score_comb=float(lm['rms_ey'] / 0.1 + max(0.0, 1 - lm['pace']) / 0.1),
            off_frac=float(np.mean(np.abs(e[:, 0]) > 0.5)), t_beta90=float(np.sum(np.abs(beta) > 90) * rc.DT),
            stopped=bool(v[-1] < 0.3), max_ey=float(np.max(np.abs(e[:, 0]))), laps=float(x['laps']), failed=bool(x['failed'])))

    def col(q, k):
        return [r[k] for r in q]
    summary = {pn: dict(score_comb_mean=float(np.mean(col(q, 'score_comb'))), score_comb_median=float(np.median(col(q, 'score_comb'))),
                        rms_ey_median=float(np.median(col(q, 'rms_ey'))), pace_median=float(np.median(col(q, 'pace'))),
                        n_off=sum(x > 0 for x in col(q, 'off_frac')), n_turned=sum(x > 0.25 for x in col(q, 't_beta90')),
                        n_stopped=sum(col(q, 'stopped')), n=len(q)) for pn, q in o.items()}
    return dict(laps=LAPS, summary=summary, runs=o)


def save(res, out):
    json.dump(res, open(out + '.tmp', 'w'))
    os.replace(out + '.tmp', out)


def main():
    out = A.out
    res = json.load(open(out)) if os.path.exists(out) else {}
    plans = {p['name']: p for p in bank.load_bank(sorted({pn for _, pn in PANELS.values()}))}
    for f in A.policies:
        if f in res:
            continue
        pol = pr.load_policy(f)
        jobs, meta = [], []
        for panel, (cars, pn) in PANELS.items():
            L = float(plans[pn]['length'])
            perts = np.random.default_rng(SEED).normal(size=(len(cars), 1, 4, 5)) * 0.5
            for ci, c in enumerate(cars):
                for r in range(4):
                    jobs.append(dict(car_name=c, plan=plans[pn], policy=pol, laps=LAPS, s0=r / 4 * L, pert=perts[ci, 0, r], seed=SEED + r))
                    meta.append((panel, pn, c))
        rs = rc.run_many(jobs, procs=int(os.environ.get('F1T_PROCS', '8')))
        if A.no_end:
            res[f] = no_end_summary(list(zip(meta, rs)), plans)
            save(res, out)
            print(f, json.dumps(res[f]['summary']), flush=True)
            continue
        o = {}
        for (panel, pn, c), r in zip(meta, rs):
            lm = rc.lap_metrics(r, plans[pn])
            v = 5.0 if lm.get('failed') else max(lm['rms_ey'] / 0.1, (1 - lm['pace']) / 0.1)
            o.setdefault(panel, {}).setdefault(c, []).append(dict(score=v, rms_ey=lm.get('rms_ey', np.nan), pace=lm.get('pace', np.nan),
                                                                  fail=float(lm.get('failed', True))))
        res[f] = {p: {c: {q: float(np.nanmean([x[q] for x in v])) for q in v[0]} for c, v in cs.items()} for p, cs in o.items()}
        save(res, out)
        print(f, {p: round(float(np.mean([v['score'] for v in cs.values()])), 3) for p, cs in res[f].items()}, flush=True)


if __name__ == '__main__':
    main()
