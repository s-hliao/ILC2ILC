"""ladder_eval.py [--runs] [--launch] DIR [DIR ...]: stage runs scored on the simulated "real" cars, as the paper's tables. Each network
DIR/its/it<K>_<CAR>_policy.npz is driven 4 times per plan (starts at k/4 of the lap, perturbation N(0, 0.5) from seed 701, sensing noise).
Score: max(rms e_y / 0.1, (1 - pace) / 0.1), a spin-out / stall = 5. Leaving the 0.5 m envelope is timed (dev_time s, dev_frac), not
stopped. Always mu 0.6, plans_nom06 and tracks/tight, whatever the caller's environment says.

  --runs    also keep every run ('runs') and the combined score ('score_comb': rms e_y / 0.1 + max(0, 1 - pace) / 0.1). The car campaign.
  --launch  start as the stage trials and the hardware do: a rolling launch from 0.6 m/s, the network from 1.0 m/s, scored from 0.5 m/s
            measured. Without it the car is dropped at plan speed, which no real flight does: on fig8R100 that start (3.63 m/s on a
            curvature reversal) spins every mu <= 0.4 plastic car. Adds the sideslip in corners (|r| > 0.5, v > 1): its median sb_p50
            (deg; < 0 = rear out) and the shares below -3 and -10 deg (rear3, rear10).

Environment: LADDER_PLANS (space-separated, required), LADDER_LAPS (1), LADDER_ITS ("0 3": 0 = zero-shot), LADDER_CARS (| separated; the
two rubber cars), LADDER_OUT (ladder_eval.json, with --launch ladder_launch.json), F1T_PROCS (8), F1T_SPIN_RHO (with --launch 3).
-> DIR/$LADDER_OUT {plan: {it: {car: {score, rms_ey, pace, dev_time, dev_frac, fail, ...}}}}, means of the 4 runs; skipped if present.
(2026-12-18: one file from ladder_eval.py, ladder_eval_runs.py = --runs, ladder_eval_launch.py = --launch.)"""
import argparse
import json
import os
import sys

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--runs', action='store_true')
ap.add_argument('--launch', action='store_true')
ap.add_argument('dirs', nargs='+', metavar='DIR')
A = ap.parse_args()

D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # distilc/: this copy's own simulator
os.environ['F1T_DEV_TIME'] = '1'
if A.launch:
    os.environ.setdefault('F1T_SPIN_RHO', '3')   # the stages' spin rule
for k, v in dict(F1T_MU='0.6', F1T_PLANS=D + '/plans_nom06', F1T_TRACKS=D + '/../tracks/tight',
                 F1T_SAFETY_EY='0.5', NUMBA_NUM_THREADS='1', OMP_NUM_THREADS='1', JAX_PLATFORMS='cpu').items():
    os.environ[k] = v                            # set before the imports below, which read it
sys.path.insert(0, D)
import distilc_paths                             # noqa: E402,F401  (distilc's folders)
import numpy as np  # noqa: E402

import bank  # noqa: E402
import policy_runtime as pr  # noqa: E402
import real_car as rc  # noqa: E402

CARS = os.environ.get('LADDER_CARS', 'ax:mu=1.667|ax:mu=1.833,mass=1.1').split('|')
PL = {p: float(os.environ.get('LADDER_LAPS', '1')) for p in os.environ['LADDER_PLANS'].split()}
ITS = [int(x) for x in os.environ.get('LADDER_ITS', '0 3').split()]
OUT = os.environ.get('LADDER_OUT', 'ladder_launch.json' if A.launch else 'ladder_eval.json')
SEED = 701
LAUNCH = dict(v0=0.6, v_hand=1.0, current=8.0)
PER_STEP = ('x', 'x_true', 'obs', 'obs_true', 'mu', 'a', 'err', 'err_true', 'idx', 'applied')


def trim(r, skip=0.5):
    """--launch, as hw_stage.run_jobs + launch_cut with --skip-below 0.5: the network's part from the hand-over, then from the first
    sample whose MEASURED speed exceeds skip."""
    h = max(int(r.get('handover', 0)), 0)
    r = dict(r)
    for n in PER_STEP:
        if n in r:
            r[n] = np.asarray(r[n])[h:]
    xm = np.asarray(r['x'])
    ok = np.nonzero(xm[:, 3] > skip)[0] if len(xm) else []
    t0 = int(ok[0]) if len(ok) else 0
    for n in PER_STEP:
        if n in r:
            r[n] = r[n][t0:]
    return r


def slip(r):
    """Signed sideslip beta * sign(r) in corners (deg)."""
    none = dict(sb_p50=np.nan, rear3=np.nan, rear10=np.nan)
    x = np.asarray(r['x_true'])
    if len(x) < 2:
        return none
    v = np.hypot(x[:, 3], x[:, 4])
    m = (v > 1.0) & (np.abs(x[:, 5]) > 0.5)
    if not m.any():
        return none
    b = np.degrees(np.arctan2(x[:, 4], np.maximum(x[:, 3], 0.05))) * np.sign(x[:, 5])
    return dict(sb_p50=float(np.median(b[m])), rear3=float(np.mean(b[m] < -3)), rear10=float(np.mean(b[m] < -10)))


def score(r, plan):
    """One run's record."""
    if A.launch:
        r = trim(r)
    lm = rc.lap_metrics(r, plan)
    q = dict(score=5.0 if lm.get('failed') else max(lm['rms_ey'] / 0.1, (1 - lm['pace']) / 0.1),
             rms_ey=lm.get('rms_ey', np.nan), pace=lm.get('pace', np.nan), dev_time=lm.get('dev_time', 0.0),
             dev_frac=lm.get('dev_frac', 0.0), fail=float(lm.get('failed', True)))
    if A.launch:
        q.update(slip(r))
    if A.runs:
        q['score_comb'] = 5.0 if q['fail'] else q['rms_ey'] / 0.1 + max(0.0, 1 - q['pace']) / 0.1
    return q


def mean(v):
    m = {q: float(np.nanmean([x[q] for x in v])) for q in v[0]}
    return dict(m, runs=v) if A.runs else m


def main():
    plans = {p['name']: p for p in bank.load_bank(list(PL))}
    perts = np.random.default_rng(SEED).normal(size=(len(CARS), 1, 4, 5)) * 0.5
    start = dict(launch=LAUNCH) if A.launch else {}
    for d in A.dirs:
        out = os.path.join(d, OUT)
        if os.path.exists(out):
            continue
        jobs, meta = [], []
        for k in ITS:
            for ci, c in enumerate(CARS):
                f = f'{d}/its/it{k}_{c}_policy.npz'
                if not os.path.exists(f):
                    continue
                pol = pr.load_policy(f)
                for pn, laps in PL.items():
                    L = float(plans[pn]['length'])
                    for r in range(4):
                        jobs.append(dict(car_name=c, plan=plans[pn], policy=pol, laps=laps, s0=r / 4 * L, pert=perts[ci, 0, r],
                                         seed=SEED + r, **start))
                        meta.append((pn, k, c))
        res = rc.run_many(jobs, procs=int(os.environ.get('F1T_PROCS', '8')))
        o = {}
        for (pn, k, c), r in zip(meta, res):
            o.setdefault(pn, {}).setdefault(str(k), {}).setdefault(c, []).append(score(r, plans[pn]))
        o = {pn: {k: {c: mean(v) for c, v in kk.items()} for k, kk in ks.items()} for pn, ks in o.items()}
        json.dump(o, open(out, 'w'), indent=1)
        print(d, 'done', flush=True)


if __name__ == '__main__':
    main()
