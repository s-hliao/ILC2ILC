"""(2026-11-26) Paired summary of reeval_goalwalk.py outputs: each run's final policy vs the base network (zero-shot) on the SAME
held-out goals. Per metric: zero-shot mean, final mean, paired difference (final - zs) with a 95% bootstrap CI over goals
(walks where either policy fell are excluded from the continuous metrics; falls are counted separately).
    python scripts/summarize_reeval.py runs/gstage/reeval_A3_time.json ...
"""
import json, sys
import numpy as np
from math import comb


def mcnemar_p(b, c):
    """exact two-sided McNemar: b = walks only zero-shot fell on, c = walks only the final policy fell on"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)

MET = ['rms_time', 'rms_progress', 't_goal', 'path_cm']


def ci(d, rng, B=10000):
    if len(d) < 2:
        return (np.nan, np.nan)
    bs = rng.choice(d, (B, len(d))).mean(1)
    return tuple(np.percentile(bs, [2.5, 97.5]))


rng = np.random.default_rng(0)
print(f"{'run':<22}{'falls zs->fin':>14}{'arr zs->fin':>13}  " + '  '.join(f'{m + " zs->fin [95% CI of diff]":>40}' for m in MET))
for f in sys.argv[1:]:
    R = json.load(open(f))
    zs = R['policies']['zero_shot']
    for name, fin in R['policies'].items():
        if name == 'zero_shot':
            continue
        n = len(zs)
        fz, ff = sum(w['fell'] for w in zs), sum(w['fell'] for w in fin)
        az = sum(w['t_goal'] is not None for w in zs); af = sum(w['t_goal'] is not None for w in fin)
        b = sum(z['fell'] and not q['fell'] for z, q in zip(zs, fin)); c = sum(q['fell'] and not z['fell'] for z, q in zip(zs, fin))
        cols = [f'McNemar fixed {b} new {c} p={mcnemar_p(b, c):.2g}']
        for m in MET:
            pairs = [(z[m], q[m]) for z, q in zip(zs, fin) if z[m] is not None and q[m] is not None and not z['fell'] and not q['fell']]
            if not pairs:
                cols.append(f"{'n/a':>40}"); continue
            z, q = np.array(pairs).T
            lo, hi = ci(q - z, rng)
            cols.append(f"{z.mean():8.3f} -> {q.mean():6.3f} [{lo:+.3f},{hi:+.3f}] n={len(z):<3d}")
        print(f"{name:<22}{f'{fz}->{ff}/{n}':>14}{f'{az}->{af}':>13}  " + '  '.join(cols))
