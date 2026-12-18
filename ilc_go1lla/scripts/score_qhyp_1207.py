"""score_qhyp_1207.py DIR [DIR ...] (2026-12-07): quad hypothesis runs (quad_hyp_jobs_1207.sh), zero-shot vs staged (it 4, 40 walks) on 48
held-out bearings per seed: <run>.reeval_d{1.0,1.5,2.0}.json (H1 practised distance, H2 outside) and <run>.push05.json (H2 0.5 m/s shove at 1 s).
Per (net, case, step): falls, arrived, median time-to-goal over arrivals, mean progress error (rms_progress, m; for a fall up to the fall),
pooled over seeds; Wilcoxon on per-walk progress error (paired by seed x bearing) + McNemar-style counts on falls."""
import glob, json, os, re, sys, collections
import numpy as np
from scipy.stats import wilcoxon
R = collections.defaultdict(lambda: collections.defaultdict(list))
for D in sys.argv[1:]:
    for f in glob.glob(os.path.join(D, '*_b[01]_s[0-9].*.json')):
        m = re.match(r'(.+)_b([01])_s(\d)\.(reeval_d([\d.]+)|push05)\.json$', os.path.basename(f))
        if not m or 'kdrift' in f:
            continue
        key = (m.group(1), m.group(2), 'push' if m.group(4) == 'push05' else 'd' + m.group(5))
        d = json.load(open(f)); pol = d['policies']; st = [k for k in pol if k != 'zero_shot'][0]
        R[key]['seeds'].append(m.group(3))
        R[key]['zs'] += pol['zero_shot']; R[key]['st'] += pol[st]


def summ(w):
    pe = np.array([x['rms_progress'] for x in w]); tg = [x['t_goal'] for x in w if x['t_goal'] is not None]
    return sum(x['fell'] for x in w), len(tg), float(np.median(tg)) if tg else float('nan'), float(pe.mean())


print(f"{'net_case':12s} b  test  seeds  n  | falls zs->st | arrived zs->st | med t_goal zs->st | progress err zs->st (change) p")
for key in sorted(R, key=lambda k: (k[0].split('_')[1], k[0], k[1], k[2])):
    z, s = R[key]['zs'], R[key]['st']
    fz, az, tz, pz = summ(z); fs, as_, ts, ps = summ(s)
    a, b = np.array([x['rms_progress'] for x in z]), np.array([x['rms_progress'] for x in s])
    p = wilcoxon(a, b).pvalue if np.any(a != b) else 1.0
    print(f"{key[0]:12s} {key[1]}  {key[2]:5s} {len(R[key]['seeds'])}  {len(z):3d} | {fz:3d} -> {fs:3d}   | {az:3d} -> {as_:3d}     | {tz:.2f} -> {ts:.2f}      "
          f"| {pz:.3f} -> {ps:.3f} ({100 * (ps - pz) / pz:+.0f} %) p={p:.1e}")
