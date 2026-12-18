"""The plan bank: drift / grip plans per track and target sideslip (trajopt_drift.py outputs in plans/), each with
its periodic LQR gains (plan_lqr.py), cached in plans/<name>_K.npy.

    python planning/bank.py      computes the missing gains of every plan in $F1T_PLANS (the car's computer needs them: it has no casadi)
Saved gains are never recomputed: plans_mu02_tight's are for the 4.6 kg car (car_model is 3.74 kg since 2026-10-30)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # distilc/
sys.path.insert(0, HERE)
import distilc_paths                             # noqa: E402,F401  (distilc's folders)
import car_model as cm                           # noqa: E402

PLAN_DIR = os.environ.get('F1T_PLANS') or os.path.join(HERE, 'plans')
TRACKS = ['mocap_square2fast', 'mocap_figfast']


def load_plan(name):
    d = dict(np.load(os.path.join(PLAN_DIR, f'{name}.npz'), allow_pickle=True))
    kf = os.path.join(PLAN_DIR, f'{name}_K.npy')
    if os.path.exists(kf):
        K = np.load(kf)
    else:                                         # casadi only here: the car's computer runs from the cached gains
        import plan_lqr
        K, _, _, info = plan_lqr.lqr_gains(d, dict(cm.NOMINAL))
        tmp = f'{kf}.{os.getpid()}.tmp'            # written whole, then renamed: parallel jobs may load the same new plan
        with open(tmp, 'wb') as f:
            np.save(f, K)
        os.replace(tmp, kf)
    N = int(d['N'])                               # plan_lqr.dense_gains: K on the fine s-grid (interval-wise constant)
    d['K'] = K[np.minimum((d['s'] / (float(d['length']) / N)).astype(int), N - 1)]
    d['name'] = name
    return d


def load_bank(names):
    return [load_plan(n) for n in names]


if __name__ == '__main__':
    for f in sorted(os.listdir(PLAN_DIR)):
        if f.endswith('.npz') and not os.path.exists(os.path.join(PLAN_DIR, f[:-4] + '_K.npy')):
            load_plan(f[:-4])
            print('gains', f[:-4], flush=True)
