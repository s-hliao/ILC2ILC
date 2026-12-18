"""quad_fall_tests_1207.py (2026-12-07): two tests of why the stage makes the NOMINAL walker fall more on foam (cheap DR ck026 never falls).
A (balance feedback): the network's slope w.r.t. roll rate (obs 3, gyro x) and roll tilt (obs 7, gravity y) -- the roll feedback -- and the
  pitch pair (obs 4, 6) as a control, at the zero-shot walks' visited states (16 bearings, up to any fall, after 0.5 s), for the base
  network and each policy_it{k}: mean |d a / d obs_j| over the 12 motors, ratio to the base.
B (margin): the base network zero-shot with an added SMOOTH random action change du (Gaussian, 0.3 s correlation), per motor RMS equal to the
  measured RMS of pi_it0 - pi_base at those states, 3 noise seeds x 48 bearings; falls vs the clean zero-shot and vs pi_it0.
  If random changes of the same size cause as many new falls, the walker has no margin and the stage is not specifically destabilizing.
    python scripts/quad_fall_tests_1207.py --params P --case C --run RUN --out JSON"""
import argparse, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ilc_go1lla import srb as S, goalstage as GS              # noqa: E402
import jax, jax.numpy as jnp                                   # noqa: E402
from zeroshot_cases import parse_case                         # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument('--params', required=True); ap.add_argument('--case', required=True); ap.add_argument('--run', required=True)
ap.add_argument('--its', type=int, nargs='+', default=[0, 1, 2, 4]); ap.add_argument('--out', required=True)
a = ap.parse_args()
W = GS.GoalSimWalker(a.params, 'vel2', **parse_case(a.case)); KIN = S.LegKin(W.env.mj_model)
norm0, pol0 = W.params[0], W.params[1]; net = W.net
pi = lambda pol, o: jnp.tanh(jnp.split(net.policy_network.apply(norm0, pol, {'state': o}), 2, axis=-1)[0])
Jf = jax.jit(jax.vmap(jax.jacfwd(pi, argnums=1), in_axes=(None, 0))); pif = jax.jit(jax.vmap(pi, in_axes=(None, 0)))
pols = {'base': pol0}
for k in a.its:
    pols[f'it{k}'] = pickle.load(open(os.path.join(a.run, f'policy_it{k}.pkl'), 'rb'))['pol']


def bearings(nb):
    st = 360.0 / nb
    return [np.array([np.cos(np.radians(b)), np.sin(np.radians(b))], np.float32) for b in [-180 + st / 2 + i * st for i in range(nb)]]


def setp(pol):
    W.params = (norm0, pol) + tuple(W.params[2:]); W._roll = jax.jit(W._rollout, static_argnames=('n',))


setp(pol0); O = []
for g in bearings(16):
    o = W.rollout(g, GS.walk_steps(g, 10)); kf = S.fall_index_feet(o, KIN)
    O.append(o['obs_state'][25:(kf if kf is not None else len(o['obs_state']))])
O = jnp.asarray(np.concatenate(O))
res = dict(args=vars(a), feedback={}, margin={})
J0 = np.asarray(Jf(pol0, O))
cols = dict(roll_rate=3, roll_tilt=7, pitch_rate=4, pitch_tilt=6)
for name, pol in pols.items():
    J = np.asarray(Jf(pol, O))
    res['feedback'][name] = {c: float(np.mean(np.abs(J[:, :, j]))) for c, j in cols.items()}
    res['feedback'][name].update({c + '_ratio': float(np.mean(np.abs(J[:, :, j])) / np.mean(np.abs(J0[:, :, j]))) for c, j in cols.items()})
    res['feedback'][name]['rel_dJ_all'] = float(np.median(np.linalg.norm(J - J0, axis=(1, 2)) / np.linalg.norm(J0, axis=(1, 2))))
    print('feedback', name, json.dumps({k: round(v, 4) for k, v in res['feedback'][name].items()}), flush=True)
sig = np.sqrt(np.mean((np.asarray(pif(pols['it0'], O)) - np.asarray(pif(pol0, O))) ** 2, 0))   # per-motor RMS of the it0 change
res['sigma_it0'] = sig.tolist(); print('sigma per motor', np.round(sig, 3).tolist(), flush=True)


def falls(pol, noise_seed=None):
    setp(pol); f = 0
    for i, g in enumerate(bearings(48)):
        n = GS.walk_steps(g, 10); du = None
        if noise_seed is not None:
            r = np.random.default_rng(1000 * noise_seed + i); e = r.standard_normal((n + 60, 12))
            ker = np.exp(-0.5 * (np.arange(-45, 46) * 0.02 / 0.3) ** 2); ker /= np.sqrt(np.sum(ker ** 2))
            sm = np.stack([np.convolve(e[:, j], ker, 'same') for j in range(12)], 1)[30:30 + n]
            du = sm / sm.std(0) * sig
        o = W.rollout(g, n, du=du); f += S.fall_index_feet(o, KIN) is not None
    return f


res['margin']['base_clean'] = falls(pol0); res['margin']['it0'] = falls(pols['it0'])
res['margin']['base_plus_random'] = [falls(pol0, s) for s in range(3)]
print('margin', json.dumps(res['margin']), flush=True)
json.dump(res, open(a.out, 'w'), indent=1)
