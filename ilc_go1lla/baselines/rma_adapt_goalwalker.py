"""(2026-11-26) RMA PHASE 2 for the goal walker: the adaptation module phi(history) -> z_hat for the teacher trained by
train_goalwalker_rma.py (same env, same DR axes: the env and randomizer are built by executing that script's own head, so they are
identical). Recipe as the car's RMA (ilc_f1tenth ppo_dr.py --mode rma --p2-onpolicy 1 --p2-am 10):
  history = the last H policy steps of (obs['state'] without z, previous action), zero-padded at episode start;
  loss    = |phi(h) - z|^2 + AM * |pi(s, phi(h)) - pi(s, z)|^2   (action matching through the frozen teacher);
  data    = round 0 rolled out by the teacher with the true z, rounds 1..R by the STUDENT (z_hat), aggregated (DAgger).
Deployed policy: pi(s, phi(h)) (stage_goalwalk.py --rma-adapt).
    python baselines/rma_adapt_goalwalker.py --teacher runs/goalwalk/rmaT_A3 --axes playground,foam,motors --out runs/goalwalk/rmaT_A3/adapt.pkl
"""
import argparse
import functools
import json
import os
import pickle
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument('--teacher', required=True, help='the teacher run dir (params.pkl)')
ap.add_argument('--axes', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--hist', type=int, default=25, help='history length in policy steps (25 = 0.5 s)')
ap.add_argument('--envs', type=int, default=1024)
ap.add_argument('--steps', type=int, default=500, help='policy steps per rollout round')
ap.add_argument('--keep', type=int, default=10, help='keep every k-th step of a rollout as a training sample')
ap.add_argument('--rounds', type=int, default=5, help='round 0 = teacher, then student (on-policy) rounds')
ap.add_argument('--epochs', type=int, default=4)
ap.add_argument('--am', type=float, default=10.0)
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
_argv = sys.argv
sys.argv = ['train_goalwalker_rma.py', '--axes', a.axes, '--out', '/tmp/_rma_head_unused']
_src = open(os.path.join(HERE, 'train_goalwalker_rma.py')).read()
_g = {'__name__': 'rma_head', '__file__': os.path.join(HERE, 'train_goalwalker_rma.py')}
exec(compile(_src[:_src.index('pp = locomotion_params.brax_ppo_config(NAME)')], 'train_goalwalker_rma_head', 'exec'), _g)
sys.argv = _argv

import jax                                                          # noqa: E402
import jax.numpy as jnp                                             # noqa: E402
import numpy as np                                                  # noqa: E402
import optax                                                        # noqa: E402
from brax.io import model                                           # noqa: E402
from brax.training.acme import running_statistics                   # noqa: E402
from brax.training.agents.ppo import networks as ppo_networks       # noqa: E402
from mujoco_playground import wrapper                               # noqa: E402
from mujoco_playground.config import locomotion_params              # noqa: E402

env, rand, NZ, NAME = _g['env'], _g['rand'], _g['NZ'], _g['NAME']
NS = env.observation_size['state'][0] - NZ                          # 48
NA = env.action_size
params = model.load_params(os.path.join(a.teacher, 'params.pkl'))
nf = locomotion_params.brax_ppo_config(NAME).network_factory
net = ppo_networks.make_ppo_networks(env.observation_size, NA, preprocess_observations_fn=running_statistics.normalize, **nf)


def pi(obs_state_full, priv):
    """deterministic teacher action for state rows (B, NS + NZ)"""
    logits = net.policy_network.apply(params[0], params[1], dict(state=obs_state_full, privileged_state=priv))
    return jnp.tanh(jnp.split(logits, 2, axis=-1)[0])


def mlp_init(key, sizes):
    ks = jax.random.split(key, len(sizes) - 1)
    return [(jax.random.normal(k, (i, o)) * jnp.sqrt(2.0 / i), jnp.zeros(o)) for k, i, o in zip(ks, sizes[:-1], sizes[1:])]


def mlp(p, x):
    for W, b in p[:-1]:
        x = jax.nn.elu(x @ W + b)
    W, b = p[-1]
    return x @ W + b


D_IN = a.hist * (NS + NA)
key = jax.random.PRNGKey(a.seed)
phi = mlp_init(key, [D_IN, 256, 128, NZ])
# input normalization of the history (fixed from round 0's data)
h_mean, h_std = jnp.zeros(D_IN), jnp.ones(D_IN)
opt = optax.adam(a.lr)
ost = opt.init(phi)

wenv = wrapper.wrap_for_brax_training(env, episode_length=1000, action_repeat=1,
                                      randomization_fn=functools.partial(rand, rng=jax.random.split(jax.random.PRNGKey(a.seed + 7), a.envs)))


def rollout(phi, h_mean, h_std, key, student):
    st = wenv.reset(jax.random.split(key, a.envs))
    hist0 = jnp.zeros((a.envs, a.hist, NS + NA))

    def body(carry, k):
        st, hist, a_prev = carry
        s_full = st.obs['state']
        s, z = s_full[:, :NS], s_full[:, NS:]
        hist = jnp.concatenate([hist[:, 1:], jnp.concatenate([s, a_prev], 1)[:, None]], 1)
        hflat = hist.reshape(a.envs, -1)
        zh = mlp(phi, (hflat - h_mean) / h_std)
        z_in = jnp.where(student, zh, z)
        act = pi(jnp.concatenate([s, z_in], 1), st.obs['privileged_state'])
        st2 = wenv.step(st, act)
        done = st2.done[:, None, None] > 0
        hist = jnp.where(done, 0.0, hist)
        a_next = jnp.where(st2.done[:, None] > 0, 0.0, act)
        keep = (k % a.keep) == 0
        return (st2, hist, a_next), (hflat, s, z, st.obs['privileged_state'], keep, jnp.sum(st2.done))

    (_, _, _), (H, S, Z, P, K, dn) = jax.lax.scan(body, (st, hist0, jnp.zeros((a.envs, NA))), jnp.arange(a.steps))
    return H, S, Z, P, K, dn


roll = jax.jit(rollout, static_argnames=('student',))


def loss_fn(phi, h, s, z, pr, h_mean, h_std):
    zh = mlp(phi, (h - h_mean) / h_std)
    lz = jnp.mean((zh - z) ** 2)
    la = jnp.mean((pi(jnp.concatenate([s, zh], 1), pr) - pi(jnp.concatenate([s, z], 1), pr)) ** 2)
    return lz + a.am * la, (lz, la)


@jax.jit
def train_step(phi, ost, h, s, z, pr, h_mean, h_std):
    (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(phi, h, s, z, pr, h_mean, h_std)
    up, ost = opt.update(g, ost, phi)
    return optax.apply_updates(phi, up), ost, l, aux


data = None
log = []
t0 = time.time()
for r in range(a.rounds):
    key, kr = jax.random.split(key)
    H, S, Z, P, K, dn = roll(phi, h_mean, h_std, kr, student=r > 0)
    K = np.asarray(K)
    take = lambda X: np.asarray(X)[K].reshape(-1, X.shape[-1])
    new = dict(h=take(H), s=take(S), z=take(Z), p=take(P))
    if r == 0:
        h_mean = jnp.asarray(new['h'].mean(0))
        h_std = jnp.asarray(new['h'].std(0) + 1e-3)
    # evaluation of the current phi on the NEW data (before training on it): how well it estimates z on its own rollouts
    zh = np.asarray(mlp(phi, (jnp.asarray(new['h'][:20000]) - h_mean) / h_std))
    z_err = float(np.sqrt(np.mean((zh - new['z'][:20000]) ** 2)))
    data = new if data is None else {k: np.concatenate([data[k], new[k]]) for k in data}
    n = len(data['h'])
    rs = np.random.default_rng(a.seed + r)
    for ep in range(a.epochs):
        idx = rs.permutation(n)
        for i in range(0, n - 4095, 4096):
            b = idx[i:i + 4096]
            phi, ost, l, (lz, la) = train_step(phi, ost, *(jnp.asarray(data[k][b]) for k in ('h', 's', 'z', 'p')), h_mean, h_std)
    row = dict(round=r, student=r > 0, samples=n, z_rms_before=z_err, loss=float(l), lz=float(lz), la=float(la),
               episodes_done=int(np.asarray(dn).sum()), wall_s=time.time() - t0)
    log.append(row)
    print(json.dumps(row), flush=True)

# per-parameter estimation error on a final student rollout (held out)
key, kr = jax.random.split(key)
H, S, Z, P, K, dn = roll(phi, h_mean, h_std, kr, student=True)
K = np.asarray(K)
hh, zz = np.asarray(H)[K].reshape(-1, D_IN), np.asarray(Z)[K].reshape(-1, NZ)
zh = np.asarray(mlp(phi, (jnp.asarray(hh[:50000]) - h_mean) / h_std))
names = ['fric', 'mass', 'cx', 'cy', 'cz', 'floss', 'arm', 'kp', 'kd', 'tq', 'tc', 'dr', 'width']
per = {nm: dict(rms=float(np.sqrt(np.mean((zh[:, i] - zz[:50000, i]) ** 2))), z_std=float(zz[:50000, i].std()))
       for i, nm in enumerate(names)}
print(json.dumps(dict(final_per_param=per)), flush=True)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
pickle.dump(dict(phi=[(np.asarray(W), np.asarray(b)) for W, b in phi], h_mean=np.asarray(h_mean), h_std=np.asarray(h_std),
                 hist=a.hist, ns=NS, na=NA, nz=NZ, args=vars(a), log=log, per_param=per), open(a.out, 'wb'))
print('saved', a.out, flush=True)
