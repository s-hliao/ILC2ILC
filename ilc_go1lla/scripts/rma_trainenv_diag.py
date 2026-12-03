"""(2026-11-26) Diagnostic: does the RMA v2 teacher fall on the fitted foam INSIDE ITS OWN TRAINING ENV (TeacherWalker, built by
executing train_goalwalker_rma.py's head exactly as rma_adapt_goalwalker.py does)? Stage sim (rmasim.py) measured: elliptic foam 8/8
falls with the true z, pyramidal foam 0/8. If the training env shows the same split, the policy is weak there; if not, rmasim differs
from training (a baseline bug). A3 is run in the same env on state[:48] (its own input; z ignored).
Every env gets the SAME fixed model: nominal + the fitted foam (solref 0.1, 2.0; solimp width 0.05) or the nominal floor.
Counts terminations (falls) over --steps policy steps with deterministic actions, --envs envs with random goals.
"""
import argparse, functools, json, os, sys

ap = argparse.ArgumentParser()
ap.add_argument('--teacher', default='runs/goalwalk/rmaT2_A3/params.pkl')
ap.add_argument('--a3', default='runs/goalwalk/L_ax_A3_motors/params.pkl')
ap.add_argument('--envs', type=int, default=256)
ap.add_argument('--steps', type=int, default=500)
a = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = {}
import jax                                                          # noqa: E402
import jax.numpy as jnp                                             # noqa: E402
import mujoco                                                       # noqa: E402
import numpy as np                                                  # noqa: E402
from brax.io import model                                           # noqa: E402
from brax.training.acme import running_statistics                   # noqa: E402
from brax.training.agents.ppo import networks as ppo_networks       # noqa: E402
from mujoco_playground import wrapper                               # noqa: E402
from mujoco_playground.config import locomotion_params              # noqa: E402


def head(cone):
    _argv = sys.argv
    sys.argv = ['train_goalwalker_rma.py', '--axes', 'playground,foam,motors', '--cone', cone, '--out', '/tmp/_rma_head_unused']
    src = open(os.path.join(HERE, 'train_goalwalker_rma.py')).read()
    g = {'__name__': 'rma_head', '__file__': os.path.join(HERE, 'train_goalwalker_rma.py')}
    exec(compile(src[:src.index('pp = locomotion_params.brax_ppo_config(NAME)')], 'train_goalwalker_rma_head', 'exec'), g)
    sys.argv = _argv
    return g


def fixed_rand(m, rng, foam):
    """every env: nominal model (+ fitted foam on the floor); in_axes like the trainer's rand (only solref/solimp batched)."""
    n = rng.shape[0]
    FLOOR = 0
    sr = jnp.broadcast_to(m.geom_solref, (n,) + m.geom_solref.shape)
    si = jnp.broadcast_to(m.geom_solimp, (n,) + m.geom_solimp.shape)
    if foam:
        sr = sr.at[:, FLOOR].set(jnp.array([0.1, 2.0]))
        si = si.at[:, FLOOR].set(jnp.array([0.0, 0.95, 0.05, 0.5, 2.0]))
    ax = jax.tree.map(lambda x: None, m).tree_replace({'geom_solref': 0, 'geom_solimp': 0})
    return m.tree_replace({'geom_solref': sr, 'geom_solimp': si}), ax


T = model.load_params(a.teacher)
A3 = model.load_params(a.a3)
for cone in ('elliptic', 'pyramidal'):
    g = head(cone)
    env, NAME = g['env'], g['NAME']
    print('cone', cone, 'model opt.cone', int(env.mjx_model.opt.cone), flush=True)
    nf = locomotion_params.brax_ppo_config(NAME).network_factory
    osz = env.observation_size
    netT = ppo_networks.make_ppo_networks(osz, env.action_size, preprocess_observations_fn=running_statistics.normalize, **nf)
    osz3 = dict(osz, state=(osz['state'][0] - g['NZ'],))
    net3 = ppo_networks.make_ppo_networks(osz3, env.action_size, preprocess_observations_fn=running_statistics.normalize, **nf)
    for foam in (True, False):
        wenv = wrapper.wrap_for_brax_training(env, episode_length=1000, action_repeat=1,
                                              randomization_fn=functools.partial(fixed_rand, rng=jnp.zeros((a.envs, 2)), foam=foam))
        for who in ('teacher', 'A3'):
            def act(obs):
                if who == 'teacher':
                    lg = netT.policy_network.apply(T[0], T[1], obs)
                else:
                    lg = net3.policy_network.apply(A3[0], A3[1], dict(obs, state=obs['state'][:, :-g['NZ']]))
                return jnp.tanh(jnp.split(lg, 2, axis=-1)[0])

            @jax.jit
            def roll(key):
                st = wenv.reset(jax.random.split(key, a.envs))
                z0 = st.obs['state'][0, -g['NZ']:]

                def body(st, _):
                    st2 = wenv.step(st, act(st.obs))
                    return st2, (st2.done, st2.reward)
                _, (d, r) = jax.lax.scan(body, st, None, length=a.steps)
                return d, r, z0
            d, r, z0 = roll(jax.random.PRNGKey(0))
            d = np.asarray(d)
            first = np.where(d.any(0), d.argmax(0), -1)
            row = dict(cone=cone, floor='foam' if foam else 'nominal', policy=who, envs=a.envs, steps=a.steps,
                       envs_with_a_fall=int((first >= 0).sum()), falls_total=int(d.sum()), reward_per_step=float(np.asarray(r).mean()),
                       z_seen=[round(float(v), 2) for v in z0])
            print(json.dumps(row), flush=True)
