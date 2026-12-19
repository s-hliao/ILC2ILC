"""(2026-11-26) RMA TEACHER for the goal walker = train_goalwalker_axes.py (copied verbatim: same DR axes, randomizer, cones, PPO config,
warm start) + the PRIVILEGED parameters z (13, normalized) appended to the policy observation obs['state'] (48 -> 61). The warm start
pads vel2_s0's first layer with zero rows (and the normalizer with mean 0 / std 1), so the teacher starts exactly as vel2_s0.
z: floor friction, torso mass, torso CoM shift (3), joint frictionloss / armature (mean ratio), motor Kp / Kd / torque (ratio),
floor solref time constant / damping ratio, solimp width (the foam). Phase 2 (adaptation module): baselines/rma_adapt_goalwalker.py.
"""
import argparse
import functools
import json
import numpy as np
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument('--axes', required=True)
ap.add_argument('--variant', default='vel2')
ap.add_argument('--cone', default='elliptic', choices=['pyramidal', 'elliptic'])
ap.add_argument('--steps', type=int, default=600_000_000)
ap.add_argument('--evals', type=int, default=48)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', required=True)
ap.add_argument('--restore', default=None)
ap.add_argument('--foam-p', type=float, default=0.5)
ap.add_argument('--foam-tc', type=float, nargs=2, default=[0.05, 0.25])
ap.add_argument('--foam-w', type=float, nargs=2, default=[0.05, 0.20])
ap.add_argument('--foam-dr', type=float, nargs=2, default=[0.5, 2.0])
ap.add_argument('--jitter-p', type=float, default=0.15)
ap.add_argument('--restore-padded', type=int, default=1, help='1: --restore is a 48-input walker (pad it for z); 0: an RMA teacher '
                '(chunked training: run_rma_chunks.sh resamples the 8192 DR robots every chunk, as RMA resamples per episode)')
a = ap.parse_args()
AX = set(a.axes.split(','))
assert AX <= {'playground', 'foam', 'motors', 'payload', 'actlat', 'rough', 'kicks', 'obslat', 'jitter'}, AX
assert 'playground' in AX

import jax                                                      # noqa: E402
import jax.numpy as jnp                                          # noqa: E402
if not hasattr(jax, 'device_put_replicated'):
    def _put_replicated(x, devices):
        assert len(devices) == 1, 'shim supports one device'
        return jax.tree.map(lambda v: jax.device_put(jnp.expand_dims(jnp.asarray(v), 0), devices[0]), x)
    jax.device_put_replicated = _put_replicated
import mujoco                                                   # noqa: E402
from brax.io import model                                       # noqa: E402
from brax.training.agents.ppo import networks as ppo_networks   # noqa: E402
from brax.training.agents.ppo import train as ppo               # noqa: E402
from mujoco_playground import wrapper                           # noqa: E402
from mujoco_playground.config import locomotion_params          # noqa: E402
from mujoco_playground._src.locomotion.go1 import randomize as go1_rand      # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from ilc_go1lla import goalwalk                                 # noqa: E402

NAME = 'Go1JoystickFlatTerrain'
TORSO, FLOOR = go1_rand.TORSO_BODY_ID, go1_rand.FLOOR_GEOM_ID


class AxesGoalWalker(goalwalk.GoalWalker):
    """actlat: half the episodes apply each action one step late; obslat: half the episodes see the policy observation one step
    late; jitter: each step, with probability jitter_p, the previous applied action is held again."""

    def reset(self, rng):
        st = super().reset(rng)
        st.info['act_buf'] = jnp.zeros(self.mjx_model.nu)
        st.info['delay'] = jax.random.bernoulli(jax.random.fold_in(rng, 11), 0.5) & ('actlat' in AX)
        st.info['odelay'] = jax.random.bernoulli(jax.random.fold_in(rng, 13), 0.5) & ('obslat' in AX)
        st.info['obs_buf'] = st.obs['state']
        st.info['applied_prev'] = jnp.zeros(self.mjx_model.nu)
        return st

    def step(self, state, action):
        applied = jnp.where(state.info['delay'], state.info['act_buf'], action)
        if 'jitter' in AX:
            state.info['rng'], kj = jax.random.split(state.info['rng'])
            hold = jax.random.bernoulli(kj, a.jitter_p)
            applied = jnp.where(hold, state.info['applied_prev'], applied)
        state.info['act_buf'] = action
        state.info['applied_prev'] = applied
        st = super().step(state, applied)
        new = st.obs['state']
        seen = jnp.where(st.info['odelay'], st.info['obs_buf'], new)
        st.info['obs_buf'] = new
        return st.replace(obs=dict(st.obs, state=seen))


NZ = 13


class TeacherWalker(AxesGoalWalker):
    """+ z (the episode's randomized model parameters, normalized) on obs['state']. Inside the DR training wrapper self.mjx_model is the
    episode's own randomized model."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        m = self.mj_model
        self._nom = dict(mass=float(m.body_mass[TORSO]), ipos=np.array(m.body_ipos[TORSO]), fl=np.array(m.dof_frictionloss[6:]),
                         arm=np.array(m.dof_armature[6:]), kp=float(m.actuator_gainprm[0, 0]), kd=np.array(m.dof_damping[6:]),
                         tq=float(m.actuator_forcerange[0, 1]))

    def priv(self):
        m, n = self.mjx_model, self._nom
        kd = jnp.where(n['kd'] > 0, m.dof_damping[6:] / jnp.where(n['kd'] > 0, n['kd'], 1.0), 1.0)
        return jnp.concatenate([
            jnp.array([(m.geom_friction[FLOOR, 0] - 0.7) / 0.3, (m.body_mass[TORSO] - n['mass']) / 1.5]),
            (m.body_ipos[TORSO] - n['ipos']) / 0.05,
            jnp.array([(jnp.mean(m.dof_frictionloss[6:] / jnp.maximum(n['fl'], 1e-9)) - 1.0) / 0.1,
                       (jnp.mean(m.dof_armature[6:] / jnp.maximum(n['arm'], 1e-9)) - 1.025) / 0.025,
                       (m.actuator_gainprm[0, 0] / n['kp'] - 1.0) / 0.2, (jnp.mean(kd) - 1.0) / 0.2,
                       (m.actuator_forcerange[0, 1] / n['tq'] - 1.0) / 0.2,
                       (m.geom_solref[FLOOR, 0] - 0.15) / 0.1, (m.geom_solref[FLOOR, 1] - 1.25) / 0.75,
                       (m.geom_solimp[FLOOR, 2] - 0.125) / 0.075])]).astype(jnp.float32)

    def _get_obs(self, data, info):
        o = super()._get_obs(data, info)
        return dict(o, state=jnp.concatenate([o['state'], self.priv()]))


def rand(m, rng):
    m, in_axes = go1_rand.domain_randomize(m, rng)
    n = rng.shape[0]
    k = jax.random.split(jax.random.fold_in(rng[0], 7), 12)
    U = lambda i, lo, hi, shape=(n,): jax.random.uniform(k[i], shape, minval=lo, maxval=hi)
    upd, ax = {}, {}
    if 'motors' in AX:
        # motors
        kp, kd, tq = U(0, 0.8, 1.2), U(1, 0.8, 1.2), U(2, 0.8, 1.2)
        gainprm = jnp.broadcast_to(m.actuator_gainprm, (n,) + m.actuator_gainprm.shape)
        biasprm = jnp.broadcast_to(m.actuator_biasprm, (n,) + m.actuator_biasprm.shape)
        gainprm = gainprm.at[:, :, 0].multiply(kp[:, None])
        biasprm = biasprm.at[:, :, 1].multiply(kp[:, None])
        dof_damping = jnp.broadcast_to(m.dof_damping, (n,) + m.dof_damping.shape)
        dof_damping = dof_damping.at[:, 6:].multiply(kd[:, None])
        forcerange = jnp.broadcast_to(m.actuator_forcerange, (n,) + m.actuator_forcerange.shape) * tq[:, None, None]
        upd.update(actuator_gainprm=gainprm, actuator_biasprm=biasprm, dof_damping=dof_damping, actuator_forcerange=forcerange)
        ax.update(actuator_gainprm=0, actuator_biasprm=0, dof_damping=0, actuator_forcerange=0)
    if 'payload' in AX:
        # payload
        mp, dx, dy, dz = U(3, 0.0, 5.0), U(4, -0.10, 0.10), U(5, -0.12, 0.12), U(6, 0.04, 0.12)
        M = m.body_mass[:, TORSO]
        c = m.body_ipos[:, TORSO]
        r = c + jnp.stack([dx, dy, dz], 1)
        cn = (M[:, None] * c + mp[:, None] * r) / (M + mp)[:, None]
        d, dc = r - cn, cn - c
        par = lambda v, w: w[:, None] * jnp.stack([v[:, 1] ** 2 + v[:, 2] ** 2, v[:, 0] ** 2 + v[:, 2] ** 2, v[:, 0] ** 2 + v[:, 1] ** 2], 1)
        body_mass = m.body_mass.at[:, TORSO].set(M + mp)
        body_ipos = m.body_ipos.at[:, TORSO].set(cn)
        body_inertia = jnp.broadcast_to(m.body_inertia, (n,) + m.body_inertia.shape).at[:, TORSO].add(par(d, mp) + par(dc, M))
        upd.update(body_mass=body_mass, body_ipos=body_ipos, body_inertia=body_inertia)
        ax.update(body_inertia=0)
    if 'foam' in AX:
        # foam
        foam = U(7, 0.0, 1.0) < a.foam_p
        tc, dr, wd = U(8, *a.foam_tc), U(9, *a.foam_dr), U(10, *a.foam_w)
        sr0 = jnp.broadcast_to(m.geom_solref, (n,) + m.geom_solref.shape)
        si0 = jnp.broadcast_to(m.geom_solimp, (n,) + m.geom_solimp.shape)
        solref = jnp.where(foam[:, None], jnp.stack([tc, dr], 1), sr0[:, FLOOR])
        solimp = jnp.where(foam[:, None], jnp.stack([jnp.zeros(n), jnp.full(n, 0.95), wd, jnp.full(n, 0.5), jnp.full(n, 2.0)], 1), si0[:, FLOOR])
        upd.update(geom_solref=sr0.at[:, FLOOR].set(solref), geom_solimp=si0.at[:, FLOOR].set(solimp))
        ax.update(geom_solref=0, geom_solimp=0)
    if upd:
        m = m.tree_replace(upd)
        in_axes = in_axes.tree_replace(ax)
    return m, in_axes


os.makedirs(os.path.join(a.out, 'ck'), exist_ok=True)


def mk():
    cfg = goalwalk.default_config(a.variant)
    cfg.pert_config.enable = 'kicks' in AX
    if 'rough' in AX:
        return TeacherWalker(task='rough_terrain', config=cfg, config_overrides=dict(njmax=120, naconmax=12 * 8192))
    return TeacherWalker(config=cfg)


env, eval_env = mk(), mk()
if a.cone == 'elliptic':
    for _e in (env, eval_env):
        _e._mjx_model = _e._mjx_model.replace(opt=_e._mjx_model.opt.replace(cone=int(mujoco.mjtCone.mjCONE_ELLIPTIC)))
        _e._mj_model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
pp = locomotion_params.brax_ppo_config(NAME)
pp.num_timesteps = a.steps
pp.num_evals = a.evals
nf = pp.network_factory
del pp['network_factory']
t0 = time.time()
log = open(os.path.join(a.out, 'progress.jsonl'), 'w')


def progress(step, metrics):
    row = dict(step=int(step), wall_s=time.time() - t0,
               reward=float(metrics.get('eval/episode_reward', float('nan'))),
               reward_std=float(metrics.get('eval/episode_reward_std', float('nan'))),
               goals=float(metrics.get('eval/episode_goals_reached', float('nan'))),
               dist=float(metrics.get('eval/episode_dist', float('nan'))))
    log.write(json.dumps(row) + '\n'); log.flush()
    print(json.dumps(row), flush=True)


def save_ck(step, make_policy, params):
    model.save_params(os.path.join(a.out, 'ck', f'params_{int(step):011d}.pkl'), params)


json.dump(dict(args=vars(a), axes=sorted(AX)), open(os.path.join(a.out, 'meta_start.json'), 'w'), indent=1)


def pad_restore(path):
    """vel2_s0 params (normalizer, policy, value) with the policy input widened 48 -> 48 + NZ: zero first-layer rows for z, normalizer
    mean 0 / std 1 (summed_variance = count) for z, so the padded network acts exactly as vel2_s0."""
    norm, pol, val = model.load_params(path)
    def padv(v, fill):
        return jnp.concatenate([jnp.asarray(v), jnp.full((NZ,), fill, jnp.asarray(v).dtype)])
    cnt = float(norm.count.hi) * 2.0 ** 32 + float(norm.count.lo) if hasattr(norm.count, 'hi') else float(norm.count)
    norm = norm.replace(mean=dict(norm.mean, state=padv(norm.mean['state'], 0.0)),
                        std=dict(norm.std, state=padv(norm.std['state'], 1.0)),
                        summed_variance=dict(norm.summed_variance, state=padv(norm.summed_variance['state'], 0.0) +
                                             jnp.concatenate([jnp.zeros_like(norm.summed_variance['state']), jnp.full((NZ,), 1.0) * cnt])))
    k = pol['params']['hidden_0']['kernel']
    pol = dict(pol, params=dict(pol['params'], hidden_0=dict(pol['params']['hidden_0'],
               kernel=jnp.concatenate([k, jnp.zeros((NZ, k.shape[1]), k.dtype)], 0))))
    return (norm, pol, val)


kw = dict(restore_params=(pad_restore(a.restore) if a.restore_padded else model.load_params(a.restore))) if a.restore else {}
train_fn = functools.partial(
    ppo.train, **dict(pp), network_factory=functools.partial(ppo_networks.make_ppo_networks, **nf),
    progress_fn=progress, policy_params_fn=save_ck, seed=a.seed, randomization_fn=rand, **kw)
make_inference_fn, params, _ = train_fn(environment=env, eval_env=eval_env, wrap_env_fn=wrapper.wrap_for_brax_training)
model.save_params(os.path.join(a.out, 'params.pkl'), params)
json.dump(dict(args=vars(a), axes=sorted(AX), wall_s=time.time() - t0), open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
print('DONE wall_s', time.time() - t0, flush=True)
