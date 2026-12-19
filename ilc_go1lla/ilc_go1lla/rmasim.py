"""(2026-11-26) The goal walker's RMA baseline in the stage simulator: GoalSimWalker with the RMA policy pi(s, z).
mode 'teacher': z = the TRUE parameters of the simulated robot (privileged; an upper reference, not deployable);
mode 'student': z_hat = phi(last H steps of (s, applied action)) from baselines/rma_adapt_goalwalker.py (the deployable RMA).
z is computed exactly as TeacherWalker.priv in baselines/train_goalwalker_rma.py (check_priv() compares the two formulas' code).
The logged obs_state is the network input [s, z_in] (61), so the stage's refit / anchors use it unchanged; in srb.make_G z_in is
held at its logged value (the adaptation module is frozen and not differentiated).
"""
import pickle

import jax
import jax.numpy as jnp
import numpy as np
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from mujoco import mjx
from mujoco_playground.config import locomotion_params

from . import goalstage as GS
from . import walkenv as WE

FLOOR, TORSO, NZ = 0, 1, 13


def nominal_of(mj_model):
    m = mj_model
    return dict(mass=float(m.body_mass[TORSO]), ipos=np.array(m.body_ipos[TORSO]), fl=np.array(m.dof_frictionloss[6:]),
                arm=np.array(m.dof_armature[6:]), kp=float(m.actuator_gainprm[0, 0]), kd=np.array(m.dof_damping[6:]),
                tq=float(m.actuator_forcerange[0, 1]))


def priv(m, n):
    """identical to TeacherWalker.priv (train_goalwalker_rma.py) with m = the robot's mjx model, n = nominal_of(nominal mj_model)"""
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


def _mlp(p, x):
    for W, b in p[:-1]:
        x = jax.nn.elu(x @ W + b)
    W, b = p[-1]
    return x @ W + b


class RMASimWalker(GS.GoalSimWalker):
    def __init__(self, params_path, adapt_path=None, mode='student', variant='vel2', cone=None, **perturb):
        super().__init__(params_path, variant, cone=cone, **perturb)
        assert mode in ('teacher', 'student'), mode
        assert mode == 'teacher' or adapt_path, 'student mode needs --rma-adapt'
        self.mode = mode
        osz = dict(self.env.observation_size)
        self.ns = osz['state'][0]
        osz['state'] = (self.ns + NZ,)
        nf = locomotion_params.brax_ppo_config(WE.NAME).network_factory
        self.net = ppo_networks.make_ppo_networks(osz, self.env.action_size,
                                                  preprocess_observations_fn=running_statistics.normalize, **nf)
        self.z_true = priv(self.env.mjx_model, nominal_of(self.env.mj_model))
        if adapt_path:
            d = pickle.load(open(adapt_path, 'rb'))
            assert d['ns'] == self.ns and d['nz'] == NZ
            self.phi = [(jnp.asarray(W), jnp.asarray(b)) for W, b in d['phi']]
            self.h_mean, self.h_std, self.hist = jnp.asarray(d['h_mean']), jnp.asarray(d['h_std']), int(d['hist'])
        else:
            self.phi, self.hist = None, 1
        self._roll = jax.jit(self._rollout, static_argnames=('n',))

    def _rollout(self, goal, du, key, n):
        env, net, params = self.env, self.net, self.params
        na = env.action_size
        st = env.reset(key)
        qpos = jnp.asarray(env._init_q).at[0:2].set(0.0).at[3:7].set(jnp.array([1.0, 0.0, 0.0, 0.0]))
        data = st.data.replace(qpos=qpos, qvel=jnp.zeros_like(st.data.qvel), ctrl=jnp.asarray(env._default_pose))
        data = mjx.forward(env.mjx_model, data)
        info = dict(st.info, goal=goal, d_prev=jnp.linalg.norm(goal), at_goal=jnp.zeros((), jnp.int32))
        st = st.replace(data=data, info=info)
        hist0 = jnp.zeros((self.hist, self.ns + na))

        def body(carry, k):
            st, hist, a_prev = carry
            q = st.data.qpos
            obs = env._get_obs(st.data, st.info)
            s = obs['state']
            hist = jnp.concatenate([hist[1:], jnp.concatenate([s, a_prev])[None]], 0)
            if self.mode == 'teacher':
                z_in = self.z_true
            else:
                z_in = _mlp(self.phi, (hist.reshape(-1) - self.h_mean) / self.h_std)
            x = jnp.concatenate([s, z_in])
            a = WE.policy_apply(net, params, dict(obs, state=x)) + du[k]
            st2 = env.step(st.replace(obs=obs), a)
            st2.info['goal'] = goal
            st2.info['at_goal'] = jnp.zeros((), jnp.int32)
            out = dict(p=q[:3], quat=q[3:7], qj=q[7:], v=st.data.qvel[:6], qd=st.data.qvel[6:], cmd=s[-3:], a=a,
                       contact=st.info['last_contact'], obs_state=x, tau=st2.data.actuator_force, q_after=st2.data.qpos[7:],
                       z_in=z_in)
            return (st2, hist, a), out

        _, out = jax.lax.scan(body, (st, hist0, jnp.zeros(na)), jnp.arange(n))
        return out
