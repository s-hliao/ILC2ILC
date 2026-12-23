"""(2026-12-18) Simulated goal-to-goal walks of the PENDULUM walker (pendwalk.PendWalker), for zero-shot scores and ILC tests.

PendChainWalker(params, pend=PendCfg(...)): the network trained on the NOMINAL pole, walking a robot whose pole is `pend`
(the "real" pole: other tip mass / length / pivot friction). Same course protocol as goalstage.ChainSimWalker.rollout_chain
(goals back to back, switch on reach or budget timeout), observation noise off, the pole starts upright at rest.
Outputs per step: p, quat, qj (12 legs), v, qd (12), a, gi, reach, tmo, th / thd (pole angle / rate), obs_state.
"""
import jax
import jax.numpy as jnp
import numpy as np
from mujoco import mjx

from . import pendwalk as PW
from . import walkenv as WE
from .goalwalk import ARRIVE

NQ, NV = PW.NQ_LEGS, PW.NV_LEGS


class PendChainWalker:
    def __init__(self, params_path, pend: PW.PendCfg = PW.PendCfg(), variant='run', th_offset_deg=0.0, th_delay=0):
        """th_offset_deg: the pole encoder's zero is off by this much (the network sees theta + offset); th_delay: the network sees
        the pole angle / rate this many control steps late (0 or 1). Both are properties of the REAL robot's pole sensor."""
        self.th_off = float(np.radians(th_offset_deg)); self.th_delay = int(th_delay)
        cfg = PW.default_config(variant)
        cfg.noise_config.level = 0.0
        self.env = PW.PendWalker(config=cfg, pend=pend)
        self.pend = pend
        self.params, self.net = WE.load_policy(self.env, params_path)
        self._chain = jax.jit(self._rollout_chain, static_argnames=('n',))

    def _rollout_chain(self, goals, budget, start, du, key, n, th0):
        env, net, params = self.env, self.net, self.params
        m = goals.shape[0]
        st = env.reset(key)
        cy, sy = jnp.cos(start[2] / 2), jnp.sin(start[2] / 2)
        qpos = jnp.asarray(env._init_q_full).at[0:2].set(start[:2]).at[3:7].set(jnp.array([cy, 0.0, 0.0, sy])).at[NQ].set(th0)
        data = st.data.replace(qpos=qpos, qvel=jnp.zeros_like(st.data.qvel), ctrl=jnp.asarray(env._default_pose))
        data = mjx.forward(env.mjx_model, data)
        info = dict(st.info, goal=goals[0], d_prev=jnp.linalg.norm(goals[0] - start[:2]), at_goal=jnp.zeros((), jnp.int32))
        st = st.replace(data=data, info=info)

        def body(carry, k):
            st, gi, at, ks, pth = carry
            goal = goals[jnp.minimum(gi, m - 1)]
            st = st.replace(info=dict(st.info, goal=goal))
            q, qv = st.data.qpos, st.data.qvel
            obs = env._get_obs(st.data, st.info)
            sv = obs['state']; th_now = sv[-5:-3]
            if self.th_delay:
                sv = sv.at[-5:-3].set(pth)
            sv = sv.at[-5].add(self.th_off)
            obs = dict(obs, state=sv)
            a = WE.policy_apply(net, params, obs) + du[k]
            st2 = env.step(st.replace(obs=obs), a)
            st2.info['goal'] = goal
            st2.info['at_goal'] = jnp.zeros((), jnp.int32)
            d = jnp.linalg.norm(goal - st2.data.qpos[:2])
            at2 = jnp.where(d < ARRIVE, at + 1, 0)
            reach = at2 > 0
            tmo = ks + 1 >= budget[jnp.minimum(gi, m - 1)]
            sw = reach | tmo
            out = dict(p=q[:3], quat=q[3:7], qj=q[7:NQ], v=qv[:6], qd=qv[6:NV], th=q[NQ], thd=qv[NV], a=a, gi=gi, reach=reach,
                       tmo=tmo & ~reach, obs_state=obs['state'])
            return (st2, gi + sw.astype(jnp.int32), jnp.where(sw, 0, at2), jnp.where(sw, 0, ks + 1), th_now), out

        z = jnp.zeros((), jnp.int32)
        _, out = jax.lax.scan(body, (st, z, z, z, jnp.zeros(2)), jnp.arange(n))
        return out

    def rollout_chain(self, goals, budget, start, n, du=None, seed=0, th0=0.0):
        du = jnp.zeros((n, 12)) if du is None else jnp.asarray(du)
        return jax.tree.map(np.asarray, self._chain(jnp.asarray(goals, jnp.float32), jnp.asarray(budget, jnp.int32),
                                                    jnp.asarray(start, jnp.float32), du, jax.random.PRNGKey(seed), n=n,
                                                    th0=jnp.float32(th0)))


def pole_scores(out, th_max_deg, end=None):
    """rms pole angle (deg), share of steps on a stop (|theta| > 0.95 max), and the number of separate stop hits."""
    th = np.degrees(np.asarray(out['th'][:end]))
    on = np.abs(th) > 0.95 * th_max_deg
    hits = int(np.sum(on[1:] & ~on[:-1]) + on[0])
    return dict(th_rms=float(np.sqrt(np.mean(th ** 2))), stop_share=float(on.mean()), stop_hits=hits)
