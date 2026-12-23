"""(2026-12-18) Full-body G for the PENDULUM walker (pendwalk.PendWalker): fullbody._build's multiple-shooting linearization
(perturbation propagated along the MEASURED trajectory, the policy in the loop, forward-mode autodiff), on the 20-dim qpos /
19-dim qvel that include the pole hinge.

Rows per step = the task rows (goalstage.task_row_fn: tracking + stability, 8) + the pole row sqrt(2) * theta / theta_max
(the training cost pole = -2 (theta / theta_max)^2 as a Gauss-Newton residual). Window means, like fullbody.
model_walker: whose env.mj_model is the linearization model -- the NOMINAL pole (deployable) or the real pole (oracle diagnostic).
"""
import jax
import jax.numpy as jnp
import numpy as np
from mujoco import mjx
from mujoco_playground._src import mjx_env

from . import walkenv as WE
from .srb import quat_R
from . import pendwalk as PW

NR = 9
_CACHE = {}


def _build(model_walker, obs_walker, n, W):
    env = obs_walker.env
    model = mjx.put_model(model_walker.env.mj_model, impl='jax')
    net = obs_walker.net
    info0 = env.reset(jax.random.PRNGKey(0)).info
    tmpl = mjx.make_data(model, impl='jax')
    scale = float(env._config.action_scale)
    q0 = jnp.asarray(env._default_pose)
    ns = int(env.n_substeps)
    nq, nv = model.nq, model.nv
    w_pole = float(np.sqrt(2.0)) / float(np.radians(model_walker.pend.theta_max_deg))
    from . import goalstage as GS

    def data_at(qp, qv):
        qp = qp.at[3:7].set(qp[3:7] / jnp.linalg.norm(qp[3:7]))
        return mjx.forward(model, tmpl.replace(qpos=qp, qvel=qv, ctrl=q0))

    def obs_nom(d, la, goal):
        return env._get_obs(d, dict(info0, goal=goal, last_act=la, rng=jax.random.PRNGKey(0)))['state']

    def F(d, a):
        d2 = mjx_env.step(model, d, q0 + a * scale, ns)
        return d2.qpos, d2.qvel

    def rows_of(du, qpos, qvel, a_m, obs_m, last_a, gseq, params):
        def b(dx, k):
            dqp, dqv, dla = dx
            k1 = jnp.minimum(k + 1, n - 1)
            d_p = data_at(qpos[k] + dqp, qvel[k] + dqv)
            d_0 = data_at(qpos[k], qvel[k])
            o = obs_m[k] + (obs_nom(d_p, last_a[k] + dla, gseq[k]) - obs_nom(d_0, last_a[k], gseq[k]))
            a = WE.policy_apply(net, params, {'state': o}) + du[k]
            qp1, qv1 = F(d_p, a)
            qp0, qv0 = F(d_0, a_m[k])
            dqp2, dqv2 = qp1 - qp0, qv1 - qv0
            qp_r, qv_r = qpos[k1] + dqp2, qvel[k1] + dqv2
            R = quat_R(qp_r[3:7] / jnp.linalg.norm(qp_r[3:7]))
            r = GS.task_row_fn(gseq[k1])(qp_r[:3], R, qv_r[:3], R @ qv_r[3:6], (k + 1) * 0.02)
            r = jnp.concatenate([r, jnp.array([w_pole * qp_r[PW.NQ_LEGS]])])
            return (dqp2, dqv2, a - a_m[k]), r
        _, r = jax.lax.scan(b, (jnp.zeros(nq), jnp.zeros(nv), jnp.zeros(12)), jnp.arange(n - 1))
        nw = (n - 1) // W
        return r[:nw * W].reshape(nw, W, NR).mean(1).ravel()

    def rows_and_G(qpos, qvel, a_m, obs_m, last_a, gseq, params, du0):
        f = lambda du: rows_of(du, qpos, qvel, a_m, obs_m, last_a, gseq, params)
        return f(du0), jax.jacfwd(f)(du0)
    return jax.jit(rows_and_G)


def make_G_pend(model_walker, obs_walker, meas, gseq, W=10, last_a0=None, eps=None):
    """meas: qpos (n, 20), qvel (n, 19), a (n, 12), obs_state (n, 50); gseq (n, 2) the goal active at each step.
    obs_walker: env for the observation + the CURRENT policy params. Returns rows (nw*NR,), G (nw*NR, n*12).
    eps (K, n, 12) (12-19): randomized smoothing -- rows and G averaged over K linearizations at du0 = eps_k (the expected
    response to action noise is close to linear where single realizations are not: diagnostics/diag_1218/linearity_avg.py)."""
    n = len(meas['a'])
    key = (id(model_walker.env), id(obs_walker.env), n, W)
    if key not in _CACHE:
        _CACHE[key] = _build(model_walker, obs_walker, n, W)
    a_m = jnp.asarray(meas['a'], jnp.float32)
    la0 = jnp.zeros(12) if last_a0 is None else jnp.asarray(last_a0, jnp.float32)
    last_a = jnp.concatenate([la0[None], a_m[:-1]], 0)
    args = (jnp.asarray(meas['qpos'], jnp.float32), jnp.asarray(meas['qvel'], jnp.float32), a_m,
            jnp.asarray(meas['obs_state'], jnp.float32), last_a, jnp.asarray(gseq, jnp.float32), obs_walker.params)
    E = np.zeros((1, n, 12), np.float32) if eps is None else np.asarray(eps, np.float32)
    rows, G = 0.0, 0.0
    for e in E:
        r_, g_ = _CACHE[key](*args, jnp.asarray(e))
        rows = rows + np.asarray(r_); G = G + np.asarray(g_)
    rows = rows / len(E); G = G / len(E)
    return rows, np.asarray(G).reshape(len(rows), n * 12)
