"""(12-18) DIAGNOSTIC COPY of ilc_go1lla/fullbody.py (12-18 18:31) whose G can be linearized at du0 != 0: make_G_fb_smooth averages
rows and G over K action-noise draws du0 = eps_k (randomized smoothing / bundled gradient). Everything else identical."""
"""(2026-12-14, user: "let's do the full-body model") Full-body G for the walker stage: the NOMINAL MuJoCo/MJX model (the training sim,
no payload), linearized along the MEASURED trajectory, with the policy in the loop -- the drop-in replacement for srb.make_G.

Perturbation propagation, as srb.make_G (x_meas (+) dx):
    dx_{k+1} = F(x_k + dx_k, pi(obs(x_k + dx_k)) + du_k) - F(x_k, pi(obs(x_k)))
F = the nominal env physics over one policy step (motor targets = default + scale * a, n_substeps MJX steps from qpos/qvel);
contacts are whatever the nominal MuJoCo model computes at the (perturbed) measured configuration -- no contact flags needed.
obs(x + dx) = obs_measured + (obs_nom(x + dx) - obs_nom(x)) so the policy gives the measured action exactly at dx = 0.
Rows: the task rows (goalstage.row_fn_for) on the perturbed state, windowed like srb.make_G. G = d rows / d du by FORWARD-mode
autodiff (MJX's solver uses while_loop: reverse mode does not work).
State: qpos (19) = p, quat (w x y z), joints; qvel (18) = free-joint qvel (world linear, body angular), joint velocities.
"""
import jax
import jax.numpy as jnp
import numpy as np
from mujoco import mjx
from mujoco_playground._src import mjx_env

from ilc_go1lla import walkenv as WE
from ilc_go1lla.srb import quat_R


def make_G_fb_ref(walker, meas, goal, W=10, row_fn=None, nr=8, last_a0=None, info0=None, soft=None):
    """walker: the NOMINAL GoalSimWalker. meas: dict qpos (n, 19), qvel (n, 18), a (n, 12), obs_state (n, d) of a measured
    segment. Returns rows (nw * nr,), G (nw * nr, n * 12)."""
    env = walker.env
    # the JAX implementation of the NOMINAL model (the training sim runs MJX-Warp, which JAX cannot differentiate)
    model = mjx.put_model(env.mj_model, impl='jax')
    if int(env.mjx_model.opt.cone) != int(model.opt.cone):
        model = model.replace(opt=model.opt.replace(cone=env.mjx_model.opt.cone))
    if soft is not None:   # (12-14, user + DeepILC repo: dflex penalty contact, nominal 5x softer than real) softer, earlier-acting contacts
        tc, margin = soft  # solref time constant (s; MuJoCo default 0.02) and contact margin (m; contact force starts before touching)
        model = model.tree_replace({'geom_solref': model.geom_solref.at[:, 0].set(tc), 'geom_margin': model.geom_margin + margin})
    net, params = walker.net, walker.params
    n = len(meas['a'])
    qpos = jnp.asarray(meas['qpos'], jnp.float32)
    qvel = jnp.asarray(meas['qvel'], jnp.float32)
    a_m = jnp.asarray(meas['a'], jnp.float32)
    obs_m = jnp.asarray(meas['obs_state'], jnp.float32)
    la0 = jnp.zeros(12) if last_a0 is None else jnp.asarray(last_a0, jnp.float32)
    last_a = jnp.concatenate([la0[None], a_m[:-1]], 0)
    goal = jnp.asarray(goal, jnp.float32)
    if info0 is None:
        info0 = env.reset(jax.random.PRNGKey(0)).info
    tmpl = mjx.make_data(model, impl='jax')
    scale = float(env._config.action_scale)
    q0 = jnp.asarray(env._default_pose)
    ns = int(env.n_substeps)

    def data_at(qp, qv):
        qp = qp.at[3:7].set(qp[3:7] / jnp.linalg.norm(qp[3:7]))
        return mjx.forward(model, tmpl.replace(qpos=qp, qvel=qv, ctrl=q0))

    def obs_nom(d, la):
        info = dict(info0, goal=goal, last_act=la, rng=jax.random.PRNGKey(0))
        return env._get_obs(d, info)['state']

    def F(d, a):
        d2 = mjx_env.step(model, d, q0 + a * scale, ns)
        return d2.qpos, d2.qvel

    def rows_of(du):
        def b(dx, k):
            dqp, dqv, dla = dx
            d_p = data_at(qpos[k] + dqp, qvel[k] + dqv)
            d_0 = data_at(qpos[k], qvel[k])
            o = obs_m[k] + (obs_nom(d_p, last_a[k] + dla) - obs_nom(d_0, last_a[k]))
            a = WE.policy_apply(net, params, {'state': o}) + du[k]
            qp1, qv1 = F(d_p, a)
            qp0, qv0 = F(d_0, a_m[k])
            dqp2, dqv2 = qp1 - qp0, qv1 - qv0
            k1 = jnp.minimum(k + 1, n - 1)
            qp_r, qv_r = qpos[k1] + dqp2, qvel[k1] + dqv2
            R = quat_R(qp_r[3:7] / jnp.linalg.norm(qp_r[3:7]))
            r = row_fn(qp_r[:3], R, qv_r[:3], R @ qv_r[3:6], (k + 1) * 0.02)
            return (dqp2, dqv2, a - a_m[k]), r
        dx0 = (jnp.zeros(19), jnp.zeros(18), jnp.zeros(12))
        _, r = jax.lax.scan(b, dx0, jnp.arange(n - 1))
        nw = (n - 1) // W
        return r[:nw * W].reshape(nw, W, nr).mean(1).ravel()

    du0 = jnp.zeros((n, 12), jnp.float32)
    rows = np.asarray(jax.jit(rows_of)(du0))
    G = np.asarray(jax.jit(jax.jacfwd(rows_of))(du0)).reshape(len(rows), n * 12)
    return rows, G


# ------------------------------------------------------------------------------------------------------------------------------
# (12-15) the same G, compiled ONCE per (segment length, W, rows, soft) and reused: data, goal and policy parameters are arguments
# (make_G_fb_ref above recompiles every call: ~75 s per segment, almost all compile).
_CACHE = {}


def _model_for(walker, soft, oracle=None):
    env = walker.env
    model = mjx.put_model(env.mj_model, impl='jax')
    if oracle is not None:   # (12-15) DIAGNOSTIC ONLY: the TRUE (perturbed) sim model -- an oracle G, never a deployable stage
        import mujoco
        od = dict(oracle)
        if od.get('payload') is not None:
            model = WE.perturb_model(model, payload=tuple(od['payload']))
        if od.get('friction') is not None:
            model = model.tree_replace({'geom_friction': model.geom_friction.at[WE.FLOOR, 0].set(float(od['friction']))})
        if od.get('cone') == 'elliptic':
            model = model.replace(opt=model.opt.replace(cone=int(mujoco.mjtCone.mjCONE_ELLIPTIC)))
        return model if soft is None else model.tree_replace({'geom_solref': model.geom_solref.at[:, 0].set(soft[0]),
                                                                'geom_margin': model.geom_margin + soft[1]})
    if int(env.mjx_model.opt.cone) != int(model.opt.cone):
        model = model.replace(opt=model.opt.replace(cone=env.mjx_model.opt.cone))
    if soft is not None:
        tc, margin = soft
        model = model.tree_replace({'geom_solref': model.geom_solref.at[:, 0].set(tc), 'geom_margin': model.geom_margin + margin})
    return model


N_EXTRA = 36   # (12-15e) full training reward: foot slip 8, foot clearance 4, pose 12, action rate 12 (rows per step)
CP_TAU = float(np.sqrt(0.28 / 9.81))   # (12-15g) LIP time constant at the Go1 trunk height: capture point = CoM + v * CP_TAU


def cp_out(com_xy, v_xy, feet_xy, yaw):
    """How far (m) the instantaneous capture point lies outside the rectangle spanned by the four feet (yaw frame); 0 inside.
    The SAME function is the training reward term (goalwalk.py, cp scale -5 like orientation, cost (out / 0.28)^2)."""
    xi = com_xy + v_xy * CP_TAU
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    Rt = jnp.array([[c, s], [-s, c]])
    f = (feet_xy - com_xy) @ Rt.T; x = Rt @ (xi - com_xy)
    dx = jnp.maximum(0.0, jnp.maximum(x[0] - jnp.max(f[:, 0]), jnp.min(f[:, 0]) - x[0]))
    dy = jnp.maximum(0.0, jnp.maximum(x[1] - jnp.max(f[:, 1]), jnp.min(f[:, 1]) - x[1]))
    return jnp.sqrt(dx ** 2 + dy ** 2 + 1e-10)


def _build(walker, n, W, nr, soft, row_fn_for, oracle=None, cp=False, full=False):
    env = walker.env
    model = _model_for(walker, soft, oracle)
    net = walker.net
    info0 = env.reset(jax.random.PRNGKey(0)).info
    tmpl = mjx.make_data(model, impl='jax')
    scale = float(env._config.action_scale)
    q0 = jnp.asarray(env._default_pose)
    ns = int(env.n_substeps)

    def data_at(qp, qv):
        qp = qp.at[3:7].set(qp[3:7] / jnp.linalg.norm(qp[3:7]))
        return mjx.forward(model, tmpl.replace(qpos=qp, qvel=qv, ctrl=q0))

    def obs_nom(d, la, goal):
        info = dict(info0, goal=goal, last_act=la, rng=jax.random.PRNGKey(0))
        return env._get_obs(d, info)['state']

    def F(d, a):
        d2 = mjx_env.step(model, d, q0 + a * scale, ns)
        return d2.qpos, d2.qvel

    feet = jnp.asarray(np.asarray(env._feet_site_id))

    w_pose = jnp.array([1.0, 1.0, 0.1] * 4)

    def extra_rows(d0, d1, qj1, a, a_prev, c1):
        # the training reward's remaining terms at their training scales, as GN residuals (sqrt(scale) * quantity):
        # feet_slip -0.1 * sum |v_xy foot|^2 * contact; feet_clearance -2.0 * sum |z - 0.1| * sqrt|v_xy|; pose +0.5 * exp(-sum w dq^2)
        # (IRLS: weight exp(.) at the measured step, like the tracking kernel); action_rate -0.01 * |a - a_prev|^2
        f0 = d0.site_xpos[feet]; f1 = d1.site_xpos[feet]
        vxy = (f1[:, :2] - f0[:, :2]) / 0.02
        slip = jnp.sqrt(0.1) * (c1[:, None] * vxy).ravel()
        vn = jnp.sqrt(jnp.sum(vxy ** 2, 1) + 1e-6)
        clear = jnp.sqrt(2.0 * jnp.abs(f1[:, 2] - 0.1) * jnp.sqrt(vn) + 1e-6)
        dq = qj1 - q0
        kp = jax.lax.stop_gradient(jnp.exp(-jnp.sum(w_pose * dq ** 2)))
        pose = jnp.sqrt(0.5 * w_pose * kp) * dq
        rate = jnp.sqrt(0.01) * (a - a_prev)
        return jnp.concatenate([slip, clear, pose, rate])

    def rows_of(du, qpos, qvel, a_m, obs_m, last_a, goal, params, contact):
        # (12-15b) goal: (dg,) one goal, or (n, dg) the goal ACTIVE at each step (the objective continues across goal switches)
        gseq = goal if goal.ndim == 2 else jnp.broadcast_to(goal, (n,) + goal.shape)

        def b(dx, k):
            dqp, dqv, dla = dx
            k1 = jnp.minimum(k + 1, n - 1)
            row_fn = row_fn_for(gseq[k1])
            d_p = data_at(qpos[k] + dqp, qvel[k] + dqv)
            d_0 = data_at(qpos[k], qvel[k])
            o = obs_m[k] + (obs_nom(d_p, last_a[k] + dla, gseq[k][:2]) - obs_nom(d_0, last_a[k], gseq[k][:2]))   # (12-15c) extra goal cols: cost only
            a = WE.policy_apply(net, params, {'state': o}) + du[k]
            qp1, qv1 = F(d_p, a)
            qp0, qv0 = F(d_0, a_m[k])
            dqp2, dqv2 = qp1 - qp0, qv1 - qv0
            qp_r, qv_r = qpos[k1] + dqp2, qvel[k1] + dqv2
            R = quat_R(qp_r[3:7] / jnp.linalg.norm(qp_r[3:7]))
            r = row_fn(qp_r[:3], R, qv_r[:3], R @ qv_r[3:6], (k + 1) * 0.02)
            if cp:                                                 # (12-15g) balance: capture point outside the feet, as a lean angle
                d_r = data_at(qp_r, qv_r)
                yaw = jnp.arctan2(R[1, 0], R[0, 0])
                r = jnp.concatenate([r, jnp.array([jnp.sqrt(5.0) * cp_out(d_r.subtree_com[1][:2], qv_r[:2],
                                                                          d_r.site_xpos[feet][:, :2], yaw) / 0.28])])
            if full:
                d_r = data_at(qp_r, qv_r)
                r = jnp.concatenate([r, extra_rows(d_p, d_r, qp_r[7:19], a, last_a[k] + dla, contact[k1])])
            return (dqp2, dqv2, a - a_m[k]), r
        dx0 = (jnp.zeros(19), jnp.zeros(18), jnp.zeros(12))
        _, r = jax.lax.scan(b, dx0, jnp.arange(n - 1))
        nw = (n - 1) // W
        if not full:
            return r[:nw * W].reshape(nw, W, nr).mean(1).ravel()
        nb = nr - N_EXTRA
        rw = r[:nw * W].reshape(nw, W, nr)
        base = rw[:, :, :nb].mean(1)                                 # signed task rows: window mean (as before)
        ext = jnp.sqrt(jnp.mean(rw[:, :, nb:] ** 2, 1) + 1e-8)       # per-step costs (slip, rate, ...): window RMS (no sign cancelling)
        return jnp.concatenate([base, ext], 1).ravel()

    def rows_and_G(qpos, qvel, a_m, obs_m, last_a, goal, params, contact, du0):
        f = lambda du: rows_of(du, qpos, qvel, a_m, obs_m, last_a, goal, params, contact)
        return f(du0), jax.jacfwd(f)(du0)
    return jax.jit(rows_and_G)


def make_G_fb(walker, meas, goal, W=10, row_fn_for=None, nr=8, last_a0=None, soft=None, oracle=None, cp=False, full=False):
    """walker: env.mj_model = the NOMINAL model, params = the CURRENT policy. meas: qpos (n, 19), qvel (n, 18), a (n, 12),
    obs_state (n, d). row_fn_for(goal) -> row function (traceable in goal). Returns rows (nw*nr,), G (nw*nr, n*12) numpy."""
    n = len(meas['a'])
    key = (id(walker.env), n, W, nr, soft, row_fn_for, oracle, np.ndim(goal), cp, full)
    if key not in _CACHE:
        _CACHE[key] = _build(walker, n, W, nr, soft, row_fn_for, oracle, cp, full)
    a_m = jnp.asarray(meas['a'], jnp.float32)
    la0 = jnp.zeros(12) if last_a0 is None else jnp.asarray(last_a0, jnp.float32)
    last_a = jnp.concatenate([la0[None], a_m[:-1]], 0)
    rows, G = _CACHE[key](jnp.asarray(meas['qpos'], jnp.float32), jnp.asarray(meas['qvel'], jnp.float32), a_m,
                          jnp.asarray(meas['obs_state'], jnp.float32), last_a, jnp.asarray(goal, jnp.float32), walker.params,
                          jnp.asarray(meas.get('contact', np.ones((n, 4))), jnp.float32))
    rows = np.asarray(rows)
    return rows, np.asarray(G).reshape(len(rows), n * 12)


def height_fix(meas, mj_model, feet_site_id, h=0.0184):
    """(12-15) Hardware pose -> the nominal model's floor: per step, shift the trunk height so the mean height of the two lowest foot
    sites equals h (the nominal sim's walking median, 17.0 / 19.7 mm). Mocap height drifts 20-50 mm between walks and the measured
    feet sit ~15 mm above the model floor; uncorrected, the model's G is computed with the feet in the air. The task rows do not depend
    on trunk height. Returns a copy of meas with qpos[:, 2] shifted, and the shifts."""
    import mujoco
    d = mujoco.MjData(mj_model)
    qpos = np.array(meas['qpos'], np.float64)
    dz = np.zeros(len(qpos))
    for k in range(len(qpos)):
        d.qpos[:] = qpos[k]
        mujoco.mj_kinematics(mj_model, d)
        z2 = np.sort(d.site_xpos[np.asarray(feet_site_id), 2])[:2].mean()
        dz[k] = h - z2
    qpos[:, 2] += dz
    return dict(meas, qpos=qpos.astype(np.float32)), dz


_SCACHE = {}


def make_G_fb_smooth(walker, meas, goal, eps, W=10, row_fn_for=None, nr=8, last_a0=None, oracle=None, cp=False):
    """eps (K, n, 12): action-noise draws. Returns the K-averaged rows and G (randomized smoothing of the linearization)."""
    n = len(meas['a'])
    key = (id(walker.env), n, W, nr, row_fn_for, oracle, np.ndim(goal), cp)
    if key not in _SCACHE:
        _SCACHE[key] = _build(walker, n, W, nr, None, row_fn_for, oracle, cp, False)
    a_m = jnp.asarray(meas['a'], jnp.float32)
    la0 = jnp.zeros(12) if last_a0 is None else jnp.asarray(last_a0, jnp.float32)
    last_a = jnp.concatenate([la0[None], a_m[:-1]], 0)
    args = (jnp.asarray(meas['qpos'], jnp.float32), jnp.asarray(meas['qvel'], jnp.float32), a_m, jnp.asarray(meas['obs_state'], jnp.float32),
            last_a, jnp.asarray(goal, jnp.float32), walker.params, jnp.asarray(meas.get('contact', np.ones((n, 4))), jnp.float32))
    R, Gs = 0.0, 0.0
    for e in eps:
        r, g = _SCACHE[key](*args, jnp.asarray(e, jnp.float32))
        R = R + np.asarray(r); Gs = Gs + np.asarray(g)
    R = R / len(eps); Gs = Gs / len(eps)
    return R, Gs.reshape(len(R), n * 12)
