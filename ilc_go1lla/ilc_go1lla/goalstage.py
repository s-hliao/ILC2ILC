"""Stage pieces for the GOAL-CONDITIONED walker (2026-11-24): a simulated robot (nominal or perturbed) that walks the goal walker
to a goal and logs the fields srb.make_G reads, the network's goal observation as a JAX function (srb's cmd_fn hook), and the
three row definitions the user asked to compare (srb's row_fn hook):

  time      vs the BASE network's walk to the same goal on the NOMINAL sim robot, at the same time: cross / along (line frame
            of start->goal, / pos_scale), heading (/ yaw_scale), roll, pitch (/ ATT_SCALE)                       -> 5 rows
  progress  vs the same nominal walk at the matched point of its PATH (nearest point, ties broken toward the same time):
            lateral (perpendicular to the path there), heading at that point, time lag at the same progress (/ 0.1 s, weighted
            by the nominal speed there, 0 while the nominal robot stands), roll, pitch                             -> 5 rows
  goal      every window against the FINAL error: position minus the goal (along / across the start->goal line, / pos_scale)
                                                                                                                   -> 2 rows
Start of every walk: the origin, at rest, heading +x; the goal (x, y) is in that frame (any bearing).
"""
import jax
import jax.numpy as jnp
import numpy as np
from mujoco import mjx

from . import goalwalk as GW
from . import walkenv as WE
from .srb import ATT_SCALE, quat_R

DT = 0.02
NRS = dict(time=5, progress=5, goal=2, task=8)


def walk_steps(goal, W=10, extra=4.0):
    """Control steps for one walk: the straight-line time at VMAX + `extra` s, a multiple of W, + 1."""
    t = float(np.linalg.norm(np.asarray(goal)[:2])) / GW.VMAX + extra
    return int(np.ceil(t / DT / W) * W) + 1


class GoalSimWalker:
    def __init__(self, params_path, variant='vel2', cone=None, friction=None, foot_pad=None, **perturb):
        """cone='elliptic' (11-24): MuJoCo's elliptic friction cones (the deployment-foam model: with the default pyramidal cones a
        soft floor holds the feet far more firmly than the real foam; runs/foamfit)."""
        cfg = GW.default_config(variant)
        cfg.noise_config.level = 0.0
        self.env = GW.GoalWalker(config=cfg)
        mm = WE.perturb_model(self.env.mjx_model, **perturb)
        if cone == 'elliptic':
            import mujoco
            mm = mm.replace(opt=mm.opt.replace(cone=int(mujoco.mjtCone.mjCONE_ELLIPTIC)))
        if foot_pad is not None:                                   # (12-13) a hard spacer under one foot: its contact sphere grows by pad m
            import mujoco as _mj
            leg, pad = foot_pad
            gid = _mj.mj_name2id(self.env.mj_model, _mj.mjtObj.mjOBJ_GEOM, leg)
            mm = mm.tree_replace({'geom_size': mm.geom_size.at[gid, 0].add(float(pad))})
        if friction is not None:                                   # (12-13) floor sliding friction (training: 0.6; playground DR U(0.4, 1.0))
            mm = mm.tree_replace({'geom_friction': mm.geom_friction.at[WE.FLOOR, 0].set(float(friction))})
        self.env._mjx_model = mm
        self.params, self.net = WE.load_policy(self.env, params_path)
        self._roll = jax.jit(self._rollout, static_argnames=('n',))

    def _rollout(self, goal, du, key, n):
        env, net, params = self.env, self.net, self.params
        st = env.reset(key)
        qpos = jnp.asarray(env._init_q).at[0:2].set(0.0).at[3:7].set(jnp.array([1.0, 0.0, 0.0, 0.0]))
        data = st.data.replace(qpos=qpos, qvel=jnp.zeros_like(st.data.qvel), ctrl=jnp.asarray(env._default_pose))
        data = mjx.forward(env.mjx_model, data)
        info = dict(st.info, goal=goal, d_prev=jnp.linalg.norm(goal), at_goal=jnp.zeros((), jnp.int32))
        st = st.replace(data=data, info=info)

        def body(st, k):
            q = st.data.qpos
            obs = env._get_obs(st.data, st.info)
            a = WE.policy_apply(net, params, obs) + du[k]
            st2 = env.step(st.replace(obs=obs), a)
            st2.info['goal'] = goal                               # ONE goal per walk (training draws a new one after the hold)
            st2.info['at_goal'] = jnp.zeros((), jnp.int32)
            out = dict(p=q[:3], quat=q[3:7], qj=q[7:], v=st.data.qvel[:6], qd=st.data.qvel[6:], cmd=obs['state'][-3:], a=a,
                       contact=st.info['last_contact'], obs_state=obs['state'], tau=st2.data.actuator_force, q_after=st2.data.qpos[7:])
            return st2, out

        _, out = jax.lax.scan(body, st, jnp.arange(n))
        return out

    def rollout(self, goal, n, du=None, seed=0):
        du = jnp.zeros((n, 12)) if du is None else jnp.asarray(du)
        return jax.tree.map(np.asarray, self._roll(jnp.asarray(goal, jnp.float32)[:2], du, jax.random.PRNGKey(seed), n=n))


def cmd_fn_for(goal):
    """goalwalk.GoalWalker._goal_obs in the walk frame (srb.make_G's cmd_fn)."""
    goal = jnp.asarray(goal, jnp.float32)[:2]

    def f(p, yaw, k):
        dw = goal - p[:2]
        c, s = jnp.cos(yaw), jnp.sin(yaw)
        gb = jnp.array([c * dw[0] + s * dw[1], -s * dw[0] + c * dw[1]])
        d = jnp.linalg.norm(gb)
        gbc = gb * jnp.minimum(1.0, GW.OBS_R / jnp.maximum(d, 1e-6))
        return jnp.array([gbc[0], gbc[1], jnp.where(d > GW.ARRIVE, jnp.arctan2(gb[1], gb[0]), 0.0)])
    return f


def _wrap(x):
    return jnp.arctan2(jnp.sin(x), jnp.cos(x))


def _rpy(R):
    return jnp.arctan2(R[2, 1], R[2, 2]), -jnp.arcsin(jnp.clip(R[2, 0], -1.0, 1.0)), jnp.arctan2(R[1, 0], R[0, 0])


def reference(nom_out):
    """The nominal walk as arrays: p (n, 2), yaw (n,), unit path tangents (n, 2), speed (n,)."""
    p = np.asarray(nom_out['p'][:, :2], np.float32)
    R = np.stack([np.asarray(quat_R(jnp.asarray(q))) for q in nom_out['quat']])
    yaw = np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0])).astype(np.float32)
    dp = np.gradient(p, DT, axis=0)
    sp = np.linalg.norm(dp, axis=1)
    tan = dp / np.maximum(sp, 1e-6)[:, None]
    return dict(p=p, yaw=yaw, tan=tan.astype(np.float32), speed=sp.astype(np.float32), n=len(p))


def row_fn_for(kind, goal, ref=None, pos_scale=0.05, yaw_scale=0.1, lag_scale=0.1, tie_w=0.05):
    if kind == 'task':                                    # (12-13) the training reward's goal / stability terms
        return task_row_fn(goal)
    goal = jnp.asarray(goal, jnp.float32)[:2]
    u = goal / jnp.linalg.norm(goal)
    nrm = jnp.array([-u[1], u[0]])
    if ref is not None:
        P, Y, T, V = (jnp.asarray(ref[k]) for k in ('p', 'yaw', 'tan', 'speed'))
        N = ref['n']
        tref = jnp.arange(N) * DT

    if kind == 'time':
        def f(p, R, t):
            k = jnp.clip(jnp.round(t / DT).astype(jnp.int32), 0, N - 1)
            e = p[:2] - P[k]
            roll, pitch, yaw = _rpy(R)
            return jnp.array([e @ nrm / pos_scale, e @ u / pos_scale, _wrap(yaw - Y[k]) / yaw_scale, roll / ATT_SCALE,
                              pitch / ATT_SCALE])
    elif kind == 'progress':
        def f(p, R, t):
            cost = jnp.sum((P - p[None, :2]) ** 2, 1) + (tie_w * (tref - t)) ** 2
            j = jax.lax.stop_gradient(jnp.argmin(cost))
            e = p[:2] - P[j]
            tj = jnp.where(V[j] > 0.1, T[j], u)                   # the path's direction there (the line while it turns / stands)
            nj = jnp.array([-tj[1], tj[0]])
            roll, pitch, yaw = _rpy(R)
            moving = jnp.minimum(1.0, V[j] / 0.3)
            lag = (t - tref[j] - (e @ tj) / jnp.maximum(V[j], 0.2)) * moving
            return jnp.array([e @ nj / pos_scale, _wrap(yaw - Y[j]) / yaw_scale, lag / lag_scale, roll / ATT_SCALE,
                              pitch / ATT_SCALE])
    elif kind == 'goal':
        def f(p, R, t):
            e = p[:2] - goal
            return jnp.array([e @ u / pos_scale, e @ nrm / pos_scale])
    else:
        raise ValueError(kind)
    return f


# (2026-12-13, user: "the GN step should target the stability and speed of the walker, just like in simulation"; "everything should be
# relevant to the goal, not things we just tacked on") the TASK rows: the walker's own training reward (goalwalk.py vel2 on Playground's
# Go1 joystick), its goal and stability terms only, as Gauss-Newton residuals. Per step (the reward's scale s, tracking sigma 0.25):
#   tracking_lin_vel  s 1.0  exp(-|v_body,xy - v*|^2 / sigma)  -> rows sqrt(s / sigma) (v_body,xy - v*)      v* = GoalWalker._desired
#   tracking_ang_vel  s 0.5  exp(-(w_body,z - w*)^2 / sigma)     -> row  sqrt(s / sigma) (w_body,z - w*)
#   orientation       s -5   |z_axis,xy (world)|^2                -> rows sqrt(5) z_axis,xy
#   lin_vel_z         s -0.5 v_z^2 (world)                        -> row  sqrt(0.5) v_z
#   ang_vel_xy        s -0.05 |w_xy (world)|^2                    -> rows sqrt(0.05) w_xy
# (exp(-e^2/sigma) ~ 1 - e^2/sigma near the target, so the weights come from the reward, not from tuning). No reference trajectory:
# the targets v*, w* are the training's own, computed from the robot's pose and the goal at every step. The gait / regularization
# terms (feet, pose, energy, action rate) are not about the goal and are left out. A fallen walk keeps its rows up to the fall
# (training scores every step until termination): stage_goalwalk*.py / diag use no fall margin for 'task'.
TASK_VMAX = GW.VMAX          # (12-14) the trained variant's top speed; stage scripts set it from --variant ('run_fast': 1.5)
TASK_KERNEL = False         # (12-14) True: tracking rows weighted as the training reward's exp kernel (IRLS); False = quadratic
TASK_SLOW_D = GW.SLOW_D      # (12-13) the trained variant's slow-down distance; stage scripts set it from --variant ('run': ~0 = no taper)


def task_row_fn(goal, sigma=0.25):
    goal = jnp.asarray(goal, jnp.float32)[:2]
    w_lin, w_ang = (1.0 / sigma) ** 0.5, (0.5 / sigma) ** 0.5
    w_ori, w_vz, w_wxy = 5.0 ** 0.5, 0.5 ** 0.5, 0.05 ** 0.5

    def f(p, R, v, w, t):
        yaw = jnp.arctan2(R[1, 0], R[0, 0])
        dw = goal - p[:2]
        c, s_ = jnp.cos(yaw), jnp.sin(yaw)
        gb = jnp.array([c * dw[0] + s_ * dw[1], -s_ * dw[0] + c * dw[1]])
        d = jnp.linalg.norm(gb) + 1e-9
        b = jnp.arctan2(gb[1], gb[0])
        sp = TASK_VMAX * jnp.minimum(1.0, d / TASK_SLOW_D) * (d > GW.ARRIVE)
        wz_star = jnp.clip(GW.K_TURN * b, -GW.WZ_MAX, GW.WZ_MAX) * (d > 2 * GW.ARRIVE)
        vb = R.T @ v
        wb = R.T @ w
        ev = vb[:2] - sp * jnp.array([jnp.cos(b), jnp.sin(b)])
        ew = wb[2] - wz_star
        if TASK_KERNEL:   # (12-14) the training reward's exp(-e^2/sigma) tracking kernel, Gauss-Newton by IRLS (weights at the measured walk)
            k_lin = jax.lax.stop_gradient(jnp.exp(-jnp.sum(ev ** 2) / (2 * sigma)))
            k_ang = jax.lax.stop_gradient(jnp.exp(-ew ** 2 / (2 * sigma)))
        else:             # quadratic surrogate (= the kernel only for small errors)
            k_lin, k_ang = 1.0, 1.0
        return jnp.array([w_lin * k_lin * ev[0], w_lin * k_lin * ev[1], w_ang * k_ang * ew, w_ori * R[0, 2], w_ori * R[1, 2],
                          w_vz * v[2], w_wxy * w[0], w_wxy * w[1]])
    f.needs_vel = True
    return f


# ------------------------------------------------------------------------------------------------------------------------------
# (12-13) CONTINUOUS goal-to-goal walking (user: "just about continuous walking-to-goal behavior ... just like as in drone soccer"):
# one rollout walks a CHAIN of world goals; the next goal is given the step the trunk is within ARRIVE of the current one
# (+ hold_n steps; 0 = switch on reach) or when the goal's step budget runs out (missed). No standing at the goal.
class ChainSimWalker(GoalSimWalker):
    def __init__(self, *args, gyro_delay=0, yaw_bias_deg=0.0, drag_n=0.0, **kw):
        super().__init__(*args, **kw)
        self.gyro_delay = int(gyro_delay)
        self.yaw_bias = float(np.radians(yaw_bias_deg))     # (12-13) heading-sensor bias: body-frame velocity + goal obs rotated by -bias
        self.drag_n = float(drag_n)                         # (12-13) a dragged load: horizontal force on the trunk opposite its velocity
        self._chain = jax.jit(self._rollout_chain, static_argnames=('n', 'hold_n'))

    def _rollout_chain(self, goals, budget, start, du, key, n, hold_n):
        env, net, params = self.env, self.net, self.params
        m = goals.shape[0]
        st = env.reset(key)
        cy, sy = jnp.cos(start[2] / 2), jnp.sin(start[2] / 2)
        qpos = jnp.asarray(env._init_q).at[0:2].set(start[:2]).at[3:7].set(jnp.array([cy, 0.0, 0.0, sy]))
        data = st.data.replace(qpos=qpos, qvel=jnp.zeros_like(st.data.qvel), ctrl=jnp.asarray(env._default_pose))
        data = mjx.forward(env.mjx_model, data)
        info = dict(st.info, goal=goals[0], d_prev=jnp.linalg.norm(goals[0] - start[:2]), at_goal=jnp.zeros((), jnp.int32))
        st = st.replace(data=data, info=info)

        def body(carry, k):
            st, gi, at, ks, gprev = carry
            goal = goals[jnp.minimum(gi, m - 1)]
            st = st.replace(info=dict(st.info, goal=goal))
            q = st.data.qpos
            obs = env._get_obs(st.data, st.info)
            g_now = obs['state'][3:6]
            if self.gyro_delay:                                  # (12-13) the robot's IMU path: the network sees the previous step's gyro
                obs = dict(obs, state=obs['state'].at[3:6].set(gprev))
            if self.yaw_bias:                                    # the robot thinks it faces yaw + bias: body-frame vectors rotate by -bias
                cb, sb = np.cos(self.yaw_bias), np.sin(self.yaw_bias)
                Rb = jnp.array([[cb, sb], [-sb, cb]])
                sv = obs['state']
                brg = sv[-1]
                sv = sv.at[0:2].set(Rb @ sv[0:2]).at[-3:-1].set(Rb @ sv[-3:-1]).at[-1].set(
                    jnp.where(brg != 0.0, jnp.arctan2(jnp.sin(brg - self.yaw_bias), jnp.cos(brg - self.yaw_bias)), 0.0))
                obs = dict(obs, state=sv)
            a = WE.policy_apply(net, params, obs) + du[k]
            stp = st
            if self.drag_n:
                vxy = st.data.qvel[0:2]
                f = -self.drag_n * vxy / jnp.maximum(jnp.linalg.norm(vxy), 0.1)
                stp = st.replace(data=st.data.replace(xfrc_applied=st.data.xfrc_applied.at[WE.TORSO, 0:2].set(f)))
            st2 = env.step(stp.replace(obs=obs), a)
            st2.info['goal'] = goal
            st2.info['at_goal'] = jnp.zeros((), jnp.int32)
            d = jnp.linalg.norm(goal - st2.data.qpos[:2])
            at2 = jnp.where(d < ARRIVE_, at + 1, 0)
            reach = at2 > hold_n
            tmo = ks + 1 >= budget[jnp.minimum(gi, m - 1)]
            sw = reach | tmo
            out = dict(p=q[:3], quat=q[3:7], qj=q[7:], v=st.data.qvel[:6], qd=st.data.qvel[6:], cmd=obs['state'][-3:], a=a,
                       contact=st.info['last_contact'], obs_state=obs['state'], tau=st2.data.actuator_force, q_after=st2.data.qpos[7:],
                       gi=gi, reach=reach, tmo=tmo & ~reach)
            return (st2, gi + sw.astype(jnp.int32), jnp.where(sw, 0, at2), jnp.where(sw, 0, ks + 1), g_now), out

        z = jnp.zeros((), jnp.int32)
        _, out = jax.lax.scan(body, (st, z, z, z, jnp.zeros(3)), jnp.arange(n))
        return out

    def rollout_chain(self, goals, budget, start, n, du=None, hold_n=0, seed=0):
        """goals (m, 2) world, budget (m,) steps per goal, start (x, y, yaw). out['gi'][k] = the goal index active at step k
        (m = all done), out['reach'][k] / out['tmo'][k] = goal reached / timed out at the end of step k."""
        du = jnp.zeros((n, 12)) if du is None else jnp.asarray(du)
        return jax.tree.map(np.asarray, self._chain(jnp.asarray(goals, jnp.float32), jnp.asarray(budget, jnp.int32),
                                                    jnp.asarray(start, jnp.float32), du, jax.random.PRNGKey(seed), n=n, hold_n=hold_n))


from .goalwalk import ARRIVE as ARRIVE_  # noqa: E402


def goal_budget_steps(dist, extra=3.0):
    """Steps a goal gets before it counts as missed: straight-line time at VMAX + extra s."""
    return int(np.ceil((float(dist) / GW.VMAX + extra) / DT))
