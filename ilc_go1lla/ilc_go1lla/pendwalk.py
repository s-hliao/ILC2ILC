"""(2026-12-18, user) Goal walker CARRYING A FORE/AFT INVERTED PENDULUM: a pole hinged on top of the trunk about the body y-axis.

The robot must keep the pole up while it walks goal to goal (goalwalk.GoalWalker task, unchanged). The pole is part of the TASK
(nominal pole in training); a hardware pole of different mass / length / pivot friction is the sim-to-real gap.

Geometry (PendCfg):
  - pivot at the top of the trunk collision box (z = +0.06 m in the trunk frame), x = 0;
  - pole = a thin rod (m_rod) from the pivot to a tip mass (m_tip) at length L. L <= 0.40 m: the Go1's standing height
    (Unitree spec 645 x 280 x 400 mm), as asked;
  - hard stops at +-theta_max = 10 deg. Recoverable from a stop: a rigid pendulum on a pivot that accelerates horizontally at a
    has  I * theta'' = m * l_c * (g sin(theta) - a cos(theta)),  so it leaves the stop only if a > g tan(theta_max), whatever its
    mass distribution. g tan(10 deg) = 1.73 m/s^2; the real Go1 reaches 2.07 / 2.68 / 3.87 m/s^2 (p90 / p95 / p99, 0.2 s-averaged
    horizontal trunk acceleration, 19k mocap samples, 12-13 hardware walks): a 2.2x margin at p99.
  - no collisions (the pole stays within +-10 deg of the trunk normal).
  - +theta = the tip forward (rotation about +y).

Observation: the 48-dim walker state with [theta, theta_dot] inserted BEFORE the last 3 entries (the goal), so 'state'[-3:] stays
the goal and 'state'[3:6] the gyro (goalstage conventions). Noise on theta / theta_dot as the joint-angle / joint-velocity noise.

Reward: the walker's terms (unchanged) + pole terms:  pole = (theta / theta_max)^2,  pole_stop = 1 on a stop (|theta| > 0.95 max).
Resets: theta ~ U(-theta_max, theta_max), theta_dot ~ U(-0.5, 0.5): episodes start ON the stops too (recovery is trained).
Termination: the robot's (upside down), unchanged; a pole on its stop is a fault to recover from, not a termination.

Index safety: Playground's Go1 code slices qpos[7:] / qvel[6:] / jnt_range[1:] as the 12 leg joints. The pole joint is the LAST
joint (qpos[19], qvel[18]); every inherited method gets a legs-only VIEW of the data (qpos[:19], qvel[:18]).
"""
import dataclasses

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from mujoco import mjx
from mujoco.mjx._src import math as pg_math
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.go1 import base as go1_base
from mujoco_playground._src.locomotion.go1 import go1_constants as consts

from . import goalwalk as GW

NQ_LEGS, NV_LEGS = 19, 18


@dataclasses.dataclass(frozen=True)
class PendCfg:
    L: float = 0.40                 # pivot -> tip mass (m); <= Go1 standing height
    m_tip: float = 0.30             # kg
    m_rod: float = 0.05             # kg, uniform rod
    r_tip: float = 0.025            # m (visual / inertia only)
    damping: float = 0.005          # N m s / rad at the pivot (bearing)
    frictionloss: float = 0.0       # N m (pivot dry friction)
    theta_max_deg: float = 10.0     # hard stops (see module docstring)
    pivot: tuple = (0.0, 0.0, 0.06)


def default_config(variant='run'):
    cfg = GW.default_config(variant)
    sc = cfg.reward_config.scales
    sc.pole = -2.0
    sc.pole_stop = -2.0
    return cfg


def build_model(pend: PendCfg, assets):
    spec = mujoco.MjSpec.from_file(consts.task_to_xml('flat_terrain').as_posix(), assets=assets)
    trunk = spec.body('trunk')
    b = trunk.add_body(name='pole', pos=list(pend.pivot))
    th = np.radians(pend.theta_max_deg)
    b.add_joint(name='pole_hinge', type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], range=[-th, th],
                limited=mujoco.mjtLimited.mjLIMITED_TRUE, damping=pend.damping, frictionloss=pend.frictionloss, armature=0.0)
    b.add_geom(name='pole_rod', type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0, 0, 0, pend.L], size=[0.006, 0, 0],
               mass=pend.m_rod, contype=0, conaffinity=0, group=2, rgba=[0.8, 0.8, 0.8, 1])
    b.add_geom(name='pole_tip', type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=[0, 0, pend.L], size=[pend.r_tip, 0, 0],
               mass=pend.m_tip, contype=0, conaffinity=0, group=2, rgba=[0.9, 0.2, 0.2, 1])
    for k in spec.keys:                                    # keyframes: the pole upright
        k.qpos = list(k.qpos) + [0.0]
    return spec.compile()


def _legs(data):
    return data.replace(qpos=data.qpos[:NQ_LEGS], qvel=data.qvel[:NV_LEGS])


class PendWalker(GW.GoalWalker):

    def __init__(self, config=None, pend: PendCfg = PendCfg(), config_overrides=None):
        config = default_config('run') if config is None else config
        mjx_env.MjxEnv.__init__(self, config, config_overrides)     # Go1Env.__init__ with a built model instead of the xml file
        self.pend = pend
        self._model_assets = go1_base.get_assets()
        self._mj_model = build_model(pend, self._model_assets)
        self._mj_model.opt.timestep = self._config.sim_dt
        self._mj_model.opt.ccd_iterations = 20
        self._mj_model.dof_damping[6:NV_LEGS] = config.Kd             # leg PD (the pole keeps its own damping)
        self._mj_model.actuator_gainprm[:, 0] = config.Kp
        self._mj_model.actuator_biasprm[:, 1] = -config.Kp
        self._mj_model.vis.global_.offwidth = 3840
        self._mj_model.vis.global_.offheight = 2160
        self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)
        self._xml_path = consts.task_to_xml('flat_terrain').as_posix()
        self._imu_site_id = self._mj_model.site('imu').id
        self._feet_floor_found_sensor = [self._mj_model.sensor(f'{g}_floor_found').id for g in consts.FEET_GEOMS]
        self._post_init()
        self._init_q_full = self._init_q                              # (20,) with the pole
        self._init_q = self._init_q[:NQ_LEGS]
        self._default_pose = self._default_pose[:12]
        self._lowers, self._uppers = self._lowers[:12], self._uppers[:12]
        self._soft_lowers, self._soft_uppers = self._soft_lowers[:12], self._soft_uppers[:12]
        self._th_max = float(np.radians(pend.theta_max_deg))
        self._pole_body = self._mj_model.body('pole').id

    # ---- pole state ----
    @staticmethod
    def pole(data):
        return data.qpos[NQ_LEGS], data.qvel[NV_LEGS]

    # ---- reset: Playground's Joystick.reset (copied: it builds data from the 19-dim leg pose) + GoalWalker.reset, with the pole ----
    def reset(self, rng):
        rng, k_xy, k_yaw, k_v, k_pole, k_goal = jax.random.split(rng, 6)
        qpos = self._init_q_full
        qpos = qpos.at[0:2].set(qpos[0:2] + jax.random.uniform(k_xy, (2,), minval=-0.5, maxval=0.5))
        yaw = jax.random.uniform(k_yaw, (1,), minval=-3.14, maxval=3.14)
        qpos = qpos.at[3:7].set(pg_math.quat_mul(qpos[3:7], pg_math.axis_angle_to_quat(jp.array([0, 0, 1]), yaw)))
        qvel = jp.zeros(self.mjx_model.nv).at[0:6].set(jax.random.uniform(k_v, (6,), minval=-0.5, maxval=0.5))
        kp1, kp2 = jax.random.split(k_pole)                   # the pole anywhere between its stops (recovery is part of the task)
        qpos = qpos.at[NQ_LEGS].set(jax.random.uniform(kp1, minval=-self._th_max, maxval=self._th_max))
        qvel = qvel.at[NV_LEGS].set(jax.random.uniform(kp2, minval=-0.5, maxval=0.5))
        data = mjx_env.make_data(self.mj_model, qpos=qpos, qvel=qvel, ctrl=qpos[7:NQ_LEGS], impl=self.mjx_model.impl.value,
                                 naconmax=self._config.naconmax, njmax=self._config.njmax)
        data = mjx.forward(self.mjx_model, data)
        nu = self.mjx_model.nu
        info = dict(rng=rng, command=jp.zeros(3), steps_until_next_cmd=jp.array(10 ** 6, jp.int32), last_act=jp.zeros(nu),
                    last_last_act=jp.zeros(nu), feet_air_time=jp.zeros(4), last_contact=jp.zeros(4, dtype=bool), swing_peak=jp.zeros(4),
                    steps_until_next_pert=jp.array(10 ** 6, jp.int32), pert_duration_seconds=jp.zeros(()), pert_duration=jp.array(0, jp.int32),
                    steps_since_last_pert=0, pert_steps=0, pert_dir=jp.zeros(3), pert_mag=jp.zeros(()))
        assert not self._config.pert_config.enable, 'kicks are not set up in PendWalker.reset'
        metrics = {f'reward/{k}': jp.zeros(()) for k in self._config.reward_config.scales.keys()}
        metrics['swing_peak'] = jp.zeros(())
        # GoalWalker.reset
        info['goal'] = self._new_goal(k_goal, data.qpos[:2])
        info['at_goal'] = jp.zeros((), jp.int32)
        info['hold_n'] = self._hold_n(jax.random.fold_in(k_goal, 3))
        info['d_prev'] = jp.linalg.norm(info['goal'] - data.qpos[:2])
        info['command'] = self._desired(data, info)
        metrics['dist'] = info['d_prev']
        metrics['goals_reached'] = jp.zeros(())
        reward, done = jp.zeros(2)
        return mjx_env.State(data, self._get_obs(data, info), reward, done, metrics, info)

    # ---- observation ----
    def _get_obs(self, data, info):
        o = super()._get_obs(_legs(data), info)
        th, thd = self.pole(data)
        lvl = self._config.noise_config.level
        info['rng'], k1, k2 = jax.random.split(info['rng'], 3)
        th_n = th + (2 * jax.random.uniform(k1) - 1) * lvl * self._config.noise_config.scales.joint_pos
        thd_n = thd + (2 * jax.random.uniform(k2) - 1) * lvl * self._config.noise_config.scales.joint_vel
        s = o['state']
        state = jp.concatenate([s[:-3], jp.array([th_n, thd_n]), s[-3:]])
        priv = jp.concatenate([state, o['privileged_state'][s.shape[0]:], jp.array([th, thd])])
        return dict(o, state=state, privileged_state=priv)

    # ---- reward / termination ----
    def _get_reward(self, data, action, info, metrics, done, first_contact, contact):
        r = super()._get_reward(_legs(data), action, info, metrics, done, first_contact, contact)
        th, _ = self.pole(data)
        r['pole'] = (th / self._th_max) ** 2
        r['pole_stop'] = (jp.abs(th) > 0.95 * self._th_max).astype(jp.float32)
        return r

    def _get_termination(self, data):
        return super()._get_termination(_legs(data))
