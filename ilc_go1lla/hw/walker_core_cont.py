"""(2026-12-13) CONTINUOUS goal-to-goal walking on hardware (user 12-13: "just about continuous walking-to-goal behavior ... just like
as in drone soccer"). One controller walks a CHAIN of goals without stopping, as the sim does (ilc_go1lla goalstage.ChainSimWalker,
scoring/course_eval_multi.py):
  - the walk frame = the start pose, not turned (as walker_core_goal); the goals are given in that frame;
  - the network sees goal j; the step the trunk is within ARRIVE of it (switch on reach, no hold) goal j+1 is given;
  - goal j gets |g_j - g_{j-1}| / VMAX + EXTRA s (from the step it was given); then it is MISSED and goal j+1 is given;
  - after the last goal: the network stands POST_S s at it, then the standing controller SETTLE s, then 'done';
  - aborts exactly as walker_core_goal (tilt / trunk drop / mocap stale / bounds).
Logged per step: 'gi' (the goal index the network saw); meta['events'] = [{gi, result: reached|missed, step, t}], meta['goals'].
"""
import math

import numpy as np

import walker_core_m1121 as C
import walker_core_goal as CG

EXTRA = 3.0                                             # s per goal beyond the straight-line time at VMAX (sim: --extra 3)


class ChainWalkController(CG.GoalWalkController):
    def __init__(self, policy, goals, extra=EXTRA, post_s=None, **kw):
        goals = [np.asarray(g, float)[:2] for g in goals]
        super().__init__(policy, goals[0], **kw)
        self.goals, self.gi, self.k_sw = goals, 0, 0
        self.post_s = CG.POST_S if post_s is None else float(post_s)   # (12-13) 0 for the run nets: stand controller at the last goal
        prev = [np.zeros(2)] + goals[:-1]
        self.budget = [float(np.linalg.norm(g - p)) / CG.VMAX + extra for g, p in zip(goals, prev)]
        # upper bound of the walking time: each goal's timeout runs on whole steps (ceil(budget / DT)), so the plain sum of the budgets
        # ended the walk ~0.1 s before the last goal's budget when every goal timed out (chain test 12-13) -> step-quantized sum + 2 DT
        self.t_sw = (sum(math.ceil(b / C.DT - 1e-9) for b in self.budget) + 2) * C.DT
        self.n = self.n_max = int(round((self.t_sw + self.post_s + CG.SETTLE) / C.DT))
        self.meta.update(kind='chain', goals=[g.tolist() for g in goals], budget_s=[round(b, 2) for b in self.budget], arrive=CG.ARRIVE,
                         hold_s=0.0, events=[])

    def step(self, p_w, R_w, v_body, gyro, q, dq, tau, foot_force, pose_age, **extra):
        if self.frame is None:
            self.th = C.yaw_of_R(R_w)
            self.frame = C.WalkFrame(p_w, C.yaw_of_R(R_w), 0.0)
            self.log = C.WalkLog(self.goals[-1], self.frame, self.meta)
            self.z0 = float(p_w[2])
        if self.k >= self.n:
            return C.motor_targets(np.zeros(12)), 'done'
        p, R = self.frame.pos(p_w), self.frame.rot(R_w)
        t = self.k * C.DT
        reason = None
        if pose_age > self.max_pose_age:
            reason = f'mocap stale {pose_age:.3f} s'
        elif C.tilt_deg(R) > self.max_tilt:
            reason = f'tilt {C.tilt_deg(R):.0f} deg'
        elif self.z0 - p_w[2] > self.max_drop:
            reason = f'trunk {100 * (self.z0 - p_w[2]):.0f} cm below its start height'
        elif self.bounds is not None and not (self.bounds[0] <= p_w[0] <= self.bounds[1] and self.bounds[2] <= p_w[1] <= self.bounds[3]):
            reason = f'left the area at ({p_w[0]:.2f}, {p_w[1]:.2f})'
        m = len(self.goals)
        gi = min(self.gi, m - 1)
        goal = self.goals[gi]
        g = CG.goal_obs(p, C.yaw_of_R(R), goal)
        walking = t < self.t_sw
        obs = C.build_obs(v_body, gyro, R, q, dq, self.last_a, g)
        a = self.pi(obs) if walking else np.zeros(12)
        self.log.add(t=t, p=p, quat=C.R_to_quat(R), qj=q, v=np.r_[R @ np.asarray(v_body), gyro], qd=dq, cmd=g, a=a,
                     contact=(np.asarray(foot_force) > 20.0).astype(float), obs_state=obs, tau_now=tau, foot_force=foot_force,
                     pose_age=pose_age, p_world=p_w, gi=float(self.gi), **extra)
        if reason:
            self.log.meta['abort'] = dict(step=self.k, reason=reason, gi=int(self.gi))
            return C.motor_targets(np.zeros(12)), 'abort: ' + reason
        if walking and self.gi < m:
            res = None
            if np.linalg.norm(goal - p[:2]) < CG.ARRIVE:
                res = 'reached'
            elif (self.k + 1 - self.k_sw) * C.DT >= self.budget[self.gi]:
                res = 'missed'
            if res:
                self.log.meta['events'].append(dict(gi=int(self.gi), result=res, step=int(self.k), t=round(t, 3),
                                                    t_goal=round((self.k + 1 - self.k_sw) * C.DT, 3)))
                print(f'    goal {self.gi + 1}/{m} {res.upper()} after {(self.k + 1 - self.k_sw) * C.DT:.2f} s', flush=True)
                self.gi += 1; self.k_sw = self.k + 1
                if self.gi >= m:                                         # last goal: the network stands POST_S, then SETTLE
                    self.t_sw = t + self.post_s
                    self.n = self.k + 1 + int(round((self.post_s + CG.SETTLE) / C.DT))
                    self.log.meta['arrived'] = dict(step=self.k, t=round(t, 3))
        self.last_a = a
        self.k += 1
        return C.motor_targets(a), ('walk' if walking else 'stand') if self.k < self.n else 'done'
