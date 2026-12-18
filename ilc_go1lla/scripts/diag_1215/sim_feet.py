import sys, json, numpy as np, mujoco
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from ilc_go1lla import goalstage as GS
from zeroshot_cases import parse_case
real = GS.ChainSimWalker('runs/goalwalk/run_full_lambda/lightF_s0.pkl', 'run', **parse_case('fricE:0.6,1.8,0.4,0.10'))
env = GS.GoalSimWalker('runs/goalwalk/run_full_lambda/lightF_s0.pkl', 'run').env
m = env.mj_model; d = mujoco.MjData(m); fs = np.asarray(env._feet_site_id)
C = json.load(open('courses/room_c0.json')); G = np.asarray(C['goals'], np.float32); st = np.array(C['start'][:3], np.float32)
o = real.rollout_chain(G, np.array([GS.goal_budget_steps(1.5, 3.0)] * len(G)), st, 400, hold_n=0, seed=0)
fz = []
for k in range(400):
    d.qpos[:] = np.concatenate([o['p'][k], o['quat'][k], o['qj'][k]]); mujoco.mj_kinematics(m, d); fz.append(d.site_xpos[fs, 2].copy())
srt = np.sort(np.array(fz) * 1000, 1)[40:]
print('SIM walking feet z (mm) median lowest/2nd/3rd/4th', np.round(np.median(srt, 0), 1), '| gap 2nd-lowest median', round(float(np.median(srt[:, 1] - srt[:, 0])), 1),
      'p90', round(float(np.percentile(srt[:, 1] - srt[:, 0], 90)), 1))
np.save(sys.argv[1], np.array(fz))
