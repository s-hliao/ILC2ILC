import sys, numpy as np, mujoco
sys.path.insert(0, '.')
from ilc_go1lla import goalstage as GS
nom = GS.GoalSimWalker('runs/goalwalk/run_full_lambda/lightF_s0.pkl', 'run')
m = nom.env.mj_model; d = mujoco.MjData(m); fs = np.asarray(nom.env._feet_site_id)
Z, C = [], []
for b in np.linspace(-180, 150, 12):
    g = np.array([1.5 * np.cos(np.radians(b)), 1.5 * np.sin(np.radians(b))], np.float32)
    o = nom.rollout(g, 150)
    for k in range(len(o['a'])):
        d.qpos[:3] = o['p'][k]; d.qpos[3:7] = o['quat'][k]; d.qpos[7:] = o['qj'][k]; mujoco.mj_kinematics(m, d)
        Z.append(d.site_xpos[fs, 2].copy()); C.append(np.asarray(o['contact'][k], float))
Z, C = np.array(Z), np.array(C)
print('sim contact fraction', C.mean(0).round(2), '| foot z in contact p50/p95', np.percentile(Z[C > .5], [50, 95]).round(4), 'swing p5/p50', np.percentile(Z[C < .5], [5, 50]).round(4))
for th in [0.020, 0.022, 0.025, 0.028, 0.030, 0.035]:
    print(f'th {th:.3f}: agreement {np.mean((Z < th) == (C > .5)):.3f}')
