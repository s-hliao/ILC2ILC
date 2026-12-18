import sys, glob, numpy as np, mujoco
sys.path.insert(0, '.')
m = mujoco.MjModel.from_xml_path  # placeholder
from ilc_go1lla import goalstage as GS
env = GS.GoalSimWalker('runs/goalwalk/run_full_lambda/lightF_s0.pkl', 'run').env
m = env.mj_model; d = mujoco.MjData(m); fs = np.asarray(env._feet_site_id)
# sim standing reference: home keyframe, settle
mujoco.mj_resetDataKeyframe(m, d, 0); d.ctrl[:] = env._default_pose
for _ in range(500): mujoco.mj_step(m, d)
print('SIM standing: foot site z (mm)', np.round(d.site_xpos[fs, 2] * 1000, 1), 'trunk z', round(d.qpos[2], 4))
files = sorted(glob.glob('runs/hw/q1213/LF_book2/walks/walk_*.npz')) + sorted(glob.glob('runs/hw/q1213/STG_LFF_book2/it*/walks/walk_*.npz'))
for f in files[:14]:
    z = np.load(f, allow_pickle=True)
    p, q, qj, v, obs = z['p'], z['quat'], z['qj'], z['v'], z['obs_state']
    sp = np.linalg.norm(v[:, :2], axis=1)
    fzs = []
    for k in range(len(p)):
        d.qpos[:] = np.concatenate([p[k], q[k], qj[k]]); mujoco.mj_kinematics(m, d); fzs.append(d.site_xpos[fs, 2].copy())
    fzs = np.array(fzs) * 1000
    st = np.where(sp[:40] < 0.05)[0]
    srt = np.sort(fzs, 1)
    cg = np.corrcoef(v[5:, 3], obs[5:, 3])[0, 1] if obs.shape[1] > 5 else np.nan
    print(f'{f.split("q1213/")[1]:42s} n {len(p):4d} | standing steps {len(st):2d} feet z {np.round(fzs[st].mean(0),1) if len(st) else "-"} | walking lowest {np.median(srt[40:,0]):.1f} 2nd {np.median(srt[40:,1]):.1f} 3rd {np.median(srt[40:,2]):.1f} | corr(v_wx, obs[3]) {cg:+.2f}')
