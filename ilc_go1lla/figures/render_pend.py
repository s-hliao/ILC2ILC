"""(12-18) Render the pendulum walker on a course: nominal pole, the trained network, 1x speed, side-tracking camera, pole angle text.
    MUJOCO_GL=egl python figures/render_pend.py PARAMS COURSE OUT.mp4 [SECONDS]"""
import os, sys, json, math, subprocess, numpy as np, mujoco
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from ilc_go1lla import goalstage as GS, pendwalk as PW, pendstage as PS
P, CF, OUT = sys.argv[1:4]; SEC = float(sys.argv[4]) if len(sys.argv) > 4 else 15.0
FF = '/home/henry/miniconda3/envs/f1t/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2'
wk = PS.PendChainWalker(P, PW.PendCfg())
C = json.load(open(CF)); G = np.asarray(C['goals'], np.float32)
st = np.array([C['start'][0], C['start'][1], math.radians(C['start'][2])], np.float32)
prev = np.concatenate([[st[:2]], G[:-1]]); bud = np.array([GS.goal_budget_steps(np.linalg.norm(g - p), 3.0) for g, p in zip(G, prev)])
n = int(SEC / 0.02); o = wk.rollout_chain(G, bud, st, n)
m = wk.env.mj_model; d = mujoco.MjData(m); W, H = 960, 540
ren = mujoco.Renderer(m, H, W); cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE; cam.distance, cam.elevation = 2.2, -15
proc = subprocess.Popen([FF, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', '50', '-i', '-',
                         '-vcodec', 'libx264', '-pix_fmt', 'yuv420p', OUT], stdin=subprocess.PIPE)
for k in range(n):
    d.qpos[:3], d.qpos[3:7], d.qpos[7:19], d.qpos[19] = o['p'][k], o['quat'][k], o['qj'][k], o['th'][k]
    mujoco.mj_forward(m, d)
    yaw = math.atan2(2 * (o['quat'][k][0] * o['quat'][k][3]), 1 - 2 * o['quat'][k][3] ** 2)
    cam.lookat[:] = [o['p'][k][0], o['p'][k][1], 0.35]; cam.azimuth = math.degrees(yaw) + 90   # side view: the fore/aft swing is visible
    ren.update_scene(d, cam)
    ren.scene.ngeom < ren.scene.maxgeom and mujoco.mjv_initGeom(ren.scene.geoms[ren.scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [0.05, 0, 0],
        np.array([*G[min(int(o['gi'][k]), len(G) - 1)], 0.05]), np.eye(3).ravel(), np.array([0.1, 0.8, 0.1, 1], np.float32))
    ren.scene.ngeom += 1
    proc.stdin.write(ren.render().tobytes())
proc.stdin.close(); proc.wait()
th = np.degrees(o['th']); on = np.abs(th) > 9.5
print(f'{OUT}: {n * 0.02:.0f} s, goals reached {int(o["reach"].sum())}, pole rms {np.sqrt(np.mean(th ** 2)):.1f} deg, on a stop {100 * on.mean():.1f}% of the time')
