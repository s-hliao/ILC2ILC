"""(12-15 23:10, user) Fit the SIM payload stand-in to the hardware walks: one policy step (20 ms, logged action, MuJoCo CPU) from every
logged state (trunk height fixed to the model floor), predicted vs logged next trunk velocity (world linear, body angular).
Grid over payload mass / sideways / vertical offset / floor friction (elliptic cones, as the sim payload case). Control: NF_bare."""
import sys, glob, json, itertools, numpy as np, mujoco
from multiprocessing import Pool
sys.path.insert(0, '.')
from ilc_go1lla import goalstage as GS, fullbody as FB, srb as S
nom = GS.GoalSimWalker('runs/goalwalk/run_full_lambda/lightF_s0.pkl', 'run')
M0 = nom.env.mj_model; FS = np.asarray(nom.env._feet_site_id); Q0 = np.asarray(nom.env._default_pose)
SCALE = float(nom.env._config.action_scale); NS = int(nom.env.n_substeps); KIN = S.LegKin(M0)
def load(pattern):
    X = []
    for f in sorted(set(glob.glob(pattern))):
        z = np.load(f, allow_pickle=True); meta = json.loads(str(z['meta'])); ab = meta.get('abort')
        if ab and ab['reason'].startswith('mocap stale'): continue
        n = len(z['p']); kf = S.fall_index_feet(dict(p=z['p'], quat=z['quat'], qj=z['qj']), KIN)
        if ab: kf = ab['step'] if kf is None else min(kf, ab['step'])
        stop = (kf - 15) if kf is not None else n - 1
        meas = dict(qpos=np.concatenate([z['p'], z['quat'], z['qj']], 1).astype(np.float64))
        meas, _ = FB.height_fix(meas, M0, FS)
        qv = np.concatenate([z['v'], z['qd']], 1).astype(np.float64)
        for k in range(5, max(5, stop), 3):
            X.append((meas['qpos'][k], qv[k], z['a'][k].astype(np.float64), qv[k + 1][:6]))
    return X
def model_for(mp, dy, dz, mu):
    m = mujoco.MjModel.from_xml_string('') if False else None
    m = M0.__copy__() if hasattr(M0, '__copy__') else None
    import copy; m = copy.deepcopy(M0)
    m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    m.geom_friction[0, 0] = mu
    if mp > 0:
        T = 1; M = m.body_mass[T]; c = m.body_ipos[T].copy(); r = c + np.array([0.0, dy, dz]); cn = (M * c + mp * r) / (M + mp); d = r - cn; dc = cn - c
        dI = mp * np.array([d[1]**2 + d[2]**2, d[0]**2 + d[2]**2, d[0]**2 + d[1]**2]) + M * np.array([dc[1]**2 + dc[2]**2, dc[0]**2 + dc[2]**2, dc[0]**2 + dc[1]**2])
        m.body_mass[T] = M + mp; m.body_ipos[T] = cn; m.body_inertia[T] = m.body_inertia[T] + dI
    return m
def err(args):
    (mp, dy, dz, mu), X = args
    m = model_for(mp, dy, dz, mu); d = mujoco.MjData(m); E = []
    for qp, qv, a, nxt in X:
        d.qpos[:] = qp; d.qvel[:] = qv; d.ctrl[:] = Q0 + SCALE * a
        for _ in range(NS): mujoco.mj_step(m, d)
        E.append(d.qvel[:6] - nxt)
    E = np.array(E); return (mp, dy, dz, mu), np.sqrt(np.mean(E ** 2, 0))
if __name__ == '__main__':
    print('nominal floor friction', M0.geom_friction[0, 0], 'trunk mass', M0.body_mass[1], flush=True)
    sets = dict(payload=load('runs/hw/q1213/LF_book2*/walks/*.npz') + load('runs/hw/q1213/STG_LFF_book2/it*/walks/*.npz'),
                bare=load('runs/hw/q1213/NF_bare/walks/*.npz'))
    print({k: len(v) for k, v in sets.items()}, 'steps', flush=True)
    grid = [(0.0, 0.0, 0.0, mu) for mu in (0.4, 0.6, 1.0)] + [(mp, dy, dz, mu) for mp, dy, dz, mu in itertools.product((0.75, 1.5, 2.25), (-0.1, 0.0, 0.1, 0.2, 0.3, 0.4), (0.05, 0.15), (0.4, 0.6, 1.0))]
    for name, X in sets.items():
        with Pool(12) as pool: res = pool.map(err, [(g, X) for g in grid])
        sc = sorted(res, key=lambda r: r[1][3] ** 2 + r[1][4] ** 2)          # roll/pitch-rate prediction error (payload-sensitive)
        print(f'== {name}: best 6 by roll/pitch-rate error (rad/s) | linvel err (m/s)', flush=True)
        for g, e in sc[:6]: print(f'   payload {g[0]:.2f} kg dy {g[1]:+.2f} dz {g[2]:.2f} mu {g[3]:.1f}: wx {e[3]:.3f} wy {e[4]:.3f} wz {e[5]:.3f} | v {e[0]:.3f} {e[1]:.3f} {e[2]:.3f}', flush=True)
        for g, e in res:
            if g == (0.0, 0.0, 0.0, 1.0) or g == (1.5, 0.4, 0.15, 0.6) or g == (2.25, 0.4, 0.15, 0.6): print(f'   ref {g}: wx {e[3]:.3f} wy {e[4]:.3f} | v {e[0]:.3f} {e[1]:.3f} {e[2]:.3f}', flush=True)
