import sys, glob, json, math, numpy as np, mujoco
sys.path.insert(0, '.'); sys.path.insert(0, 'hw')
from ilc_go1lla import srb as S, goalstage as GS
nom = GS.GoalSimWalker('runs/goalwalk/run_full_lambda/lightF_s0.pkl', 'run')
m = nom.env.mj_model; d = mujoco.MjData(m); fs = np.asarray(nom.env._feet_site_id); KIN = S.LegKin(m)
TAU = math.sqrt(0.28 / 9.81)
def cpo(p, q, qj, v):
    d.qpos[:3] = p; d.qpos[3:7] = q; d.qpos[7:] = qj; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
    com = d.subtree_com[1][:2].copy(); f = d.site_xpos[fs, :2].copy(); y = math.atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]**2+q[3]**2))
    Rt = np.array([[math.cos(y), math.sin(y)], [-math.sin(y), math.cos(y)]]); ff = (f - com) @ Rt.T; x = Rt @ (v[:2] * TAU)
    dx = max(0, x[0] - ff[:, 0].max(), ff[:, 0].min() - x[0]); dy = max(0, x[1] - ff[:, 1].max(), ff[:, 1].min() - x[1]); return math.hypot(dx, dy)
files = sorted(set(glob.glob('runs/hw/q1213/*book2*/walks/*.npz') + glob.glob('runs/hw/q1213/*book2*/it*/walks/*.npz')))
rec, nf_total, notes = [], 0, []
for f in files:
    z = np.load(f, allow_pickle=True); meta = json.loads(str(z['meta']))
    ab = meta.get('abort')
    if ab and ab['reason'].startswith('mocap stale'): continue
    p, q, qj, v = z['p'], z['quat'], z['qj'], z['v']
    out = dict(p=p, quat=q, qj=qj); kf = S.fall_index_feet(out, KIN)
    if ab: kf = ab['step'] if kf is None else min(kf, ab['step'])
    ev = [e['step'] + 1 for e in meta.get('events', [])]
    if kf is not None: nf_total += 1
    for k0 in ev:
        if k0 < 16 or (kf is not None and k0 > kf): continue
        nxt = [e for e in ev if e > k0]; end = nxt[0] if nxt else len(p)
        fell = kf is not None and k0 <= kf < end and kf - k0 <= 60
        c = max(cpo(p[j], q[j], qj[j], v[j]) for j in range(k0 - 15, k0 + 1))
        rec.append((c, fell, f.split('q1213/')[1], k0))
C = np.array([r[0] for r in rec]); F = np.array([r[1] for r in rec], float)
print(f'hardware payload walks: {len(files)} files, {len(rec)} goal switches, {int(F.sum())} falls within 1.2 s of a switch ({nf_total} walks ended in a fall)')
for lo, hi in [(0, 0.001), (0.001, 0.03), (0.03, 0.06), (0.06, 9)]:
    mm = (C >= lo) & (C < hi)
    print(f'  capture point outside feet (max last 0.3 s) [{lo*100:.1f},{hi*100:.1f}) cm: switches {mm.sum():3d}, fell {F[mm].mean() if mm.any() else float("nan"):.0%}')
print('  falls:', [(round(r[0]*100, 1), r[2], r[3]) for r in rec if r[1]])
print('  v shape', z['v'].shape)
