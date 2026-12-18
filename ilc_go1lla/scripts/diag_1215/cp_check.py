import sys, json, math, pickle, numpy as np, jax
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from ilc_go1lla import goalstage as GS, srb as S
from zeroshot_cases import parse_case
import mujoco
from ilc_go1lla.fullbody5 import CP_TAU
P = 'runs/goalwalk/run_full_lambda/lightF_s0.pkl'
real = GS.ChainSimWalker(P, 'run', **parse_case(sys.argv[1])); KIN = S.LegKin(real.env.mj_model)
_m = real.env.mj_model; _d = mujoco.MjData(_m); _fs = np.asarray(real.env._feet_site_id)
def cpo(p, q, qj, v):
    _d.qpos[:3] = p; _d.qpos[3:7] = q; _d.qpos[7:] = qj; mujoco.mj_kinematics(_m, _d); mujoco.mj_comPos(_m, _d)
    com = _d.subtree_com[1][:2].copy(); f = _d.site_xpos[_fs, :2].copy(); y = math.atan2(2*(q[0]*q[3]+q[1]*q[2]), 1-2*(q[2]**2+q[3]**2))
    Rt = np.array([[math.cos(y), math.sin(y)], [-math.sin(y), math.cos(y)]]); ff = (f - com) @ Rt.T; x = Rt @ (v[:2] * CP_TAU)
    dx = max(0, x[0] - ff[:, 0].max(), ff[:, 0].min() - x[0]); dy = max(0, x[1] - ff[:, 1].max(), ff[:, 1].min() - x[1]); return math.hypot(dx, dy)

norm_p, pol0 = real.params[0], real.params[1]
def setp(pol):
    real.params = (norm_p, pol) + tuple(real.params[2:]); real._chain = jax.jit(real._rollout_chain, static_argnames=('n', 'hold_n'))
def yaw_of(q): return math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
for name, pk in [x.split('=') for x in sys.argv[3].split(',')]:
    setp(pol0 if pk == 'zs' else pickle.load(open(pk, 'rb'))['pol'])
    VY, VX, FALLVY, NF, NSW = [], [], [], 0, 0
    SWREC = []
    for cf in sys.argv[2].split(','):
        C = json.load(open(cf)); lo_x, hi_x, lo_y, hi_y = C['bounds']; G = np.asarray(C['goals'], np.float32)
        for rep in range(3):
            pose = np.array(C['start'][:3], np.float32); pose[2] = math.radians(C['start'][2])
            jr = np.random.default_rng(10_000 + rep); pose[:2] += jr.uniform(-0.03, 0.03, 2); pose[2] += math.radians(jr.uniform(-3, 3))
            gi0, falls = 0, np.zeros(len(G), int)
            while gi0 < len(G):
                rem = G[gi0:]; prev = np.concatenate([[pose[:2]], rem[:-1]])
                budget = np.array([GS.goal_budget_steps(np.linalg.norm(g - p), 3.0) for g, p in zip(rem, prev)])
                n = int(np.ceil((budget.sum() + 10) / 500) * 500)
                out = real.rollout_chain(rem, budget, pose, n, hold_n=0, seed=rep)
                done = np.where(out['gi'] >= len(rem))[0]; end = int(done[0]) if len(done) else n
                kf = S.fall_index_feet({k: v[:end] for k, v in out.items()}, KIN); stop = int(kf) if kf is not None else end
                q = np.asarray(out['quat'][:stop]); v = np.asarray(out['v'][:stop])
                vb = np.array([np.asarray(S.quat_R(x)).T @ y[:3] for x, y in zip(q, v)]) if stop else np.zeros((0, 3))
                VY.append(vb[:, 1]); VX.append(vb[:, 0])
                gi = np.asarray(out['gi'][:stop]); sw = np.where(np.diff(gi) > 0)[0] + 1; NSW += len(sw)
                pp = np.asarray(out['p'])
                for k0 in sw:
                    if k0 < 16: continue
                    gnew = rem[int(gi[k0])] if int(gi[k0]) < len(rem) else None
                    if gnew is None: continue
                    y = yaw_of(q[k0]); bb = math.atan2(gnew[1] - pp[k0, 1], gnew[0] - pp[k0, 0]) - y; bb = (bb + math.pi) % (2 * math.pi) - math.pi
                    vyp = float(vb[k0 - 15:k0 + 1, 1].mean()); vxp = float(vb[k0 - 15:k0 + 1, 0].mean())
                    fell1 = (stop < end) and (stop - k0) <= 60 and int(out['gi'][stop]) == int(gi[k0])
                    cpm = max(cpo(pp[j], np.asarray(out['quat'][j]), np.asarray(out['qj'][j]), np.asarray(out['v'][j])) for j in range(k0 - 15, k0 + 1))
                    SWREC.append((name, vyp, vxp, math.degrees(bb), bool(fell1), cpm))
                if stop >= end: break
                NF += 1; j = gi0 + int(out['gi'][stop])
                ksw = sw[sw <= stop]; k0 = int(ksw[-1]) if len(ksw) else 0
                FALLVY.append(float(np.abs(vb[max(0, k0 - 15):k0 + 1, 1]).max()) if k0 > 0 else float('nan'))
                falls[j] += 1; qq = out['quat'][stop]
                pose = np.array([*np.clip(out['p'][stop, :2], [lo_x + .15, lo_y + .15], [hi_x - .15, hi_y - .15]), yaw_of(qq)], np.float32)
                gi0 = j + 1 if falls[j] >= 3 else j
    vy = np.abs(np.concatenate(VY)); vx = np.concatenate(VX)
    print(f'{name:8s} |vy| p50 {np.median(vy):.2f} p90 {np.percentile(vy, 90):.2f} share>0.5 {np.mean(vy > 0.5):.1%} | vx p50 {np.median(vx):+.2f} '
          f'| falls {NF} (switches {NSW}) | max|vy| in 0.3 s before the fatal switch: {np.round(FALLVY, 2).tolist()}', flush=True)

    C = np.array([r[5] for r in SWREC]); F = np.array([r[4] for r in SWREC], float)
    for lo, hi in [(0, 0.001), (0.001, 0.03), (0.03, 0.06), (0.06, 9)]:
        m = (C >= lo) & (C < hi)
        print(f'   {name:8s} capture point outside feet (max last 0.3 s) [{lo*100:.1f},{hi*100:.1f}) cm: switches {m.sum():3d}, fell {F[m].mean() if m.any() else float("nan"):.0%}', flush=True)
    W_ = np.concatenate([np.full(1, 0)]); allc = []
    R = np.array([(r[1], r[2], r[3], r[4]) for r in SWREC], dtype=float)
    opp = -R[:, 0] * np.sign(R[:, 2])            # sideways speed AWAY from the new goal's side (m/s)
    for lo, hi in [(-9, 0), (0, 0.3), (0.3, 0.6), (0.6, 9)]:
        m = (opp >= lo) & (opp < hi)
        print(f'   {name:8s} away-speed [{lo:+.1f},{hi:+.1f}) m/s: switches {m.sum():3d}, fell within 1.2 s {R[m, 3].mean() if m.any() else float("nan"):.0%}', flush=True)
    big = np.abs(R[:, 2]) > 110
    for nm_, m in [('turn>110', big), ('turn<=110', ~big)]:
        print(f'   {name:8s} {nm_}: switches {m.sum():3d}, fell {R[m, 3].mean() if m.any() else float("nan"):.0%}', flush=True)
