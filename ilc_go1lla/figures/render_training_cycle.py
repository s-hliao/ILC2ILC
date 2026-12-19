"""(2026-12-06) Video of a walker DistILC stage's TRAINING CYCLE, then its held-out result.

Part 1, practice: every iteration k of the stage run, the network that iteration flew (base for k = 0, else policy_it{k-1}.pkl;
the runs here use --rollback 1e9, so it is always the last refit) walks to ALL of that iteration's practice goals at once (the
same goals the stage drew: default_rng(100 + seed), 8 uniform bearings per iteration, at --dist). One robot per goal, drawn
together from one oblique camera; a robot that falls turns red and freezes, a goal turns bright when its robot arrives. Right
strip: iteration, real walks so far, falls / arrivals this iteration (re-simulated; the run's own log in brackets), and the run's
practice-falls history with a cursor.
Part 2, held-out: the base network (left) vs the final network (right) on --heldout evenly spaced bearings, all at once.
The walks are RE-SIMULATED from the saved networks (sim, same model and start as the stage; vmapped, so a borderline walk can
differ from the run's log; both are shown).

    MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false ~/venvs/pg0/bin/python figures/render_training_cycle.py \
        --run runs/gstage/fromlambda/long2_rmaS_time_s0 --params runs/goalwalk/rmaT2_A3/params.pkl --rma-adapt runs/goalwalk/rmaT2_A3/adapt.pkl \
        --case foamE:0.1,0.05,2.0 --dist 1.0 --seed 0 --speed 4 --out videos/x.mp4
--speed S plays S x real time (every S-th 50 Hz step); --every K shows every K-th iteration (the plot still has all).
"""
import argparse, json, os, pickle, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ilc_go1lla import walkenv as WE, srb as S, goalstage as GS, goalwalk as GW   # noqa: E402
import jax                                             # noqa: E402
import jax.numpy as jnp                                # noqa: E402
import mujoco                                          # noqa: E402
from PIL import Image, ImageDraw, ImageFont            # noqa: E402
from ilc_go1lla.zeroshot_cases import parse_case                  # noqa: E402

FFMPEG = '/home/henry/miniconda3/envs/f1t/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2'
FONT, FONTB = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
ap = argparse.ArgumentParser()
ap.add_argument('--run', required=True)
ap.add_argument('--params', required=True)
ap.add_argument('--rma-adapt', default='', help='RMA student: adaptation module (then the RMA walker is used)')
ap.add_argument('--case', required=True)
ap.add_argument('--variant', default='vel2')
ap.add_argument('--dist', type=float, default=1.0)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--practice', type=int, default=8)
ap.add_argument('--iters', type=int, default=0, help='0 = every saved iteration')
ap.add_argument('--every', type=int, default=1)
ap.add_argument('--speed', type=float, default=1.0)
ap.add_argument('--heldout', type=int, default=24)
ap.add_argument('--label', default='', help='network label, e.g. "RMA student"')
ap.add_argument('--out', required=True)
a = ap.parse_args()
WV, HV = 1280, 720
WMAIN = 900
CP = parse_case(a.case)
foam, payload = CP.get('foam'), CP.get('payload')

if a.rma_adapt:
    from ilc_go1lla import rmasim as RM
    real = RM.RMASimWalker(a.params, a.rma_adapt, 'student', a.variant, **CP)
else:
    real = GS.GoalSimWalker(a.params, a.variant, **CP)
KIN = S.LegKin(real.env.mj_model)
base_params = real.params
NSTEP = GS.walk_steps(np.array([a.dist, 0.0], np.float32))


def _batch(norm, pol, goals):
    old = real.params
    real.params = (norm, pol) + tuple(old[2:])
    try:
        return jax.vmap(lambda g: real._rollout(g, jnp.zeros((NSTEP, 12)), jax.random.PRNGKey(0), NSTEP))(goals)
    finally:
        real.params = old


batch = jax.jit(_batch)


def walks(norm, pol, goals):
    out = jax.tree.map(np.asarray, batch(norm, pol, jnp.asarray(np.stack(goals), jnp.float32)))
    res = []
    for i, g in enumerate(goals):
        o = {k: v[i] for k, v in out.items()}
        kf = S.fall_index_feet(o, KIN)
        end = NSTEP if kf is None else kf
        d = np.linalg.norm(o['p'][:end, :2] - g[:2], axis=1)
        arr = np.where(d < GW.ARRIVE)[0]
        res.append(dict(o=o, g=g, kf=kf, karr=int(arr[0]) if len(arr) else None))
    return res


def goal_at(b):
    return np.array([a.dist * np.cos(np.radians(b)), a.dist * np.sin(np.radians(b))], np.float32)


# the stage's practice goals, iteration by iteration (stage_goalwalk.py: rng_p = default_rng(100 + seed), goals_for(rng_p, practice))
log = [json.loads(l) for l in open(os.path.join(a.run, 'progress.jsonl'))]
its_log = {d['it']: d for d in log if d.get('it', -1) >= 0 and 'practice_falls' in d}
n_saved = len([f for f in os.listdir(a.run) if f.startswith('policy_it')])
NIT = a.iters or n_saved
rng_p = np.random.default_rng(100 + a.seed)
GOALS = [[goal_at(b) for b in rng_p.uniform(-180, 180, a.practice)] for _ in range(NIT)]
evals = {d['it']: d['eval'] for d in log if d.get('eval') and d.get('it', -1) >= 0}
zs_eval = [d for d in log if d.get('kind') == 'eval_zero_shot'][0]['eval']


def policy(k):
    """the network iteration k flew: base for k = 0, else the refit saved after iteration k-1"""
    if k == 0:
        return base_params[0], base_params[1]
    pk = pickle.load(open(os.path.join(a.run, f'policy_it{k - 1}.pkl'), 'rb'))
    return pk['norm'], pk['pol']


# ---- rendering
m = real.env.mj_model
if foam:
    m.geom_rgba[WE.FLOOR] = [0.93, 0.76, 0.42, 1.0]; m.geom_matid[WE.FLOOR] = -1
datas = [mujoco.MjData(m) for _ in range(max(a.practice, a.heldout))]
opt, pert = mujoco.MjvOption(), mujoco.MjvPerturb()
fnt, fntb, fnts, fbig = (ImageFont.truetype(FONT, 18), ImageFont.truetype(FONTB, 24), ImageFont.truetype(FONT, 15),
                         ImageFont.truetype(FONTB, 40))
ren_main = mujoco.Renderer(m, HV - 60, WMAIN, max_geom=20000)
ren_half = mujoco.Renderer(m, HV - 140, WV // 2, max_geom=20000)


def add_geom(scn, typ, size, pos, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], typ, np.asarray(size, float), np.asarray(pos, float), np.eye(3).ravel(),
                        np.asarray(rgba, np.float32))
    scn.ngeom += 1


def scene(ren, W, k, cam, trail=True):
    """all walks of W at step k in one scene"""
    first = True
    for i, w in enumerate(W):
        kk = min(k, w['kf']) if w['kf'] is not None else min(k, NSTEP - 1)
        d = datas[i]
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = w['o']['p'][kk], w['o']['quat'][kk], w['o']['qj'][kk]
        mujoco.mj_kinematics(m, d)
        if first:
            ren.update_scene(d, camera=cam); first = False
            n0 = 0
        else:
            n0 = ren.scene.ngeom
            mujoco.mjv_addGeoms(m, d, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, ren.scene)
        if w['kf'] is not None and k >= w['kf']:
            for j in range(n0, ren.scene.ngeom):
                if int(ren.scene.geoms[j].category) == int(mujoco.mjtCatBit.mjCAT_DYNAMIC):
                    ren.scene.geoms[j].rgba[:] = [0.85, 0.15, 0.15, 1.0]
    scn = ren.scene
    for w in W:
        g = w['g']
        arrived = w['karr'] is not None and k >= w['karr']
        fell = w['kf'] is not None and k >= w['kf']
        col = [0.9, 0.15, 0.15, 0.9] if fell else ([0.1, 0.95, 0.3, 0.95] if arrived else [0.1, 0.6, 0.2, 0.45])
        add_geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [GW.ARRIVE, 0.004, 0], [g[0], g[1], 0.004], col)
        if trail:
            end = min(k, w['kf'] if w['kf'] is not None else k)
            for j in range(0, end, 8):
                add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.008, 0, 0], [w['o']['p'][j, 0], w['o']['p'][j, 1], 0.006], [1.0, 0.5, 0.1, 0.9])
    return ren.render()


def camera(dist, el=-58):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0, 0, 0]
    cam.distance, cam.elevation, cam.azimuth = 3.2 * max(dist, 0.6) + 0.6, el, 90
    return cam


proc = subprocess.Popen([FFMPEG, '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{WV}x{HV}', '-r', '50',
                         '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '21', a.out], stdin=subprocess.PIPE)
emit = lambda im: proc.stdin.write(np.asarray(im.convert('RGB'), np.uint8).tobytes())
hold = lambda im, s: [emit(im) for _ in range(int(50 * s))]


def card(lines, sub=()):
    im = Image.new('RGB', (WV, HV), (24, 24, 28)); dr = ImageDraw.Draw(im); y = 150
    for l in lines:
        dr.text((70, y), l, font=fntb, fill=(255, 255, 255)); y += 38
    y += 14
    for l in sub:
        dr.text((70, y), l, font=fnt, fill=(200, 200, 210)); y += 28
    return im


falls_hist = [its_log[k]['practice_falls'] if k in its_log else None for k in range(NIT)]


def strip(dr, x0, k, W, kstep):
    y = 20
    dr.text((x0, y), f'Iteration {k + 1} of {NIT}', font=fntb, fill=(255, 255, 255)); y += 40
    dr.text((x0, y), f'real practice walks so far: {k * a.practice}', font=fnt, fill=(220, 220, 230)); y += 30
    nf = sum(w['kf'] is not None and kstep >= w['kf'] for w in W)
    na = sum(w['karr'] is not None and kstep >= w['karr'] and w['kf'] is None for w in W)
    lf = its_log.get(k, {}).get('practice_falls')
    dr.text((x0, y), f'this iteration: falls {nf}/{len(W)}' + (f'  (run log {lf})' if lf is not None else ''), font=fnt,
            fill=(255, 120, 120) if nf else (220, 220, 230)); y += 26
    dr.text((x0, y), f'                arrived {na}/{len(W)}', font=fnt, fill=(140, 230, 160)); y += 26
    dr.text((x0, y), f't = {kstep * 0.02:4.1f} s   ({a.speed:g}x real time)', font=fnts, fill=(180, 180, 190)); y += 40
    # practice falls per iteration (the run's log), cursor at k
    dr.text((x0, y), 'practice falls per iteration (run log)', font=fnts, fill=(200, 200, 210)); y += 22
    ph, pw = 150, WV - x0 - 30
    dr.rectangle([x0, y, x0 + pw, y + ph], outline=(90, 90, 100))
    mx = max(1, max(f for f in falls_hist if f is not None) if any(f is not None for f in falls_hist) else 1)
    bw = pw / NIT
    for i, f in enumerate(falls_hist):
        if f is None:
            continue
        h = ph * f / max(mx, a.practice)
        dr.rectangle([x0 + i * bw + 1, y + ph - h, x0 + (i + 1) * bw - 1, y + ph], fill=(230, 90, 90) if i != k else (255, 220, 80))
    dr.line([x0 + (k + 0.5) * bw, y, x0 + (k + 0.5) * bw, y + ph], fill=(255, 220, 80), width=2)
    dr.text((x0, y + ph + 4), f'0..{max(mx, a.practice)} of {a.practice} walks', font=fnts, fill=(160, 160, 170)); y += ph + 36
    # held-out evaluations logged by the run
    dr.text((x0, y), 'held-out evaluation (run log, same 24 goals):', font=fnts, fill=(200, 200, 210)); y += 22
    dr.text((x0, y), f'  zero-shot: falls {zs_eval["falls"]}/{zs_eval["n"]}, arrived {zs_eval["arrived"]}', font=fnts, fill=(220, 220, 230)); y += 20
    for ke in sorted(evals):
        if ke <= k:
            e = evals[ke]
            dr.text((x0, y), f'  after it {ke + 1}: falls {e["falls"]}/{e["n"]}, arrived {e["arrived"]}', font=fnts, fill=(220, 220, 230)); y += 20


what = []
if foam:
    what.append(f'soft foam (tc {foam[0]} s, width {100 * foam[1]:.0f} cm)')
if payload:
    what.append(f'{payload[0]:.2f} kg payload {abs(100 * payload[1]):.0f} cm {"right" if payload[1] < 0 else "left"}')
what = ', '.join(what) or a.case
hold(card([f'Go1 goal walker{" (" + a.label + ")" if a.label else ""} on {what}: the DistILC training cycle (sim)'],
          [f'Each iteration the current network walks to {a.practice} new random goals {a.dist} m away (one robot drawn per goal, all at once);',
           'the stage then takes one Gauss-Newton step on those walks and refits the network. A red robot fell; a bright green goal was reached.',
           f'{NIT} iterations, {NIT * a.practice} real practice walks. Walks are re-simulated from the saved networks. Playback {a.speed:g}x.',
           'After the cycle: the base network vs the final network on held-out goals.']), 7)
cam = camera(a.dist)
for k in range(0, NIT, a.every):
    W = walks(*policy(k), GOALS[k])
    last = max([w['kf'] if w['kf'] is not None else (w['karr'] or 0) + 75 for w in W] + [100])
    last = min(NSTEP, last)
    steps = np.arange(0, last, a.speed).astype(int)
    for ks in steps:
        im = Image.new('RGB', (WV, HV), (24, 24, 28))
        im.paste(Image.fromarray(scene(ren_main, W, ks, cam)), (0, 60))
        dr = ImageDraw.Draw(im)
        dr.text((14, 16), f'Practice walks, iteration {k + 1}', font=fntb, fill=(255, 255, 255))
        strip(dr, WMAIN + 20, k, W, ks)
        emit(im)
    hold(im, 0.4)

# ---- held-out: base vs final, all goals at once
HB = [-180 + 360 * (i + 0.5) / a.heldout for i in range(a.heldout)]
HG = [goal_at(b) for b in HB]
Wz = walks(base_params[0], base_params[1], HG)
pf = pickle.load(open(os.path.join(a.run, f'policy_it{n_saved - 1}.pkl'), 'rb'))
Wf = walks(pf['norm'], pf['pol'], HG)
fz, ff = sum(w['kf'] is not None for w in Wz), sum(w['kf'] is not None for w in Wf)
az = sum(w['karr'] is not None and w['kf'] is None for w in Wz); af = sum(w['karr'] is not None and w['kf'] is None for w in Wf)
hold(card([f'Held-out goals: {a.heldout} bearings, evenly spaced, {a.dist} m'],
          [f'Left: the network before the stage (zero-shot). Right: after {n_saved} iterations ({n_saved * a.practice} practice walks).']), 3)
camh = camera(a.dist, -62)
lastk = min(NSTEP, max([w['kf'] if w['kf'] is not None else (w['karr'] or 0) + 75 for w in Wz + Wf] + [100]))
for ks in np.arange(0, lastk, a.speed).astype(int):
    im = Image.new('RGB', (WV, HV), (24, 24, 28)); dr = ImageDraw.Draw(im)
    for j, (W, lab) in enumerate(((Wz, 'Before the stage (zero-shot)'), (Wf, f'After the stage ({n_saved * a.practice} practice walks)'))):
        im.paste(Image.fromarray(scene(ren_half, W, ks, camh)), (j * WV // 2, 80))
        nf = sum(w['kf'] is not None and ks >= w['kf'] for w in W)
        na = sum(w['karr'] is not None and ks >= w['karr'] and w['kf'] is None for w in W)
        dr.text((j * WV // 2 + 14, 10), lab, font=fntb, fill=(255, 255, 255))
        dr.text((j * WV // 2 + 14, 44), f'falls {nf}/{a.heldout}   arrived {na}/{a.heldout}   t = {ks * 0.02:4.1f} s',
                font=fnt, fill=(255, 140, 140) if nf else (220, 220, 230))
    emit(im)
hold(im, 2)
hold(card([f'Held-out ({a.heldout} goals): falls {fz} -> {ff}, arrived {az} -> {af}'],
          [f'Run: {a.run}', f'Zero-shot logged by the run (24 goals): falls {zs_eval["falls"]}, arrived {zs_eval["arrived"]}.',
           'Re-simulated here; the paper-style re-evaluation (48 goals, reeval_goalwalk.py) is the reference number.']), 5)
proc.stdin.close(); proc.wait()
print(json.dumps(dict(out=a.out, heldout=a.heldout, falls=[fz, ff], arrived=[az, af])))
