"""(2026-12-06) Training-cycle video with the practice walks played ONE AFTER ANOTHER, as they happen on the robot (user).

Practice: walk 1, 2, ... in the order the stage flew them (iteration k: the network after k refits, default_rng(100 + seed) goals,
8 per iteration). Each walk starts at the origin, ends 0.5 s after arrival or after a fall; after every iteration's last walk a
"refit" card (one Gauss-Newton step on those walks, network refit). Main view: the arena from above-side, this iteration's goals
(grey = to do, yellow = now, green = reached, red = fell) and the walks done so far this iteration (faint trails). Inset: close
view following the robot, foam drawn as a slab that dents by the simulated foot penetration. Strip: walk n of N, falls per
iteration so far (re-simulated) and the run's own log.
Held-out: the network before the stage vs the network after the walks shown (--walks; 40 = the hardware budget -> policy_it4),
goal by goal, side by side.
Walks are re-simulated from the saved networks (sim; batched per iteration; a borderline walk can differ from the run's log).

    MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false ~/venvs/pg0/bin/python figures/render_training_sequential.py \
        --run runs/gstage/fromlambda/long2_rmaS_time_s0 --params runs/goalwalk/rmaT2_A3/params.pkl --rma-adapt runs/goalwalk/rmaT2_A3/adapt.pkl \
        --case foamE:0.1,0.05,2.0 --dist 1.0 --seed 0 --walks 40 --speed 1 --out videos/x.mp4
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
ap.add_argument('--rma-adapt', default='')
ap.add_argument('--case', required=True)
ap.add_argument('--variant', default='vel2')
ap.add_argument('--dist', type=float, default=1.0)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--practice', type=int, default=8, help='walks per iteration in the run')
ap.add_argument('--walks', type=int, default=40, help='practice walks to show (rounded up to whole iterations); 40 = hardware budget')
ap.add_argument('--speed', type=float, default=1.0)
ap.add_argument('--heldout', type=int, default=12)
ap.add_argument('--label', default='')
ap.add_argument('--room', type=float, nargs=4, default=None, help='draw the mocap play area (read from the run log when it used --room)')
ap.add_argument('--out', required=True)
a = ap.parse_args()
WV, HV, WMAIN = 1280, 720, 880
CP = parse_case(a.case)
foam, payload = CP.get('foam'), CP.get('payload')

if a.rma_adapt:
    from ilc_go1lla import rmasim as RM
    real = RM.RMASimWalker(a.params, a.rma_adapt, 'student', a.variant, **CP)
else:
    real = GS.GoalSimWalker(a.params, a.variant, **CP)
KIN = S.LegKin(real.env.mj_model)
BASE = real.params
NSTEP = GS.walk_steps(np.array([a.dist, 0.0], np.float32))


def _batch(norm, pol, goals):
    old = real.params
    real.params = (norm, pol) + tuple(old[2:])
    try:
        return jax.vmap(lambda g: real._rollout(g, jnp.zeros((NSTEP, 12)), jax.random.PRNGKey(0), NSTEP))(goals)
    finally:
        real.params = old


batch = jax.jit(_batch)


def qmul(a_, b_):
    w1, x1, y1, z1 = a_; w2, x2, y2, z2 = b_.T
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)


def walks(norm, pol, goals, place=None):
    """place: per walk (P_xy, yaw, goal_world) in the mocap room (stage --room): the walk (simulated from the origin facing +x,
    goal in the walk frame) is drawn where it happened; a trunk leaving ROOM aborts it there (as the stage / the robot do)"""
    out = jax.tree.map(np.asarray, batch(norm, pol, jnp.asarray(np.stack(goals), jnp.float32)))
    res = []
    for i, g in enumerate(goals):
        o = {k: v[i].copy() for k, v in out.items() if k in ('p', 'quat', 'qj')}
        kf = S.fall_index_feet(o, KIN)
        left = None
        if place is not None:
            P, yaw, gw = place[i]
            c, s_ = np.cos(yaw), np.sin(yaw)
            o['p'][:, :2] = np.asarray(P) + o['p'][:, :2] @ np.array([[c, s_], [-s_, c]])
            o['quat'] = qmul(np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]), o['quat'])
            g = np.asarray(gw, np.float32)
            lo_x, hi_x, lo_y, hi_y = ROOM
            bad = np.where((o['p'][:, 0] < lo_x) | (o['p'][:, 0] > hi_x) | (o['p'][:, 1] < lo_y) | (o['p'][:, 1] > hi_y))[0]
            if len(bad) and (kf is None or bad[0] < kf):
                kf = left = int(bad[0])
        end = NSTEP if kf is None else kf
        d = np.linalg.norm(o['p'][:end, :2] - g[:2], axis=1)
        arr = np.where(d < GW.ARRIVE)[0]
        karr = int(arr[0]) if len(arr) else None
        last = min(NSTEP - 1, (kf + 25) if kf is not None else ((karr + 25) if karr is not None else NSTEP - 1))
        res.append(dict(o=o, g=g, kf=kf, karr=karr, last=last, left=left))
    return res


def goal_at(b):
    return np.array([a.dist * np.cos(np.radians(b)), a.dist * np.sin(np.radians(b))], np.float32)


log = [json.loads(l) for l in open(os.path.join(a.run, 'progress.jsonl'))]
its_log = {d['it']: d for d in log if d.get('it', -1) >= 0 and 'practice_falls' in d}
n_saved = len([f for f in os.listdir(a.run) if f.startswith('policy_it')])
NIT = min(n_saved, -(-a.walks // a.practice))
rng_p = np.random.default_rng(100 + a.seed)
GOALS = [[goal_at(b) for b in rng_p.uniform(-180, 180, a.practice)] for _ in range(NIT)]
ROOM = a.room or (json.load(open(os.path.join(a.run, 'args.json')))['room'] if os.path.exists(os.path.join(a.run, 'args.json')) else None)
PLACE = [None] * NIT
if its_log.get(0, {}).get('room_walks'):
    ROOM = ROOM or [-2.39, 1.92, -2.56, 2.50]
    for k in range(NIT):
        rw = its_log[k]['room_walks']
        PLACE[k] = [((r[0], r[1]), r[2], (r[3], r[4])) for r in rw]
        GOALS[k] = [np.array([np.cos(-r[2]) * (r[3] - r[0]) - np.sin(-r[2]) * (r[4] - r[1]),
                              np.sin(-r[2]) * (r[3] - r[0]) + np.cos(-r[2]) * (r[4] - r[1])], np.float32) for r in rw]


def policy(k):
    if k == 0:
        return BASE[0], BASE[1]
    pk = pickle.load(open(os.path.join(a.run, f'policy_it{k - 1}.pkl'), 'rb'))
    return pk['norm'], pk['pol']


# ---- rendering
m = real.env.mj_model
m.geom_rgba[WE.FLOOR, 3] = 0.0 if foam else m.geom_rgba[WE.FLOOR, 3]
if foam:
    m.geom_matid[WE.FLOOR] = -1
d0 = mujoco.MjData(m)
ren_main = mujoco.Renderer(m, HV - 60, WMAIN, max_geom=12000)
ren_ins = mujoco.Renderer(m, 270, WV - WMAIN - 40, max_geom=12000)
ren_half = mujoco.Renderer(m, HV - 120, WV // 2, max_geom=12000)
fnt, fntb, fnts, fbig = (ImageFont.truetype(FONT, 18), ImageFont.truetype(FONTB, 24), ImageFont.truetype(FONT, 15),
                         ImageFont.truetype(FONTB, 40))
FOOT_R, SLAB_T, TILE = 0.023, 0.10, 0.025
FOAM = np.array([0.93, 0.76, 0.42])


def add_geom(scn, typ, size, pos, rgba, mat=None):
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], typ, np.asarray(size, float), np.asarray(pos, float),
                        (np.eye(3) if mat is None else mat).ravel(), np.asarray(rgba, np.float32))
    scn.ngeom += 1


def feet_world(o, k):
    pos, _ = KIN.at(o['qj'][k])
    return o['p'][k] + (np.asarray(S.quat_R(o['quat'][k])) @ pos.T).T


def draw_foam(scn, o, k, hw=0.5):
    F = feet_world(o, k)
    pen = np.maximum(0.0, FOOT_R - F[:, 2])
    cx, cy = np.round(o['p'][k, :2] / TILE) * TILE
    xs = np.arange(cx - hw + TILE / 2, cx + hw, TILE); ys = np.arange(cy - hw + TILE / 2, cy + hw, TILE)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    dep = np.zeros_like(X)
    for f, p in zip(F, pen):
        if p > 0:
            dep = np.maximum(dep, p * np.exp(-((X - f[0]) ** 2 + (Y - f[1]) ** 2) / (2 * 0.03 ** 2)))
    for i in range(len(xs)):
        for j in range(len(ys)):
            top = -dep[i, j]; sh = 0.72 + 0.28 * (1 - min(1.0, dep[i, j] / 0.05))
            add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [TILE / 2, TILE / 2, (top + SLAB_T) / 2], [X[i, j], Y[i, j], (top - SLAB_T) / 2],
                     list(FOAM * sh) + [1.0])
    big, rgb, zc = 8.0, list(FOAM) + [1.0], -SLAB_T / 2
    for sx, sy, px, py in (((big), (big - hw) / 2, cx, cy + hw + (big - hw) / 2), ((big), (big - hw) / 2, cx, cy - hw - (big - hw) / 2),
                           ((big - hw) / 2, hw, cx + hw + (big - hw) / 2, cy), ((big - hw) / 2, hw, cx - hw - (big - hw) / 2, cy)):
        add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [sx, sy + 0.0005, SLAB_T / 2], [px, py, zc], rgb)
    return float(pen.max())


def draw_payload(scn, o, k):
    mp, dy, dz = payload
    R = np.asarray(S.quat_R(o['quat'][k]))
    pos = o['p'][k] + R @ (np.asarray(m.body_ipos[WE.TORSO]) + np.array([0.0, dy, dz]))
    s = 0.045 * (mp / 2.27) ** (1 / 3)
    add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [s, s, s * 0.8], pos, [1.0, 0.8, 0.0, 1.0], R)


def pose(ren, w, k, cam):
    kk = min(k, w['kf']) if w['kf'] is not None else k
    d0.qpos[:3], d0.qpos[3:7], d0.qpos[7:] = w['o']['p'][kk], w['o']['quat'][kk], w['o']['qj'][kk]
    mujoco.mj_kinematics(m, d0)
    ren.update_scene(d0, camera=cam)
    scn = ren.scene
    if w['kf'] is not None and k >= w['kf']:
        for j in range(scn.ngeom):
            if int(scn.geoms[j].category) == int(mujoco.mjtCatBit.mjCAT_DYNAMIC):
                scn.geoms[j].rgba[:] = [0.85, 0.15, 0.15, 1.0]
    sink = draw_foam(scn, w['o'], kk) if foam else 0.0
    if payload:
        draw_payload(scn, w['o'], kk)
    return scn, kk, sink


def goal_disc(scn, g, col, r=None):
    add_geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [r or GW.ARRIVE, 0.004, 0], [g[0], g[1], 0.004], col)


def trail(scn, o, end, col, step=6):
    for j in range(0, end, step):
        add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.009, 0, 0], [o['p'][j, 0], o['p'][j, 1], 0.006], col)


def cam_over():
    c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = [0, 0, 0]; c.distance, c.elevation, c.azimuth = 2.6 * a.dist + 1.1, -55, 90
    if ROOM is not None and PLACE[0] is not None:
        c.lookat[:] = [(ROOM[0] + ROOM[1]) / 2, (ROOM[2] + ROOM[3]) / 2, 0]
        c.distance, c.elevation = 1.35 * max(ROOM[1] - ROOM[0], ROOM[3] - ROOM[2]) + 1.0, -66
    return c


def draw_room(scn):
    if ROOM is None or PLACE[0] is None:
        return
    lo_x, hi_x, lo_y, hi_y = ROOM
    for p0, p1 in (((lo_x, lo_y), (hi_x, lo_y)), ((hi_x, lo_y), (hi_x, hi_y)), ((hi_x, hi_y), (lo_x, hi_y)), ((lo_x, hi_y), (lo_x, lo_y))):
        cx, cy = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
        add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [abs(p1[0] - p0[0]) / 2 + 0.02, abs(p1[1] - p0[1]) / 2 + 0.02, 0.01], [cx, cy, 0.01], [0.9, 0.9, 0.95, 1.0])


def cam_follow(o, k):
    c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE
    j0 = max(0, k - 15); c.lookat[:] = [*o['p'][j0:k + 1, :2].mean(0), 0.1]
    c.distance, c.elevation, c.azimuth = 1.3, -20, 60
    return c


proc = subprocess.Popen([FFMPEG, '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{WV}x{HV}', '-r', '50',
                         '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '21', a.out], stdin=subprocess.PIPE)
emit = lambda im: proc.stdin.write(np.asarray(im.convert('RGB'), np.uint8).tobytes())
hold = lambda im, s: [emit(im) for _ in range(max(1, int(50 * s / max(1.0, a.speed ** 0.5))))]


def card(lines, sub=()):
    im = Image.new('RGB', (WV, HV), (24, 24, 28)); dr = ImageDraw.Draw(im); y = 150
    for l in lines:
        dr.text((70, y), l, font=fntb, fill=(255, 255, 255)); y += 38
    y += 14
    for l in sub:
        dr.text((70, y), l, font=fnt, fill=(200, 200, 210)); y += 28
    return im


what = []
if foam:
    what.append(f'soft foam (sim, tc {foam[0]} s, width {100 * foam[1]:.0f} cm)')
if payload:
    what.append(f'{payload[0]:.2f} kg payload {abs(100 * payload[1]):.0f} cm {"right" if payload[1] < 0 else "left"}')
what = ', '.join(what) or a.case
NW = NIT * a.practice
emit_card = card([f'Go1 goal walker{" (" + a.label + ")" if a.label else ""} on {what}', f'The DistILC stage, walk by walk: {NW} practice walks'],
                 [f'The walks are played in the order the stage flew them, one robot, one walk at a time, as on hardware.',
                  f'Every {a.practice} walks: one Gauss-Newton step on those walks and a network refit; the next walks use the refit network.',
                  'Goal discs: grey = still to walk, yellow = this walk, green = reached, red = fell. Inset: close view, foam dented by the',
                  'simulated foot penetration (the sim foam lets the feet sink deeper than the real 10 cm mat; it is being re-fitted).',
                  f'Playback {a.speed:g}x. Re-simulated from the saved networks.'])
hold(emit_card, 7)
CO = cam_over()
hist = []                                                          # re-simulated falls per iteration
n_done = 0
for k in range(NIT):
    W = walks(*policy(k), GOALS[k], PLACE[k])
    fk = 0
    for j, w in enumerate(W):
        for ks in np.arange(0, w['last'] + 1, a.speed).astype(int):
            im = Image.new('RGB', (WV, HV), (24, 24, 28)); dr = ImageDraw.Draw(im)
            scn, kk, sink = pose(ren_main, w, ks, CO)
            draw_room(scn)
            for jj, ww in enumerate(W):
                if jj < j:
                    goal_disc(scn, ww['g'], [0.85, 0.15, 0.15, 0.9] if ww['kf'] is not None else [0.1, 0.9, 0.3, 0.9])
                    trail(scn, ww['o'], ww['kf'] if ww['kf'] is not None else ww['last'], [1.0, 0.6, 0.3, 0.35], 10)
                elif jj > j:
                    goal_disc(scn, ww['g'], [0.6, 0.6, 0.6, 0.5])
            done_now = (w['karr'] is not None and ks >= w['karr'] and w['kf'] is None)
            goal_disc(scn, w['g'], [0.1, 0.95, 0.3, 0.95] if done_now else ([0.85, 0.15, 0.15, 0.9] if (w['kf'] is not None and ks >= w['kf']) else [1.0, 0.85, 0.1, 0.9]))
            trail(scn, w['o'], kk, [1.0, 0.5, 0.1, 0.95], 4)
            im.paste(Image.fromarray(ren_main.render()), (0, 60))
            s2, _, _ = pose(ren_ins, w, ks, cam_follow(w['o'], kk))
            im.paste(Image.fromarray(ren_ins.render()), (WMAIN + 20, 70))
            dr.text((14, 14), f'Practice walk {n_done + j + 1} of {NW}', font=fntb, fill=(255, 255, 255))
            dr.text((360, 18), f'iteration {k + 1}, walk {j + 1} of {a.practice}   t {ks * 0.02:4.1f} s   ({a.speed:g}x)', font=fnt, fill=(210, 210, 220))
            if w['left'] is not None and ks >= w['left']:
                dr.text((WMAIN // 2 - 200, 300), 'LEFT THE AREA (abort)', font=fbig, fill=(235, 60, 60), stroke_width=3, stroke_fill=(0, 0, 0))
            elif w['kf'] is not None and ks >= w['kf']:
                dr.text((WMAIN // 2 - 60, 300), 'FELL', font=fbig, fill=(235, 60, 60), stroke_width=3, stroke_fill=(0, 0, 0))
            elif done_now:
                dr.text((WMAIN // 2 - 110, 300), f'AT GOAL {w["karr"] * 0.02:.1f} s', font=fbig, fill=(80, 220, 110), stroke_width=3, stroke_fill=(0, 0, 0))
            x0, y = WMAIN + 20, 350
            if foam:
                dr.text((x0, 346), f'deepest foot in the foam {100 * sink:4.1f} cm', font=fnts, fill=(220, 220, 230))
            y = 372
            dr.text((x0, y), 'falls per iteration (re-simulated; run log)', font=fnts, fill=(200, 200, 210)); y += 22
            ph, pw = 130, WV - x0 - 30
            dr.rectangle([x0, y, x0 + pw, y + ph], outline=(90, 90, 100))
            bw = pw / max(NIT, 5)
            cur = fk + sum(ww['kf'] is not None and (jj < j or ks >= ww['kf']) for jj, ww in enumerate(W) if jj <= j) - fk
            for i, f in enumerate(hist + [cur]):
                h = ph * f / a.practice
                dr.rectangle([x0 + i * bw + 2, y + ph - h, x0 + (i + 1) * bw - 2, y + ph], fill=(230, 90, 90) if i < k else (255, 200, 80))
                lf = its_log.get(i, {}).get('practice_falls')
                if lf is not None and i < k:
                    dr.text((x0 + i * bw + 3, y + ph + 2), str(lf), font=fnts, fill=(160, 160, 170))
            y += ph + 30
            dr.text((x0, y), f'walks so far {n_done + j + (1 if ks >= w["last"] else 0)}  |  falls so far {sum(hist) + cur}', font=fnt, fill=(230, 230, 240))
            emit(im)
        fk += w['kf'] is not None
    hist.append(sum(w['kf'] is not None for w in W))
    n_done += len(W)
    ov = im.copy(); dr = ImageDraw.Draw(ov)
    dr.rectangle([60, 250, WMAIN - 60, 420], fill=(24, 24, 28), outline=(255, 220, 80), width=3)
    dr.text((90, 270), f'Iteration {k + 1} done: {hist[-1]} of {a.practice} walks fell', font=fntb, fill=(255, 255, 255))
    dr.text((90, 315), 'one Gauss-Newton step on these walks -> refit the network', font=fnt, fill=(220, 220, 230))
    dr.text((90, 345), f'(run log: {its_log.get(k, {}).get("practice_falls", "-")} fell)', font=fnts, fill=(170, 170, 180))
    hold(ov, 1.2)

# ---- held-out: before vs after the walks shown, goal by goal
pa = pickle.load(open(os.path.join(a.run, f'policy_it{NIT - 1}.pkl'), 'rb'))
HB = [-180 + 360 * (i + 0.5) / a.heldout for i in range(a.heldout)]
HG = [goal_at(b) for b in HB]
Wz, Wa = walks(BASE[0], BASE[1], HG), walks(pa['norm'], pa['pol'], HG)
hold(card([f'Held-out goals ({a.heldout}, evenly spaced, {a.dist} m), one at a time'],
          [f'Left: the network before the stage. Right: after these {NW} practice walks.']), 3)
tz = ta = 0
for i in range(a.heldout):
    L = max(Wz[i]['last'], Wa[i]['last'])
    for ks in np.arange(0, L + 1, a.speed).astype(int):
        im = Image.new('RGB', (WV, HV), (24, 24, 28)); dr = ImageDraw.Draw(im)
        for side, (W, lab) in enumerate(((Wz, 'Before the stage'), (Wa, f'After {NW} practice walks'))):
            w = W[i]; kq = min(ks, w['last'])
            scn, kk, _ = pose(ren_half, w, kq, cam_follow(w['o'], min(kq, w['kf'] or kq)))
            goal_disc(scn, w['g'], [0.1, 0.95, 0.3, 0.9] if (w['karr'] is not None and kq >= w['karr'] and w['kf'] is None) else [1.0, 0.85, 0.1, 0.9])
            trail(scn, w['o'], kk, [1.0, 0.5, 0.1, 0.95], 4)
            im.paste(Image.fromarray(ren_half.render()), (side * WV // 2, 100))
            dr.text((side * WV // 2 + 14, 12), lab, font=fntb, fill=(255, 255, 255))
            nf = sum(W[q]['kf'] is not None for q in range(i)) + (w['kf'] is not None and kq >= w['kf'])
            dr.text((side * WV // 2 + 14, 48), f'goal {i + 1} of {a.heldout} ({HB[i]:+.0f} deg)   falls so far {nf}', font=fnt, fill=(220, 220, 230))
            if w['kf'] is not None and kq >= w['kf']:
                dr.text((side * WV // 2 + 250, 330), 'FELL', font=fbig, fill=(235, 60, 60), stroke_width=3, stroke_fill=(0, 0, 0))
            elif w['karr'] is not None and kq >= w['karr']:
                dr.text((side * WV // 2 + 170, 330), f'AT GOAL {w["karr"] * 0.02:.1f} s', font=fbig, fill=(80, 220, 110), stroke_width=3, stroke_fill=(0, 0, 0))
        emit(im)
fz, fa = sum(w['kf'] is not None for w in Wz), sum(w['kf'] is not None for w in Wa)
az = sum(w['karr'] is not None and w['kf'] is None for w in Wz); aa = sum(w['karr'] is not None and w['kf'] is None for w in Wa)
hold(card([f'Held-out ({a.heldout} goals): falls {fz} -> {fa}, reached {az} -> {aa}', f'after {NW} practice walks; practice falls per iteration {hist}'],
          [f'Run: {a.run}', 'Re-simulated; the 48-goal re-evaluation (reeval_goalwalk.py) is the reference number.']), 5)
proc.stdin.close(); proc.wait()
print(json.dumps(dict(out=a.out, walks=NW, practice_falls=hist, heldout=a.heldout, falls=[fz, fa], reached=[az, aa])))
