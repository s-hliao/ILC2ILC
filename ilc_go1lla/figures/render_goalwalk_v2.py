"""(2026-12-06) render_goalwalk.py + what the perturbation physically IS, drawn in the scene:
- FOAM: the floor is drawn as a foam slab (colour = grade) whose surface dents under each foot by the penetration the sim
  actually computes (foot sphere below the surface; MuJoCo soft contact), smoothed with a 3 cm kernel. The plain floor is hidden.
  A dent is only the sim's contact penetration made visible; nothing about the physics is changed.
- OFFSET PAYLOAD: the payload box (volume proportional to mass) at its offset on the trunk, a line from the trunk centre to it,
  and on the ground the nominal centre of mass (white ring) vs the shifted one (red disc), with the offset in the caption.
Any case name or spec (zeroshot_cases.parse_case: foamE:tc,w,dr | payload:m,dy,dz | ...); --foam-grade names the grade.
Left: the base network zero-shot; right: the same network after the DistILC stage (policy_it<k>.pkl). Same robot, same goals.

    MUJOCO_GL=egl ~/venvs/pg0/bin/python figures/render_goalwalk_v2.py --case comboP2FE --params runs/goalwalk/L_ax_A3_motors/params.pkl \
        --policy runs/gstage/.../policy_it53.pkl --stage-walks 432 --dist 1.0 --out videos/x.mp4
"""
import argparse, os, pickle, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ilc_go1lla import walkenv as WE, srb as S, goalstage as GS, goalwalk as GW   # noqa: E402
import jax                                             # noqa: E402
import mujoco                                          # noqa: E402
from PIL import Image, ImageDraw, ImageFont            # noqa: E402
from ilc_go1lla.zeroshot_cases import parse_case                  # noqa: E402

FFMPEG = '/home/henry/miniconda3/envs/f1t/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2'
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FONTB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
ap = argparse.ArgumentParser()
ap.add_argument('--case', required=True)
ap.add_argument('--policy', required=True, help='stage policy pickle (policy_it<k>.pkl)')
ap.add_argument('--params', default='runs/goalwalk/L_vel2_s0/params.pkl')
ap.add_argument('--variant', default='vel2')
ap.add_argument('--rows', default='', help="label: the stage's row type")
ap.add_argument('--step-label', default='', help='label: e.g. "constrained GN step"')
ap.add_argument('--stage-walks', type=int, required=True)
ap.add_argument('--dist', type=float, default=1.5)
ap.add_argument('--clips', type=int, default=3)
ap.add_argument('--clip-bearings', type=float, nargs='+', default=[0, 90, 180, -135])
ap.add_argument('--eval-walks', type=int, default=8)
ap.add_argument('--foam-grade', default='', help='label for the foam (e.g. deploy); colour follows the grade order')
ap.add_argument('--foam-alpha', type=float, default=1.0)
ap.add_argument('--cam', default='follow', choices=['follow', 'fixed'], help='follow: close side view tracking the trunk')
ap.add_argument('--cam-az', type=float, default=-90, help='camera azimuth relative to the goal heading (0 = from behind, -90 = side)')
ap.add_argument('--cam-el', type=float, default=-18)
ap.add_argument('--tile', type=float, default=0.02, help='foam tile size (m) in the dented window')
ap.add_argument('--title', default='')
ap.add_argument('--out', required=True)
a = ap.parse_args()
W_PANEL, H, TOP = 640, 480, 70
BEAR = [0, 45, -45, 90, -90, 135, -135, 180]
CP = parse_case(a.case)
payload, weak, foam = CP.get('payload'), CP.get('weak_leg'), CP.get('foam')
GRADE_RGB = dict(firm=(0.55, 0.75, 0.95), medium=(0.45, 0.8, 0.6), deploy=(0.95, 0.75, 0.35), soft=(0.95, 0.55, 0.45), xsoft=(0.85, 0.45, 0.8))


def goals():
    return [(b, np.array([a.dist * np.cos(np.radians(b)), a.dist * np.sin(np.radians(b))], np.float32)) for b in BEAR[:a.eval_walks]]


zs = GS.GoalSimWalker(a.params, a.variant, **CP)
st = GS.GoalSimWalker(a.params, a.variant, **CP)
nomw = GS.GoalSimWalker(a.params, a.variant)
pk = pickle.load(open(a.policy, 'rb'))
st.params = (pk['norm'], pk['pol']) + tuple(st.params[2:])
st._roll = jax.jit(st._rollout, static_argnames=('n',))
KIN = S.LegKin(zs.env.mj_model)

desc = []
if payload:
    desc.append(f'{payload[0]:.2f} kg payload {abs(100 * payload[1]):.0f} cm {"right" if payload[1] < 0 else "left"} of centre')
if weak:
    desc.append(f'{weak[0]} leg at {weak[1]:.0%} torque')
if foam:
    desc.append(f'{a.foam_grade + " " if a.foam_grade else ""}foam (tc {foam[0]} s, width {100 * foam[1]:.0f} cm)')
desc = ', '.join(desc)

m = zs.env.mj_model
m.geom_rgba[WE.FLOOR, 3] = 0.0 if foam else m.geom_rgba[WE.FLOOR, 3]      # render copy only: the foam slab replaces the floor
if foam:
    m.geom_matid[WE.FLOOR] = -1
mj_d = mujoco.MjData(m)
ren = mujoco.Renderer(m, H - TOP, W_PANEL, max_geom=12000)
fnt, fntb, fnts = ImageFont.truetype(FONT, 18), ImageFont.truetype(FONTB, 22), ImageFont.truetype(FONT, 15)
fbig = ImageFont.truetype(FONTB, 46)
FOOT_R = 0.023
SLAB_T = 0.10                                        # drawn slab thickness (m)
FOAM_RGB = np.array(GRADE_RGB.get(a.foam_grade, (0.95, 0.75, 0.35)))
FOAM_A = a.foam_alpha                                 # < 1: the legs stay visible below the foam surface
# payload geometry in the trunk frame (walkenv.perturb_model): point mass at the trunk CoM + (0, dy, dz)
TORSO = WE.TORSO
C0 = np.asarray(m.body_ipos[TORSO]).copy()


def add_geom(scn, typ, size, pos, rgba, mat=None):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, typ, np.asarray(size, float), np.asarray(pos, float),
                        (np.eye(3) if mat is None else mat).ravel(), np.asarray(rgba, np.float32))
    scn.ngeom += 1


def add_line(scn, p0, p1, w, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.asarray(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, w, np.asarray(p0, float), np.asarray(p1, float))
    scn.ngeom += 1


def feet_world(out, k):
    pos, _ = KIN.at(out['qj'][k])
    R = np.asarray(S.quat_R(out['quat'][k]))
    return out['p'][k] + (R @ pos.T).T


def draw_foam(scn, out, k):
    """Slab around the robot: a dented window of tiles (2 cm) centred on the trunk + 4 flat boxes for the rest."""
    F = feet_world(out, k)
    pen = np.maximum(0.0, FOOT_R - F[:, 2])                           # the sim's penetration per foot
    cx, cy = np.round(out['p'][k, :2] / a.tile) * a.tile
    hw = 0.6
    xs = np.arange(cx - hw + a.tile / 2, cx + hw, a.tile)
    ys = np.arange(cy - hw + a.tile / 2, cy + hw, a.tile)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    dep = np.zeros_like(X)
    for f, p in zip(F, pen):
        if p > 0:
            dep = np.maximum(dep, p * np.exp(-((X - f[0]) ** 2 + (Y - f[1]) ** 2) / (2 * 0.03 ** 2)))
    for i in range(len(xs)):
        for j in range(len(ys)):
            top = -dep[i, j]
            sh = 0.75 + 0.25 * (1 - min(1.0, dep[i, j] / 0.04))      # darker in a dent
            add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [a.tile / 2, a.tile / 2, (top + SLAB_T) / 2], [X[i, j], Y[i, j], (top - SLAB_T) / 2],
                     list(FOAM_RGB * sh) + [FOAM_A])
    big = 8.0
    rgb = list(FOAM_RGB) + [FOAM_A]
    zc = -SLAB_T / 2
    add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [big, (big - hw) / 2 + 0.0005, SLAB_T / 2], [cx, cy + hw + (big - hw) / 2, zc], rgb)
    add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [big, (big - hw) / 2 + 0.0005, SLAB_T / 2], [cx, cy - hw - (big - hw) / 2, zc], rgb)
    add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [(big - hw) / 2 + 0.0005, hw, SLAB_T / 2], [cx + hw + (big - hw) / 2, cy, zc], rgb)
    add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [(big - hw) / 2 + 0.0005, hw, SLAB_T / 2], [cx - hw - (big - hw) / 2, cy, zc], rgb)
    return float(pen.max())


def draw_payload(scn, out, k):
    mp, dy, dz = payload
    R = np.asarray(S.quat_R(out['quat'][k]))
    c_w = out['p'][k] + R @ C0
    pos = out['p'][k] + R @ (C0 + np.array([0.0, dy, dz]))
    s = 0.045 * (mp / 2.27) ** (1 / 3)                                  # volume ~ mass
    add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [s, s, s * 0.8], pos, [1.0, 0.8, 0.0, 1.0], R)
    add_line(scn, c_w, pos, 0.006, [1.0, 0.8, 0.0, 0.9])
    Mt = float(nomw.env.mj_model.body_mass.sum())
    com_shift = mp * (pos - c_w) / (Mt + mp)                            # whole-robot CoM shift caused by the payload
    g0 = np.array([c_w[0], c_w[1], 0.004]); g1 = g0 + np.array([com_shift[0], com_shift[1], 0.0])
    add_geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.035, 0.002, 0], g0, [1, 1, 1, 0.8])
    add_geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.022, 0.003, 0], g1, [0.9, 0.1, 0.1, 1.0])
    return float(100 * np.linalg.norm(com_shift[:2]))


def shown_index(fk, k):
    return min(k, fk) if fk is not None else k


def frame(out, k, goal, fk, cam):
    k = shown_index(fk, k)
    if a.cam == 'follow':
        j0 = max(0, k - 15)
        cam.lookat[:] = [*out['p'][j0:k + 1, :2].mean(0), 0.12]
    mj_d.qpos[:3], mj_d.qpos[3:7], mj_d.qpos[7:] = out['p'][k], out['quat'][k], out['qj'][k]
    mujoco.mj_forward(m, mj_d)
    ren.update_scene(mj_d, camera=cam)
    scn = ren.scene
    info = {}
    if foam:
        info['sink'] = draw_foam(scn, out, k)
    P = REF['p']
    zr = 0.006
    for j in range(0, len(P), 6):
        add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.012, 0, 0], [P[j, 0], P[j, 1], zr], [0.2, 0.4, 1.0, 0.8])
    add_geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [GW.ARRIVE, 0.003, 0], [goal[0], goal[1], 0.003], [0.1, 0.8, 0.2, 0.6])
    pr = P[min(k, len(P) - 1)]
    add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.03, 0, 0], [float(pr[0]), float(pr[1]), 0.03], [0.2, 0.4, 1.0, 1.0])
    for j in range(0, k, 5):
        add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.008, 0, 0], [out['p'][j, 0], out['p'][j, 1], zr], [1.0, 0.5, 0.1, 0.9])
    if payload:
        info['com_cm'] = draw_payload(scn, out, k)
    return ren.render(), info


def panel(img, info, label, sub, out, k, goal, fell_k):
    im = Image.new('RGB', (W_PANEL, H), (24, 24, 28))
    im.paste(Image.fromarray(img), (0, TOP))
    dr = ImageDraw.Draw(im)
    dr.text((12, 8), label, font=fntb, fill=(255, 255, 255))
    dr.text((12, 38), sub, font=fnts, fill=(190, 190, 200))
    k = shown_index(fell_k, k)
    k0 = max(0, k - 10)
    v = np.linalg.norm(out['p'][k, :2] - out['p'][k0, :2]) / max((k - k0) * 0.02, 1e-6)
    dist = np.linalg.norm(out['p'][k, :2] - goal[:2])
    dr.text((12, TOP + 8), f't {k * 0.02:4.1f} s   speed {v:4.2f} m/s   to goal {dist:4.2f} m', font=fnt, fill=(255, 255, 255),
            stroke_width=2, stroke_fill=(0, 0, 0))
    extra = []
    if 'sink' in info:
        extra.append(f'deepest foot in foam {100 * info["sink"]:3.1f} cm')
    if 'com_cm' in info:
        extra.append(f'CoM shifted {info["com_cm"]:3.1f} cm (red) from nominal (white)')
    if extra:
        dr.text((12, TOP + 32), '   '.join(extra), font=fnts, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    if fell_k is not None and k >= fell_k:
        dr.text((W_PANEL // 2 - 70, TOP + 150), 'FELL', font=fbig, fill=(235, 60, 60), stroke_width=3, stroke_fill=(0, 0, 0))
    elif dist < GW.ARRIVE + 0.03:
        dr.text((W_PANEL // 2 - 120, TOP + 150), 'AT GOAL', font=fbig, fill=(80, 220, 110), stroke_width=3, stroke_fill=(0, 0, 0))
    return im


proc = subprocess.Popen([FFMPEG, '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{2 * W_PANEL}x{H + 40}',
                         '-r', '50', '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', a.out], stdin=subprocess.PIPE)


def emit(im):
    proc.stdin.write(np.asarray(im.convert('RGB'), np.uint8).tobytes())


def banner(text, sub=''):
    im = Image.new('RGB', (2 * W_PANEL, H + 40), (24, 24, 28))
    dr = ImageDraw.Draw(im)
    y = 120
    for line in text.split('\n'):
        dr.text((60, y), line, font=fntb, fill=(255, 255, 255)); y += 36
    y += 10
    for line in sub.split('\n'):
        dr.text((60, y), line, font=fnt, fill=(200, 200, 210)); y += 28
    return im


title = a.title or f'Go1 goal walker: {desc} (sim)'
legend = 'Blue: the nominal robot\'s walk to the goal (reference) and its moving point. Orange: this robot\'s trail. Green: goal.'
if foam:
    legend += '\nFoam: surface dents = the simulated foot penetration (MuJoCo soft contact), drawn, not simulated as a mesh.'
if payload:
    legend += '\nYellow box: the payload at its offset on the trunk. Ground: nominal CoM (white ring) vs shifted CoM (red).'
emit_n = lambda im, s: [emit(im) for _ in range(int(50 * s))]
emit_n(banner(title, f'The network walks to a goal {a.dist} m away in any direction and stands there (no command law).\n'
                     f'Left: zero-shot.  Right: the same network after the DistILC stage ({a.stage_walks} practice walks on this robot'
                     f'{", rows: " + a.rows if a.rows else ""}{", " + a.step_label if a.step_label else ""}).\n' + legend), 6)
summary, shown = [], 0
for gi, (bdeg, g) in enumerate(goals()):
    n = GS.walk_steps(g)
    REF = GS.reference(nomw.rollout(g, n))
    oz, os_ = zs.rollout(g, n=n), st.rollout(g, n=n)
    fz, fs = S.fall_index_feet(oz, KIN), S.fall_index_feet(os_, KIN)

    def trk(o, f):
        e = o['p'][:f or n, :2] - REF['p'][:f or n]
        return float(100 * np.sqrt(np.mean(np.sum(e ** 2, 1))))
    summary.append((fz, fs, trk(oz, fz), trk(os_, fs), np.linalg.norm(oz['p'][-1, :2] - g[:2]), np.linalg.norm(os_['p'][-1, :2] - g[:2]), bdeg))
    if bdeg not in a.clip_bearings or shown >= a.clips:
        continue
    shown += 1
    h = np.degrees(np.arctan2(g[1], g[0]))
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [g[0] / 2, g[1] / 2, 0.1]
    cam.distance, cam.elevation, cam.azimuth = 2.6 if a.dist <= 1.0 else 3.0, -20, h - 90
    if a.cam == 'follow':
        cam.distance, cam.elevation, cam.azimuth = 1.5, a.cam_el, h + a.cam_az
    for k in range(n):
        im = Image.new('RGB', (2 * W_PANEL, H + 40), (24, 24, 28))
        iz, inz = frame(oz, k, g, fz, cam)
        im.paste(panel(iz, inz, 'Zero-shot', 'the base network', oz, k, g, fz), (0, 0))
        is_, ins = frame(os_, k, g, fs, cam)
        im.paste(panel(is_, ins, 'After the DistILC stage', f'{a.stage_walks} practice walks on this robot', os_, k, g, fs), (W_PANEL, 0))
        ImageDraw.Draw(im).text((12, H + 8), f'{desc}  |  goal {a.dist} m at {bdeg:+.0f} deg  |  evaluation walk {gi + 1} of {a.eval_walks}',
                                font=fnt, fill=(200, 200, 210))
        emit(im)
    emit_n(im, 1.0)
lines = []
for fz, fs, tz, ts, dz, ds, bdeg in summary:
    z = f'FELL at {fz * 0.02:.1f} s' if fz is not None else f'off the nominal walk {tz:4.1f} cm, ends {100 * dz:3.0f} cm'
    s = f'FELL at {fs * 0.02:.1f} s' if fs is not None else f'off the nominal walk {ts:4.1f} cm, ends {100 * ds:3.0f} cm'
    lines.append(f'{bdeg:+4.0f} deg:  zero-shot {z:44s}  stage {s}')
nz, ns = sum(f is not None for f, *_ in summary), sum(f is not None for _, f, *_ in summary)
emit_n(banner(f'All {len(summary)} evaluation walks: zero-shot falls {nz}/{len(summary)}, after the stage {ns}/{len(summary)}',
              '\n'.join(lines)), 6)
proc.stdin.close(); proc.wait()
print('wrote', a.out, 'falls zero-shot', nz, 'stage', ns)
for l in lines:
    print(' ', l)
