"""Car hardware, the bottom two rows of car_hw_runs_1202 (fast peanut, PPO+DR; drift figure-8, RMA), left to right:
zero-shot on the room camera image | practice 1-3 overhead (mocap) | after DistILC_hw on the camera image. Only the trial
labels on top; the caption carries the rest. Camera panels show the traced path and the real car cut from 10 frames over the
last lap; overhead panels show the path with car outlines at the same instants.

Image: Cam 28 (the fixed wide view; the whole track stays in frame for both arms). Each panel's background is the
per-pixel median of 41 frames spread over that run's own driving window, which removes the moving car and leaves the
room as filmed. Paths: the logged x[handover:, :2] (network driving, as the 1202 figure and the rms scores use),
projected with that clip's room->image homography from distilc_data/viz2/sync/sync.json (fit by sync/fit_sync.py
against the tracked car, ground-contact point; 2-5 px median error at 640x360). The plan is the plan's x[:, :2] +
track_offset, projected the same way. Crash marker = the last logged pose of a failed run.

Runs (viz2/FILMED_RUNS_1123.md): fast peanut 1124_rubber 00006 (crash, 1.95 laps) -> 00010 (5 laps);
drift figure-8 1123_plastic 00026 (left the 0.6 m envelope, 3.10 laps) -> 00039 (5 laps).
Writes car_hw_photo_1202.{pdf,png} to ~/Documents/figs_1202/ (beside car_hw_runs_1202); caches the median
backgrounds in plates/ next to this script.
    ~/miniconda3/envs/llampc/bin/python paper/final/car_hw_photo/car_hw_photo.py
"""
import glob
import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.expanduser("~/docker_workspaces/distilc_data")
VIZ = os.path.join(DATA, "viz2")
OUT = os.path.expanduser("~/Documents/figs_1202")
CAM, DT, FPS = "28", 0.025, 30

# colors sampled from car_hw_runs_1202.png (zero-shot column / after column)
PPO_ZS, PPO_FIN = "#f9c37b", "#c96909"
RMA_ZS, RMA_FIN = "#9fbdf3", "#2151ab"
CRASH = "#c3392d"
MUTED = "#777777"
INK = "#222222"
PLAN = "#444444"       # darker than the 1202 gray so the dashes read on the photo
PLAN_TD = "#9c9c9c"    # the 1202 plan gray, for the overhead panels

for f in glob.glob("/usr/share/fonts/truetype/msttcorefonts/[Tt]imes*.ttf"):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Times New Roman", "DejaVu Sans"], "mathtext.fontset": "stix",
                     "font.size": 9, "pdf.fonttype": 42})
# (2026-12-03, user: "larger symbols and text ... keep current size"): placed at 3.5 in of 7.16, so text / lines print at ~0.49x
FS = 1.55
plt.rcParams.update({"font.size": 9 * FS})

PPO_PRAC, RMA_PRAC = "#f2a93b", "#5b8fe0"      # practice-column colors from car_hw_runs_1202.png
ROWS = [dict(label="PPO+DR, rubber tires, faster peanut", short="PPO+DR", folder="ppo_peanut_fast",
             clips=("ppo_peanut_0shot_fast_000", "ppo_peanut_eval_fast"), colors=(PPO_ZS, PPO_FIN),
             stage=("ppo_peanut_stage1_fast", "ppo_peanut_stage2_fast", "ppo_peanut_stage3_fast"), prac=PPO_PRAC),
        dict(label="RMA, plastic tires, drift figure-8", short="RMA", folder="rma_fig8",
             clips=("rma_fig8_0shot_000", "rma_fig8_eval_001"), colors=(RMA_ZS, RMA_FIN),
             stage=("rma_fig8_stage1_000", "rma_fig8_stage2", "rma_fig8_stage3_001"), prac=RMA_PRAC)]
COL_HEADS = ["zero-shot", "practice 1", "practice 2", "practice 3", r"after DistILC$_{\mathbf{deploy}}$"]
HEADS = ["zero-shot", r"after DistILC$_{\mathbf{deploy}}$"]
ASPECT = 0.66          # panel height / width (every crop is widened or heightened to this)
PAD = 0.07             # crop margin around the drawn paths, fraction of their extent
WASH = 0.30            # blend the photo this far toward white so the traces read


def clip_video(folder, clip):
    return os.path.join(DATA, f"Cam_{CAM}", folder, f"Cam_{CAM}_{clip}.avi")


def load_run(sync):
    f = os.path.join(VIZ, sync["run"])
    if not os.path.exists(f):                      # practice trials live under sessions/
        f = os.path.join(VIZ, "sessions", sync["run"])
    r = np.load(f)
    js = json.load(open(f.replace(".npz", ".json")))
    plan = np.load(os.path.join(VIZ, "plans_filmed", js["plan"] + ".npz"), allow_pickle=True)
    return dict(x=r["x"][int(r["handover"]):, :2], psi=r["x"][int(r["handover"]):, 2], max_ey=float(r["max_ey"]), plan=plan["x"][:, :2] + np.array(js["track_offset"]),
                laps=js["laps"], failed=js["failed"], n=len(r["x"]), ho=int(r["handover"]))


def plate(folder, clip, sync, run):
    """Median of 41 frames over the run's driving window (car removed); cached as plates/<clip>.png."""
    path = os.path.join(HERE, "plates", f"{clip}_cam{CAM}.png")
    if not os.path.exists(path):
        cap = cv2.VideoCapture(clip_video(folder, clip))
        f0, f1 = [int(round((k * DT + sync["off"]) * FPS)) for k in (run["ho"], run["n"] - 1)]
        frames = []
        for i in np.linspace(max(f0, 0), min(f1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1), 41).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, im = cap.read()
            if ok:
                frames.append(im)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        cv2.imwrite(path, np.median(np.stack(frames), 0).astype(np.uint8))
    return cv2.imread(path)[:, :, ::-1]


GHOSTS = 10            # car instances over the run's last lap (the crash pose is the last one for failed runs)
GHOST_ALPHA = (0.35, 0.9)   # oldest -> newest, so the direction of travel reads


def ghost_steps(run):
    """Log steps (after handover) of the car instances: GHOSTS evenly over the last lap, ending at the last pose."""
    m = len(run["x"])
    return np.linspace(max(m - m / max(run["laps"], 1.0), 0), m - 1, GHOSTS).astype(int)


def footprints(ax, run, color, z):
    """Top-down car instances at ghost_steps: 0.50 x 0.30 m body with a pointed nose (as in the videos)."""
    body = np.array([[-0.25, -0.15], [0.17, -0.15], [0.25, 0.0], [0.17, 0.15], [-0.25, 0.15]])
    for i, k in enumerate(ghost_steps(run)):
        c, s_ = np.cos(run["psi"][k]), np.sin(run["psi"][k])
        poly = body @ np.array([[c, s_], [-s_, c]]) + run["x"][k]
        al = np.interp(i, [0, GHOSTS - 1], GHOST_ALPHA)
        ax.fill(poly[:, 0], poly[:, 1], fc=INK, ec="white", lw=0.4, alpha=al, zorder=z)


def ghosts(folder, clip, sync, run, H, bg):
    """RGBA layer of the real car cut out of GHOSTS video frames spread over the run's last lap.

    Each instance: the synced frame for log step k, |frame - median plate| > 40 in a window around the projected
    position (sized from the local image scale), cleaned, the connected component nearest the projected point kept,
    feathered; instances are alpha-composited oldest first with alpha ramping GHOST_ALPHA. Cached as plates/*.png."""
    path = os.path.join(HERE, "plates", f"{clip}_cam{CAM}_ghosts{GHOSTS}.png")
    if os.path.exists(path):
        g = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        return np.dstack([g[:, :, 2::-1], g[:, :, 3]]).astype(float) / 255
    h, w = bg.shape[:2]
    rgb, a = np.zeros((h, w, 3)), np.zeros((h, w))
    bgf = bg.astype(np.int16)
    ks = ghost_steps(run)
    cap = cv2.VideoCapture(clip_video(folder, clip))
    for i, k in enumerate(ks):
        f = int(round(((run["ho"] + k) * DT + sync["off"]) * FPS))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        if not ok:
            continue
        im = im[:, :, ::-1].astype(np.int16)
        p = run["x"][k]
        u, v = project(H, p[None])[0]
        sc = max(np.linalg.norm(np.subtract(*project(H, np.array([p + [0.3, 0], p - [0.3, 0]])))),
                 np.linalg.norm(np.subtract(*project(H, np.array([p + [0, 0.3], p - [0, 0.3]])))))
        R = 0.85 * sc + 12
        x0, x1 = int(max(u - R, 0)), int(min(u + R, w))
        y0, y1 = int(max(v - 1.4 * R, 0)), int(min(v + 0.6 * R, h))
        d = np.abs(im[y0:y1, x0:x1] - bgf[y0:y1, x0:x1]).max(2)
        mk = (d > 40).astype(np.uint8)
        mk = cv2.morphologyEx(mk, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        mk = cv2.morphologyEx(mk, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        nl, lab, stats, cent = cv2.connectedComponentsWithStats(mk)
        if nl < 2:
            continue
        big = [j for j in range(1, nl) if stats[j, cv2.CC_STAT_AREA] > 0.05 * sc * sc]
        if not big:
            continue
        j = min(big, key=lambda j: np.hypot(*(cent[j] - [u - x0, v - y0])))
        mk = (lab == j).astype(np.uint8)
        # fill holes so the body reads solid
        ff = mk.copy(); cv2.floodFill(ff, np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8), (0, 0), 1)
        mk = mk | (1 - ff)
        al = cv2.GaussianBlur(mk.astype(float), (5, 5), 0) * np.interp(i, [0, GHOSTS - 1], GHOST_ALPHA)
        sl = (slice(y0, y1), slice(x0, x1))
        rgb[sl] = rgb[sl] * (1 - al[..., None]) + im[y0:y1, x0:x1] / 255 * al[..., None]
        a[sl] = a[sl] * (1 - al) + al
    # rgb is premultiplied by a; un-premultiply for display
    out = np.dstack([np.where(a[..., None] > 0, rgb / np.maximum(a, 1e-6)[..., None], 0), a])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    o8 = (np.clip(out, 0, 1) * 255).astype(np.uint8)
    cv2.imwrite(path, np.dstack([o8[:, :, 2::-1], o8[:, :, 3]]))
    return out


TUBE_FILL, TUBE_EDGE = "#e6e9ef", "#aab2c0"     # overhead: safety tube (+-max_ey about the plan)
TUBE_CAM_ALPHA = 0.30                          # camera: tube brightened by this much toward white


def tube(run):
    """Inner/outer edges (plan +- n * max_ey, closed) and the quads between them (the fig8 overlaps itself, so the
    band is drawn as quads along the line, as in make_sync_videos.py)."""
    pl = run["plan"]
    t = np.roll(pl, -1, 0) - np.roll(pl, 1, 0)
    n = np.c_[-t[:, 1], t[:, 0]] / np.linalg.norm(t, axis=1, keepdims=True)
    a, b = pl + n * run["max_ey"], pl - n * run["max_ey"]
    a, b = np.vstack([a, a[:1]]), np.vstack([b, b[:1]])
    quads = [np.array([a[i], a[i + 1], b[i + 1], b[i]]) for i in range(len(a) - 1)]
    return a, b, quads


def tube_overhead(ax, run):
    from matplotlib.collections import PolyCollection
    a, b, quads = tube(run)
    ax.add_collection(PolyCollection(quads, fc=TUBE_FILL, ec=TUBE_FILL, lw=0.3, zorder=1))
    for e in (a, b):
        ax.plot(e[:, 0], e[:, 1], color=TUBE_EDGE, lw=0.5, zorder=1.5)


def tube_camera(ax, run, H, shape):
    """Tube as one mask (no double alpha where it overlaps), brightened on the photo, thin dark edges."""
    a, b, quads = tube(run)
    m = np.zeros(shape[:2], np.uint8)
    for q in quads:
        cv2.fillPoly(m, [np.round(project(H, q) * 4).astype(np.int32)], 1, cv2.LINE_AA, shift=2)
    ax.imshow(np.dstack([np.ones(shape[:2] + (3,)), m * TUBE_CAM_ALPHA]), zorder=1, interpolation="antialiased")
    for e in (a, b):
        p = project(H, e)
        ax.plot(p[:, 0], p[:, 1], color="#3a3f4a", lw=0.5, alpha=0.8, zorder=1.5)


def project(H, xy):
    q = np.c_[xy, np.ones(len(xy))] @ H.T
    return q[:, :2] / q[:, 2:]


def crop_box(pts, w, h):
    """Bounding box of pts, padded, grown to ASPECT, kept inside the w x h image."""
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    px, py = PAD * (x1 - x0), PAD * (y1 - y0)
    x0, x1, y0, y1 = x0 - px, x1 + px, y0 - py, y1 + py
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bw = max(x1 - x0, (y1 - y0) / ASPECT)
    bh = bw * ASPECT
    x0 = np.clip(cx - bw / 2, 0, w - bw); y0 = np.clip(cy - bh / 2, 0, h - bh)
    return x0, x0 + bw, y0, y0 + bh


def trace(ax, p, color, lw, halo, z):
    ax.plot(p[:, 0], p[:, 1], color=color, lw=lw, solid_capstyle="round", zorder=z,
            path_effects=[pe.Stroke(linewidth=lw + 1.4, foreground=halo, alpha=0.75), pe.Normal()])


def main():
    sync = json.load(open(os.path.join(VIZ, "sync", "sync.json")))
    sync.update(json.load(open(os.path.join(VIZ, "sync", "sync_stage.json"))))     # practice clips, same fit

    # layout (inches), no text (the caption carries it). Per task row, left to right:
    # camera zero-shot | overhead practice 1, 2, 3 | camera after DistILC_hw
    FW, LM, RM, TDG, SEP = 7.16, 0.30, 0.02, 0.05, 0.12                 # LM: vertical row labels
    TDA = 1.22                                  # overhead panel height / width
    R = (FW - LM - RM - 2 * TDG - 2 * SEP) / (3 / TDA + 2 / ASPECT)     # panel height
    TDW, PW = R / TDA, R / ASPECT
    TM, RG, BM = 0.33, 0.12, 0.02                # TM: trial labels (and room for the practice-1 crash marker)
    FH = TM + 2 * R + RG + BM
    fig = plt.figure(figsize=(FW, FH))
    x_cam = [LM, FW - RM - PW]
    x_td = [LM + PW + SEP + k * (TDW + TDG) for k in range(3)]
    for k, (x, w) in enumerate([(x_cam[0], PW), *[(x, TDW) for x in x_td], (x_cam[1], PW)]):
        fig.text((x + w / 2) / FW, (FH - 0.04) / FH, COL_HEADS[k], ha="center", va="top",
                 fontweight="bold" if k == 4 else "normal", color=INK)

    for i, row in enumerate(ROWS):
        ybot = FH - TM - (i + 1) * R - i * RG
        fig.text((LM - 0.15) / FW, (ybot + R / 2) / FH, row["short"], rotation=90, ha="center", va="center",
                 color=INK)
        # ---- practice 1-3, overhead: one scale over the three runs and the plan
        runs = [load_run(sync[c]) for c in row["stage"]]
        allp = np.vstack([r["x"] for r in runs] + list(tube(runs[0])[:2]))
        (a0, b0), (a1, b1) = allp.min(0), allp.max(0)
        cx, cy = (a0 + a1) / 2, (b0 + b1) / 2
        hw = max((a1 - a0) / 2, (b1 - b0) / 2 / TDA) * 1.07
        for k, run in enumerate(runs):
            ax = fig.add_axes([x_td[k] / FW, ybot / FH, TDW / FW, R / FH])
            ax.set_xlim(cx - hw, cx + hw); ax.set_ylim(cy - hw * TDA, cy + hw * TDA)
            ax.set_aspect("equal"); ax.axis("off")
            tube_overhead(ax, run)
            pl = np.vstack([run["plan"], run["plan"][:1]])
            ax.plot(pl[:, 0], pl[:, 1], color=PLAN_TD, lw=0.9 * FS, ls=(0, (3, 2)), zorder=2)
            ax.plot(run["x"][:, 0], run["x"][:, 1], color=row["prac"], lw=1.0 * FS, solid_capstyle="round", zorder=3)
            footprints(ax, run, row["prac"], 4)
            if run["failed"]:
                ax.plot(*run["x"][-1], marker="x", ms=6 * FS, mew=2.0 * FS, color="white", zorder=5, clip_on=False)
                ax.plot(*run["x"][-1], marker="x", ms=6 * FS, mew=1.3 * FS, color=CRASH, zorder=6, clip_on=False)

        # ---- zero-shot and after, camera: one crop over both runs and the plan (the camera does not move)
        runs, imgs, Hs = [], [], []
        for clip in row["clips"]:
            s = sync[clip]
            run = load_run(s)
            im = plate(row["folder"], clip, s, run)
            Hs.append(np.diag([im.shape[1] / 640, im.shape[0] / 360, 1]) @ np.array(s["cams"][CAM]["H"]))
            runs.append(run); imgs.append(im)
        pts = np.vstack([project(H, r["x"]) for H, r in zip(Hs, runs)] + [project(Hs[1], runs[1]["plan"])])
        x0, x1, y0, y1 = crop_box(pts, imgs[0].shape[1], imgs[0].shape[0])
        for j, (clip, run, im, H, color) in enumerate(zip(row["clips"], runs, imgs, Hs, row["colors"])):
            ax = fig.add_axes([x_cam[j] / FW, ybot / FH, PW / FW, R / FH])
            ax.imshow((im.astype(float) * (1 - WASH) + 255 * WASH).astype(np.uint8), interpolation="antialiased")
            ax.imshow(ghosts(row["folder"], clip, sync[clip], run, H, im), zorder=4.5,
                      interpolation="antialiased")       # the real car, cut from frames over the last lap
            tube_camera(ax, run, H, im.shape)
            ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#c9ced8"); sp.set_linewidth(0.6)
            pl = project(H, np.vstack([run["plan"], run["plan"][:1]]))
            ax.plot(pl[:, 0], pl[:, 1], color="white", lw=2.0 * FS, alpha=0.7, zorder=3)     # halo under the dashes
            ax.plot(pl[:, 0], pl[:, 1], color=PLAN, lw=0.9 * FS, ls=(0, (3, 2)), zorder=3)
            p = project(H, run["x"])
            trace(ax, p, color, (1.2 if j == 0 else 1.0) * FS, "#333333" if j == 0 else "white", 4)
            if run["failed"]:
                ax.plot(*p[-1], marker="x", ms=6 * FS, mew=2.0 * FS, color="white", zorder=5)
                ax.plot(*p[-1], marker="x", ms=6 * FS, mew=1.3 * FS, color=CRASH, zorder=6)

    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"car_hw_photo_1202.{ext}"), dpi=300)
    print("wrote", os.path.join(OUT, "car_hw_photo_1202.{pdf,png}"), f"({FW:.2f} x {FH:.2f} in, panel h {R:.2f})")


if __name__ == "__main__":
    main()
