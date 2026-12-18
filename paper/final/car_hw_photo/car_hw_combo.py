"""Car hardware, the bottom two rows of car_hw_runs_1202 with the camera view beside them.

Each row (fast peanut, PPO+DR; drift figure-8, RMA) goes left to right through the trials: the zero-shot run traced
on the room camera (Cam 28) image, practice 1-3 as top-down mocap plots (as in car_hw_runs_1202), then the final run
on the camera image. Camera panels are exactly as in car_hw_photo.py (same plates, homographies, crop, styling).

Runs (viz2/FILMED_RUNS_1123.md): fast peanut 1124_rubber 00006 | 00007 00008 00009 | 00010;
drift figure-8 1123_plastic 00026 | 00035 00036 00038 | 00039 (00037 was a void flight, mocap dropout).
Paths are x[handover:, :2]; plan = plan x[:, :2] + track_offset.
Writes car_hw_combo_1202.{pdf,png} to ~/Documents/figs_1202/.
    ~/miniconda3/envs/llampc/bin/python paper/final/car_hw_photo/car_hw_combo.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import car_hw_photo as P   # fonts, colors, plates, projection, crop, trace

SESS = os.path.join(P.VIZ, "sessions")
PPO_PRAC, RMA_PRAC = "#f2a93b", "#5b8fe0"      # practice-column colors sampled from car_hw_runs_1202.png
PLAN_TD = "#9c9c9c"                            # the 1202 plan gray (top-down panels)
TD_HEADS = ["zero-shot", "practice 1", "practice 2", "practice 3", r"after DistILC$_{\mathbf{deploy}}$"]

ROWS = [dict(P.ROWS[0], session="1124_rubber", ids=(6, 7, 8, 9, 10), tcolors=(P.PPO_ZS, PPO_PRAC, PPO_PRAC,
                                                                              PPO_PRAC, P.PPO_FIN)),
        dict(P.ROWS[1], session="1123_plastic", ids=(26, 35, 36, 38, 39), tcolors=(P.RMA_ZS, RMA_PRAC, RMA_PRAC,
                                                                                RMA_PRAC, P.RMA_FIN))]


def load_session_run(session, i):
    r = np.load(os.path.join(SESS, session, f"res_{i:05d}.npz"))
    js = json.load(open(os.path.join(SESS, session, f"res_{i:05d}.json")))
    plan = np.load(os.path.join(P.VIZ, "plans_filmed", js["plan"] + ".npz"), allow_pickle=True)
    return dict(x=r["x"][int(r["handover"]):, :2], plan=plan["x"][:, :2] + np.array(js["track_offset"]),
                laps=js["laps"], failed=js["failed"])


def status(fig, x, y, run):
    txt = f"crash, {run['laps']:.1f} laps" if run["failed"] else f"{run['laps']:.0f} laps"
    fig.text(x, y, txt, ha="center", va="top", fontsize=8, color=P.CRASH if run["failed"] else P.MUTED)


def main():
    sync = json.load(open(os.path.join(P.VIZ, "sync", "sync.json")))

    # layout (inches). Row title above each row; per row: camera zero-shot | practice 1-3 top-down | camera after.
    FW, LM, RM = 7.16, 0.04, 0.04
    TDG, SEP = 0.05, 0.14                      # gaps: between top-downs, camera <-> top-down
    TDA = 1.22                                  # top-down panel height / width
    R = (FW - LM - RM - 2 * TDG - 2 * SEP) / (3 / TDA + 2 / P.ASPECT)     # panel height
    TDW, PW = R / TDA, R / P.ASPECT
    HEAD, TITLE, STAT, RG, LEG = 0.24, 0.20, 0.20, 0.06, 0.30
    FH = HEAD + 2 * (TITLE + R + STAT) + RG + LEG
    fig = plt.figure(figsize=(FW, FH))
    x_cam = [LM, FW - RM - PW]
    xs_td = [LM + PW + SEP + k * (TDW + TDG) for k in range(3)]
    cols = [(x_cam[0], PW), *[(x, TDW) for x in xs_td], (x_cam[1], PW)]
    for k, ((x, w), h) in enumerate(zip(cols, TD_HEADS)):
        fig.text((x + w / 2) / FW, (FH - HEAD + 0.03) / FH, h, ha="center", va="bottom", fontsize=9,
                 fontweight="bold" if k == 4 else "normal", color=P.INK)

    for i, row in enumerate(ROWS):
        ytop = FH - HEAD - i * (TITLE + R + STAT + RG) - TITLE - R      # bottom of this row's panels
        fig.text(LM / FW, (ytop + R + 0.05) / FH, row["label"], ha="left", va="bottom", fontsize=9,
                 fontstyle="italic", color=P.INK)

        # ---- practice 1-3, top-down: shared equal-aspect limits over the three runs and the plan
        runs = [load_session_run(row["session"], k) for k in row["ids"][1:4]]
        allp = np.vstack([r["x"] for r in runs] + [runs[0]["plan"]])
        (x0, y0), (x1, y1) = allp.min(0), allp.max(0)
        cx, cy, pad = (x0 + x1) / 2, (y0 + y1) / 2, 1.06
        hw = max((x1 - x0) / 2, (y1 - y0) / 2 / TDA) * pad
        for k, (run, col) in enumerate(zip(runs, row["tcolors"][1:4])):
            ax = fig.add_axes([xs_td[k] / FW, ytop / FH, TDW / FW, R / FH])
            ax.set_xlim(cx - hw, cx + hw); ax.set_ylim(cy - hw * TDA, cy + hw * TDA)
            ax.set_aspect("equal"); ax.axis("off")
            pl = np.vstack([run["plan"], run["plan"][:1]])
            ax.plot(pl[:, 0], pl[:, 1], color=PLAN_TD, lw=0.9, ls=(0, (3, 2)), zorder=2)
            ax.plot(run["x"][:, 0], run["x"][:, 1], color=col, lw=0.9, solid_capstyle="round", zorder=3)
            if run["failed"]:
                ax.plot(*run["x"][-1], marker="x", ms=5, mew=1.3, color=P.CRASH, zorder=5, clip_on=False)
            status(fig, (xs_td[k] + TDW / 2) / FW, (ytop - 0.03) / FH, run)

        # ---- zero-shot and after, on the camera (car_hw_photo.py styling)
        cruns, imgs, Hs = [], [], []
        for clip in row["clips"]:
            s = sync[clip]
            run = P.load_run(s)
            im = P.plate(row["folder"], clip, s, run)
            Hs.append(np.diag([im.shape[1] / 640, im.shape[0] / 360, 1]) @ np.array(s["cams"][P.CAM]["H"]))
            cruns.append(run); imgs.append(im)
        pts = np.vstack([P.project(H, r["x"]) for H, r in zip(Hs, cruns)] + [P.project(Hs[1], cruns[1]["plan"])])
        bx0, bx1, by0, by1 = P.crop_box(pts, imgs[0].shape[1], imgs[0].shape[0])
        for j, (run, im, H, col) in enumerate(zip(cruns, imgs, Hs, row["colors"])):
            ax = fig.add_axes([x_cam[j] / FW, ytop / FH, PW / FW, R / FH])
            ax.imshow((im.astype(float) * (1 - P.WASH) + 255 * P.WASH).astype(np.uint8), interpolation="antialiased")
            ax.imshow(P.ghosts(row["folder"], row["clips"][j], sync[row["clips"][j]], run, H, im), zorder=4.5,
                      interpolation="antialiased")       # the real car, cut from frames over the last lap
            ax.set_xlim(bx0, bx1); ax.set_ylim(by1, by0)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#c9ced8"); sp.set_linewidth(0.6)
            pl = P.project(H, np.vstack([run["plan"], run["plan"][:1]]))
            ax.plot(pl[:, 0], pl[:, 1], color="white", lw=2.0, alpha=0.7, zorder=3)
            ax.plot(pl[:, 0], pl[:, 1], color=P.PLAN, lw=0.9, ls=(0, (3, 2)), zorder=3)
            p = P.project(H, run["x"])
            light = j == 0
            P.trace(ax, p, col, 1.2 if light else 1.0, "#333333" if light else "white", 4)
            if run["failed"]:
                ax.plot(*p[-1], marker="x", ms=6, mew=2.0, color="white", zorder=5)
                ax.plot(*p[-1], marker="x", ms=6, mew=1.3, color=P.CRASH, zorder=6)
            status(fig, (x_cam[j] + PW / 2) / FW, (ytop - 0.03) / FH, run)

    handles = [Line2D([], [], color=PLAN_TD, lw=1.0, ls=(0, (3, 2))),
               Line2D([], [], color=PPO_PRAC, lw=1.5), Line2D([], [], color=RMA_PRAC, lw=1.5),
               Line2D([], [], color=P.CRASH, marker="x", ls="none", ms=6, mew=1.4)]
    fig.legend(handles, ["plan", "PPO+DR runs", "RMA runs", "crash / left the track"], loc="lower center",
               ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=2.2, columnspacing=2.2, fontsize=8.5)

    os.makedirs(P.OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(P.OUT, f"car_hw_combo_1202.{ext}"), dpi=300)
    print("wrote", os.path.join(P.OUT, "car_hw_combo_1202.{pdf,png}"), f"({FW:.2f} x {FH:.2f} in, panel h {R:.2f})")


if __name__ == "__main__":
    main()
