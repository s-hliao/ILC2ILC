"""Pogo flow figure in the style of the hero figure (media/hero_pogo_ilc.pdf) (2026-12-04, user: "generate the flow image
using scripts ... i need it to match the style of the hero image"; "take out the intermediate converging steps, and put the
drops off to the side. the star needs to be more transparent so that i can see the 80 jumps").

(then: "not beside its flow panel, condense them on the right as a seperate mini figure, also labeled")

Left: three flow panels, read left to right, each in a rounded box in the hero's stage colours:
  pi_0 in sim (reference, neutral) -> pi_0 on the robot (before, pink) -> [4 x DistILC_deploy] -> pi_4 (after, green).
  Background |V - V_sim,pi0| in tolerance units, arrows = next-apex map, dots = the 4 x 20 apexes of the perturbed
  validation drops, star = goal (translucent, under the dots).
Right: a separate mini figure, "one rollout under each policy" (2026-12-04, user: "instead of drops, say rollouts"): the three drops stacked like the hero's rollout panels
  (blue body path, apex target band h* +- 2 cm, the pogo glyph, speed bar = last apex speed vs v*, red = the gap),
  each labelled, with the hero's miss / on-target marks.
Data: flow_strip_data.npz, flow_hop_data.npz (from flow_strip_hop.py). Colours sampled from hero_pogo_ilc.pdf.
Writes ~/Documents/figs_1202/pogo_flow_hero_1202.{pdf,png}.
    ~/miniconda3/envs/llampc/bin/python paper/final/pogo_flow/flow_hero_1202.py
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtr
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerBase
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.expanduser("~/Documents/figs_1202")
D = np.load(os.path.join(HERE, "flow_strip_data.npz"))
HD = np.load(os.path.join(HERE, "flow_hop_data.npz"))      # rows: sim pi_0, real pi_0, pi_1 .. pi_4

# hero palette
BLUE, INK, NAVY, RED, AMBER, GREEN = "#2a78d6", "#222222", "#44597a", "#d03b3b", "#e69500", "#12866b"
BAND, TRACK, MUTED = "#e3e1da", "#efede8", "#5c5b57"
STAGE = {"sim": ("#f7f6f3", "#cfccc3"), "miss": ("#fcf1f1", "#eaa7a7"), "ok": ("#eef7f5", "#94c8bc")}
DOT = AMBER
CMAP = LinearSegmentedColormap.from_list("dev", ["#ffffff", "#dbe8f9", "#a9c8ef", "#6fa3e6", BLUE])
NORM = Normalize(0, 3)

for f in glob.glob("/usr/share/fonts/truetype/msttcorefonts/[Tt]imes*.ttf"):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Times New Roman", "STIXGeneral", "DejaVu Sans"], "mathtext.fontset": "stix",
                     "font.size": 7.5, "pdf.fonttype": 42})
FS, FS_SUB, FS_HEAD = 8.6, 7.6, 9.0       # (2026-12-04, user: "make the text larger and the image flatter")

N = len(D["vs"])
GOAL = D["goal"]
TOL = D["tol"]


def arrows_scaled(ax, X, Y, U, V, xs, ys, ncell, ref, clip=1.3):
    """portrait_style.arrows_scaled: arrows in axis fractions, the sim field's 0.9-quantile = 0.9 cell, clipped at 1.3."""
    u, v = U / xs, V / ys
    L = np.hypot(u, v)
    cell = 1.0 / ncell
    k = 0.9 * cell / ref
    f = np.where(L * k > clip * cell, clip * cell / np.maximum(L * k, 1e-12), 1.0) * k
    return ax.quiver(X, Y, u * f * xs, v * f * ys, angles="xy", scale_units="xy", scale=1.0, color=INK, alpha=0.75,
                     width=0.011, headwidth=3.2, headlength=3.6, zorder=4)


def glyph(fig, ax, x, z, phi, s=1.0):
    """the hero's pogo: blue rounded body, short rod, spring, foot (inches, about the data point (x, z)); phi = leg angle
    from straight down, foot ahead > 0."""
    tr = fig.dpi_scale_trans + mtr.ScaledTranslation(x, z, ax.transData)
    rot = mtr.Affine2D().rotate(phi) + tr
    w, h = 0.085 * s, 0.062 * s
    ax.add_patch(FancyBboxPatch((-w / 2, -h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={0.016 * s}", fc=BLUE,
                                ec=INK, lw=0.9, transform=tr, zorder=8, clip_on=False))
    y0, y1, y2 = -h / 2, -h / 2 - 0.03 * s, -h / 2 - 0.085 * s
    ax.plot([0, 0], [y0, y1], color=INK, lw=1.3, transform=rot, zorder=7, solid_capstyle="butt", clip_on=False)
    t = np.linspace(y1, y2, 9)
    ax.plot(np.r_[0, 0.014 * s * np.tile([1, -1], 4)[:7], 0], t, color=INK, lw=0.8, transform=rot, zorder=7,
            clip_on=False)
    ax.plot([0, 0], [y2, y2 - 0.018 * s], color=INK, lw=1.0, transform=rot, zorder=7, clip_on=False)


# the hero's status marks: thick round-capped strokes
CROSS = Path([(-1, -1), (1, 1), (-1, 1), (1, -1)], [Path.MOVETO, Path.LINETO, Path.MOVETO, Path.LINETO])
CHECK = Path([(-1, 0.05), (-0.3, -0.7), (1, 0.75)], [Path.MOVETO, Path.LINETO, Path.LINETO])
MARK = {"miss": (CROSS, RED), "ok": (CHECK, GREEN)}


def mark_kw(kind, ms=7, mew=1.8):
    m, c = MARK[kind]
    return dict(ls="none", marker=m, ms=ms, mfc="none", mec=c, mew=mew, solid_capstyle="round")


def status(ax, kind):
    ax.plot(0.9, 0.86, transform=ax.transAxes, zorder=9, clip_on=False, **mark_kw(kind))


class SpeedKey(HandlerBase):
    """legend handle: the hero's speed bar (track, blue speed, red gap, target tick)"""
    def create_artists(self, legend, orig, x0, y0, w, h, fs, trans):
        y, hb = y0 + 0.2 * h, 0.55 * h
        return [Rectangle((x0, y), w, hb, fc=TRACK, ec="none", transform=trans),
                Rectangle((x0, y), 0.45 * w, hb, fc=BLUE, ec="none", transform=trans),
                Rectangle((x0 + 0.45 * w, y), 0.2 * w, hb, fc=RED, alpha=0.6, ec="none", transform=trans),
                Line2D([x0 + 0.65 * w] * 2, [y0 - 0.05 * h, y0 + 0.95 * h], color=INK, lw=1.0, transform=trans)]


def drop_panel(fig, ax, X, PHI, ec, lv):
    """one perturbed drop, hero rollout-panel style (schematic vertical scale: ground just under the lowest body point)"""
    x, z, vx, vz, st = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 5]
    x0, x1 = x.min() - 0.06, x.max() + 0.14
    h = GOAL[1]
    zg = z.min() - 0.08                                       # drawn ground
    ax.add_patch(Rectangle((x0, h - TOL[0]), x1 - x0 - 0.1, 2 * TOL[0], fc=BAND, ec="none", zorder=1))
    ax.plot([x0, x1 - 0.1], [h, h], color=INK, lw=0.8, ls=(0, (3, 2.2)), zorder=2)
    ax.plot([x0 - 0.03, x1 + 0.03], [zg, zg], color=INK, lw=1.0, zorder=2, solid_capstyle="butt")
    ax.plot(x, z, color=BLUE, lw=1.4, zorder=3, solid_capstyle="round")
    glyph(fig, ax, x[-1], z[-1], PHI[-1] if st[-1] < 0.5 else np.arctan2(X[-1, 4] - x[-1], z[-1]), s=0.7)
    # speed bar under the ground: speed vs the goal v* (tick); red = the gap. The gap is the steady-state speed error
    # printed under the panel (lv: hops 10-15, 4 drops); its side (slow / fast) from this drop's last apex.
    ap = [j for j in range(1, len(X)) if st[j] < 0.5 and vz[j - 1] > 0 >= vz[j]]
    v = GOAL[0] + np.sign(vx[ap[-1]] - GOAL[0]) * lv
    span = h + 0.05 - (zg - 0.13)
    hb = 0.06 * span / 0.3
    yb = zg - 0.03 * span / 0.3 - hb
    bx0, bx1 = x0 + 0.08, x1 - 0.12
    m = lambda s: bx0 + (bx1 - bx0) * s / (2 * GOAL[0])
    ax.add_patch(Rectangle((bx0, yb), bx1 - bx0, hb, fc=TRACK, ec="none", zorder=2))
    ax.add_patch(Rectangle((bx0, yb), m(min(v, GOAL[0])) - bx0, hb, fc=BLUE, ec="none", zorder=3))
    if abs(v - GOAL[0]) > 0.25 * TOL[1]:          # gap shown once it is a visible fraction of the 0.1 m/s tolerance
        a, b = sorted((v, GOAL[0]))
        ax.add_patch(Rectangle((m(a), yb), m(b) - m(a), hb, fc=RED, alpha=0.6, ec="none", zorder=3))
    ax.plot([m(GOAL[0])] * 2, [yb - 0.3 * hb, yb + 1.3 * hb], color=INK, lw=1.0, zorder=4)
    ax.set_xlim(x0 - 0.05, x1 + 0.05)
    ax.set_ylim(yb - 0.6 * hb, h + 0.07)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor("white")
    for sp in ax.spines.values():
        sp.set_color(ec); sp.set_linewidth(1.0)


def check_overlaps(fig):
    """report any two texts (titles, labels, ticks, legend entries) whose boxes overlap, and any text leaving the figure"""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    T = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    B = [t.get_window_extent(r) for t in T]
    bad = 0
    for i in range(len(T)):
        b = B[i]
        if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > W + 0.5 or b.y1 > H + 0.5:
            print("  outside figure:", repr(T[i].get_text())); bad += 1
        for j in range(i + 1, len(T)):
            if b.overlaps(B[j]):
                print("  overlap:", repr(T[i].get_text()), "<->", repr(T[j].get_text())); bad += 1
    print("text overlaps:", bad)


def main():
    vs, hs, Vs = D["vs"], D["hs"], D["Vs"]
    VV, HH = np.meshgrid(vs, hs)
    xs, ys = vs[-1] - vs[0], hs[-1] - hs[0]
    ref = float(np.nanquantile(np.hypot(Vs[:, 1] / xs, Vs[:, 0] / ys), 0.9))
    sub = slice(None, None, 2)
    K = len(D["V"]) - 1
    P0, PK = r"\pi_{\phi^{(0)}}", rf"\pi_{{\phi^{{({K})}}}}"   # policy notation as the paper / hero (2026-12-04, user)
    TAG = {"sim": "reference", "miss": "before", "ok": "after"}   # under the title, so the pi_phi titles fit
    groups = [(Vs, D["Os"], 0, "sim", rf"${P0}$ in sim", f"${P0}$\nsim"),
              (D["V"][0], D["O"][0], 1, "miss", rf"${P0}$ at deployment", f"${P0}$\ndeploy"),
              (D["V"][K], D["O"][K], K + 1, "ok", rf"${PK}$ at deployment", f"${PK}$\ndeploy")]

    # layout, inches
    FW, LM, RM = 7.16, 0.19, 0.03          # LM holds the shared height label, outside all boxes (2026-12-04, user)
    YAX = 0.28                               # height ticks + label, inside the first box (2026-12-04, user: "left side still
                                             # has .56-.68 squished into the image")
    PADX, PADT, PADB = 0.06, 0.37, 0.33
    GAPS = (0.20, 0.34)                      # sim -> robot, robot -> after (small arrow + upright 4 x DistILC_deploy)
    CBW = 0.40                               # vertical deviation colour bar, right of the flow groups (2026-12-04, user:
                                             # "add the deviation from sim on the right vertical ... labels on one row")
    MGAP = 0.08                              # colour bar <-> rollout mini figure
    MW = 1.66                                # rollout mini figure width
    # (2026-12-04, user: "the left looks squished, have distilc deploy upright and the arrow be small to give the sides
    # space"): the flow panels take the remaining width
    FL, FLH = (FW - RM - LM - YAX - MW - MGAP - CBW - sum(GAPS)) / 3 - 2 * PADX, 0.80     # flow panel width, height
    BW = FL + 2 * PADX                       # flow group box width
    BOT, LEG = 0.03, 0.25                    # one legend row
    BH = PADB + FLH + PADT                    # box height
    FH = BOT + LEG + BH + 0.03
    fig = plt.figure(figsize=(FW, FH))
    yb0, y0 = BOT + LEG, BOT + LEG + PADB    # box bottom, flow panel bottom
    BWS = [BW + YAX, BW, BW]                 # box widths (the first holds the height axis)
    gxs = [LM, LM + BWS[0] + GAPS[0], LM + BWS[0] + BW + GAPS[0] + GAPS[1]]

    def box(x, w, bg, ec):
        fig.patches.append(FancyBboxPatch((x / FW, yb0 / FH), w / FW, BH / FH, boxstyle="round,pad=0,rounding_size=0.012",
                                          transform=fig.transFigure, fc=bg, ec=ec, lw=1.0, zorder=-5))

    def big_arrow(xa, xb, label=None):
        """short stage arrow; a label stands upright (rotated) to its left, centred on the boxes"""
        ya = (y0 + FLH / 2) / FH
        if label:
            fig.text((xa + 0.005) / FW, (yb0 + BH / 2) / FH, label, ha="left", va="center", rotation=90,
                     fontsize=FS_SUB, color=NAVY)
            xa += 0.15
        fig.patches.append(FancyArrowPatch((xa / FW, ya), (xb / FW, ya), transform=fig.transFigure, arrowstyle="-|>",
                                           mutation_scale=9, color=INK, lw=1.6, shrinkA=0, shrinkB=0))

    for i, (V, O, hi, kind, ttl, _) in enumerate(groups):
        gx = gxs[i]
        bg, ec = STAGE[kind]
        box(gx, BWS[i], bg, ec)
        ax0 = gx + BWS[i] - BW + PADX                                # flow panel left edge
        fig.text((ax0 + FL / 2) / FW, (yb0 + BH - 0.06) / FH, ttl, ha="center", va="top", fontsize=FS, color=INK)
        ax = fig.add_axes([ax0 / FW, y0 / FH, FL / FW, FLH / FH])
        dV = np.linalg.norm((V - Vs) / TOL, axis=1)
        ax.pcolormesh(VV, HH, dV.reshape(HH.shape), cmap=CMAP, norm=NORM, shading="gouraud", zorder=0)
        U, W = V[:, 1].reshape(HH.shape), V[:, 0].reshape(HH.shape)
        arrows_scaled(ax, VV[sub, sub], HH[sub, sub], U[sub, sub], W[sub, sub], xs, ys, (N - 1) // 2, ref)
        ax.plot(GOAL[0], GOAL[1], "*", ms=11, mfc=(1, 1, 1, 0.25), mec=(0.13, 0.13, 0.13, 0.55), mew=0.8, zorder=5)
        pts = O[1:].reshape(-1, 2)                                 # 20 hops x 4 drops = the 80 apexes
        ax.plot(pts[:, 1], pts[:, 0], "o", color=DOT, mec="white", mew=0.35, ms=3.0, alpha=0.9, zorder=6)
        ax.set_xlim(vs[0], vs[-1]); ax.set_ylim(hs[0], hs[-1])
        ax.set_xticks([0.4, 0.8, 1.2]); ax.set_yticks([0.56, 0.62, 0.68])
        ax.set_xticklabels(["40", "80", "120"])                  # speed in cm/s (2026-12-04, user: "go from m/s to cm per second")
        ax.tick_params(labelsize=FS_SUB, length=2, width=0.5, pad=1.5, colors=INK)
        if i:
            ax.set_yticklabels([])
        else:
            fig.text(0.09 / FW, (y0 + FLH / 2) / FH, r"apex height $z$ (m)", rotation=90, ha="center", va="center",
                     fontsize=FS_SUB, color=INK)        # outside the boxes: shared by all three panels
        ax.set_xlabel(r"apex speed $\dot{x}$ (cm/s)", fontsize=FS_SUB, labelpad=1)
        for sp in ax.spines.values():
            sp.set_color(ec); sp.set_linewidth(1.0)
        ax.text(0.5, 1.025, f"{TAG[kind]}, mean deviation {np.nanmean(dV):.2f}", transform=ax.transAxes, ha="center",  # unitless (user, 12-04)
                va="bottom", fontsize=FS_SUB - 0.4, color=MUTED)
    big_arrow(gxs[0] + BWS[0] + 0.03, gxs[1] - 0.03)
    big_arrow(gxs[1] + BW + 0.03, gxs[2] - 0.03, f"{K}$\\times$ DistILC$_\\mathrm{{deploy}}$")

    # ---- the drops: a separate, labelled mini figure on the right
    # deviation colour scale: vertical, beside the flow panels
    cax = fig.add_axes([(gxs[2] + BW + 0.08) / FW, y0 / FH, 0.07 / FW, FLH / FH])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, orientation="vertical")
    cb.set_ticks([])                         # no numbers, just the label (2026-12-04, user: "remove the labels of tol and 0 to 3")
    cb.outline.set_linewidth(0.4)
    cb.set_label("deviation from sim", fontsize=FS_SUB - 0.2, labelpad=2, color=INK)

    mx = gxs[2] + BW + CBW + MGAP
    box(mx, MW, "white", "#cfccc3")
    fig.text((mx + MW / 2) / FW, (yb0 + BH - 0.06) / FH, "one rollout under each policy", ha="center", va="top",
             fontsize=FS, color=INK)
    LBW, PR = 0.62, 0.05                     # row-label column, right pad
    top, bot = yb0 + BH - 0.27, yb0 + 0.02
    RH = (top - bot) / 3
    PH = RH - 0.14
    for r, (V, O, hi, kind, ttl, short) in enumerate(groups):
        ry = top - (r + 1) * RH + 0.14
        dax = fig.add_axes([(mx + LBW) / FW, ry / FH, (MW - LBW - PR) / FW, PH / FH])
        drop_panel(fig, dax, HD["X"][hi], HD["PHI"][hi], STAGE[kind][1], HD["LV"][hi])
        fig.text((mx + 0.07) / FW, (ry + PH * 0.5) / FH, short, ha="left", va="center", fontsize=FS_SUB, linespacing=1.15,
                 color=INK)
        if kind != "sim":
            lx = fig.add_axes([(mx + 0.25) / FW, (ry + PH * 0.5 - 0.015) / FH, 0.14 / FW, 0.14 / FH]); lx.axis("off")
            lx.set_xlim(-1, 1); lx.set_ylim(-1, 1)
            lx.plot(0, 0, **mark_kw(kind, 6.0, 1.7))
        fig.text((mx + LBW + (MW - LBW - PR) / 2) / FW, (ry - 0.015) / FH,
                 f"err. {HD['LH'][hi] * 100:.1f} cm, {HD['LV'][hi] * 100:.1f} cm/s", ha="center", va="top",
                 fontsize=FS_SUB - 0.5, color=MUTED)

    # legend row (hero style) + the deviation colour scale
    hs_ = [Line2D([], [], ls="none", marker="*", ms=9, mfc=(1, 1, 1, 0.25), mec=(0.13, 0.13, 0.13, 0.55), mew=0.8),
           Line2D([], [], ls="none", marker="o", color=DOT, mec="white", mew=0.35, ms=3.6),
           Line2D([], [], color=INK, lw=0.9, marker=">", ms=3, alpha=0.75),
           Line2D([], [], color=BLUE, lw=1.5),
           Line2D([], [], color=INK, lw=0.8, ls=(0, (3, 2.2))),
           Rectangle((0, 0), 1, 1),
           Line2D([], [], **mark_kw("miss", 5.5, 1.5)),
           Line2D([], [], **mark_kw("ok", 5.5, 1.5))]
    lb = ["goal", "apexes, 4 rollouts \u00d7 20 hops", "next-apex flow", "rollout", r"apex $z^\star\pm$2 cm",                 # hero notation (2026-12-04, user: "use z like the hero uses")
          r"speed $\dot{x}$ vs. $\dot{x}^\star$", "miss", "on target"]
    leg = fig.legend(hs_, lb, loc="lower left", bbox_to_anchor=(0.005, BOT / FH, 0.99, LEG / FH),
                     mode="expand", ncol=len(lb), frameon=False, fontsize=FS_SUB, handlelength=1.4, columnspacing=0.5,
                     handletextpad=0.3, borderaxespad=0, handler_map={Rectangle: SpeedKey()})

    check_overlaps(fig)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"pogo_flow_hero_1202.{ext}"), dpi=300)
    print("wrote", os.path.join(OUT, "pogo_flow_hero_1202.{pdf,png}"), f"({FW:.2f} x {FH:.2f} in)")


if __name__ == "__main__":
    main()
