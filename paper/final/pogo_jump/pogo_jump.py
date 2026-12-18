"""Pogo stick hopping strip, drawn under the pogo flow figure (paper/final/pogo_flow/flow_strip.py): the 2-D SLIP pogo
of ilc_pogo/common.py over two hops, apex n -> apex n+1 -> apex n+2, i.e. what one arrow of the flow panels (the
next-apex map) is.

The model (common.py): a point mass on a massless spring leg (rest length l0). In flight the hip servo swings the leg
toward the commanded angle phi (from straight down, foot ahead > 0); touchdown when the foot reaches the ground; in
stance the foot is pinned and the spring pushes along the leg, its rest length pushed out by the thrust delta; liftoff
when the spring is back at rest. The state the flow panels plot is the flight apex (speed v, height h); the goal is
(v*, h*).

Schematic: spacing, arc widths and the apex differences are not to scale (a true-scale hop overlaps its own
snapshots, and the 2 cm tolerance would be invisible); leg angles, the compression and the pinned stance foot are drawn
as in the model. hop_strip(ax) draws into an equal-aspect axes; run this file alone for a preview
(~/Documents/figs_1202/pogo_jump_preview.png).
"""
import os

import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch

BLUE = "#2a6bcc"          # the pogo (as in method_pogo_ilc)
INK = "#222222"
MUTED = "#777777"
ORANGE = "#e0663a"        # thrust delta
PATH = "#9bb8e6"
GOALC = "#555555"

L0, DELTA = 1.0, 0.13
TH = 0.36                  # leg angle at touchdown (foot ahead) and, mirrored, at liftoff
LMIN = 0.70                # leg length at maximum compression
UP, LOW, R_BODY = 0.20, 0.16, 0.10      # rod above the spring, rod below it, body radius
HSTAR = 1.70               # goal apex height (display units)
YTOP = HSTAR + 0.62        # top of what hop_strip draws


def leg_xy(foot, L, th):
    """Body position for a leg of length L at angle th (from straight down, foot ahead of the body > 0)."""
    return foot + L * np.array([-np.sin(th), np.cos(th)])


def leg_dir(th):
    return np.array([np.sin(th), -np.cos(th)])


def pogo(ax, body, foot, alpha=1.0, thrust=0.0, z=5):
    """Body + leg: rod, spring (zigzag over what is left of the leg), rod, foot. thrust: the actuator's extension,
    drawn in orange at the top of the spring (it pushes the spring's rest length out)."""
    d = foot - body
    L = np.linalg.norm(d)
    u = d / L
    nrm = np.array([-u[1], u[0]])
    kw = dict(alpha=alpha, zorder=z, solid_capstyle="round")
    p1 = body + u * UP
    ax.plot(*np.c_[body, p1], color=INK, lw=1.3, **kw)
    if thrust > 0:
        p2 = p1 + u * thrust
        ax.plot(*np.c_[p1, p2], color=ORANGE, lw=3.0, **kw)
        p1 = p2
    p3 = foot - u * LOW
    m = 8
    t = np.linspace(0, 1, 2 * m + 1)
    w = np.r_[0, np.tile([1, -1], m)[:2 * m - 1], 0] * 0.06
    zz = p1 + np.outer(t, p3 - p1) + np.outer(w, nrm)
    ax.plot(zz[:, 0], zz[:, 1], color=INK, lw=0.8, **kw)
    ax.plot(*np.c_[p3, foot], color=INK, lw=1.3, **kw)
    ax.add_patch(Circle(foot, 0.03, fc=INK, ec="none", alpha=alpha, zorder=z))
    ax.add_patch(Circle(body, R_BODY, fc=BLUE, ec="white", lw=0.7, alpha=alpha, zorder=z + 1))


def arrow(ax, a, b, color=INK, lw=0.8, style="-|>", ms=6, z=6, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, zorder=z,
                                 shrinkA=0, shrinkB=0, **kw))


def flight(p, q, n=80):
    """Ballistic arc between apex p and a point q of the stance (z = p_z - c (x - p_x)^2)."""
    c = (p[1] - q[1]) / (q[0] - p[0]) ** 2
    x = np.linspace(p[0], q[0], n)
    return np.c_[x, p[1] - c * (x - p[0]) ** 2]


def stance(foot, n=50):
    s = np.linspace(0, 1, n)
    th = TH * (1 - 2 * s)
    L = L0 - (L0 - LMIN) * np.sin(np.pi * s) ** 1.2 + DELTA * s ** 2
    return np.array([leg_xy(foot, l, t) for l, t in zip(L, th)])


def hop_strip(ax, x0=0.0, gap=4.4, heights=(1.38, 1.60, 1.70), speeds=(0.55, 0.85, 1.0), fs=7):
    """Two hops: apexes at x0, x0 + gap, x0 + 2 gap with the given heights (display units, goal HSTAR) and speed arrow
    lengths. Returns the drawn x extent."""
    xa = [x0 + k * gap for k in range(3)]
    A = [np.array([x, h]) for x, h in zip(xa, heights)]
    feet = [np.array([(xa[k] + xa[k + 1]) / 2, 0.0]) for k in range(2)]
    lo_x, hi_x = x0 - 1.4, xa[-1] + 1.9

    # ground
    ax.plot([lo_x, hi_x], [0, 0], color=INK, lw=0.8, zorder=2)
    for x in np.arange(lo_x + 0.05, hi_x, 0.16):
        ax.plot([x, x - 0.1], [0, -0.1], color=MUTED, lw=0.35, zorder=1)
    # goal apex height
    ax.plot([lo_x, hi_x], [HSTAR, HSTAR], color=GOALC, lw=0.6, ls=(0, (4, 2)), zorder=2)
    ax.text(hi_x + 0.1, HSTAR, r"$h^*$", ha="left", va="center", fontsize=fs, color=INK)

    for k, foot in enumerate(feet):
        td, lo = leg_xy(foot, L0, TH), leg_xy(foot, L0 + DELTA, -TH)
        f1, f2 = flight(A[k], td), flight(A[k + 1], lo)
        for seg in (f1, f2):
            ax.plot(seg[:, 0], seg[:, 1], color=PATH, lw=0.9, ls=(0, (3, 2)), zorder=3)
        st = stance(foot)
        ax.plot(st[:, 0], st[:, 1], color=PATH, lw=1.4, zorder=3)
        pogo(ax, td, foot, alpha=0.9 if k == 0 else 0.35, z=4)
        pogo(ax, leg_xy(foot, LMIN, 0.0), foot, alpha=0.35, z=4)
        pogo(ax, lo, foot, thrust=DELTA, alpha=0.9 if k == 0 else 0.35, z=4)
        if k == 0:
            ax.text(td[0] - 0.2, td[1] - 0.05, "touchdown", ha="right", va="top", fontsize=fs - 0.5, color=MUTED)
            ax.text(lo[0] + 0.2, lo[1] - 0.05, "liftoff", ha="left", va="top", fontsize=fs - 0.5, color=MUTED)
            u = leg_dir(-TH)
            pd = lo + u * (UP + DELTA / 2)
            ax.text(pd[0] + 0.2, pd[1] - 0.32, r"thrust $\delta$", ha="left", va="center", fontsize=fs, color=ORANGE)
            ax.text(foot[0], -0.16, "stance", ha="center", va="top", fontsize=fs - 0.5, color=MUTED,
                    fontstyle="italic")

    # apexes: the pogo in flight, its leg swinging toward phi; (h, v) labels; speed arrows
    swing = 0.24
    for k, (a, v) in enumerate(zip(A, speeds)):
        pogo(ax, a, a + L0 * leg_dir(swing))
        arrow(ax, a + [R_BODY + 0.05, 0], a + [R_BODY + 0.05 + v, 0], ms=5, lw=0.8)
        sub = ["n", "n+1", "n+2"][k]
        ax.text(a[0] - 0.16, a[1] + 0.06, rf"$(v_{{{sub}}},\, h_{{{sub}}})$", ha="right", va="bottom", fontsize=fs,
                color=INK, zorder=7, bbox=dict(fc="white", ec="none", pad=0.6))
    # phi on the first apex
    a = A[0]
    ax.plot(*np.c_[a, a + [0, -0.72]], color=MUTED, lw=0.5, ls=(0, (2, 2)), zorder=4)
    ax.add_patch(Arc(a, 1.0, 1.0, theta1=-90, theta2=-90 + np.degrees(swing), color=INK, lw=0.6, zorder=6))
    ax.text(a[0] + 0.36, a[1] - 0.5, r"$\phi$", ha="left", va="top", fontsize=fs, color=INK)

    # the return map: apex n -> apex n+1 (one arrow of the flow panels)
    yt = HSTAR + 0.32
    arrow(ax, (A[0][0] + 0.9, yt), (A[1][0] - 1.3, yt), color=INK, lw=0.6, ms=5)
    ax.text((A[0][0] + A[1][0]) / 2 - 0.2, yt + 0.06, r"one hop under $\pi$ = one flow arrow above",
            ha="center", va="bottom", fontsize=fs - 0.5, color=INK)
    return lo_x, hi_x + 0.6


if __name__ == "__main__":
    import glob
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in glob.glob("/usr/share/fonts/truetype/msttcorefonts/[Tt]imes*.ttf"):
        font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": ["Times New Roman", "DejaVu Sans"], "mathtext.fontset": "stix",
                         "pdf.fonttype": 42})
    lo, hi = -1.5, 2 * 4.4 + 2.6
    fig = plt.figure(figsize=(7.16, 7.16 * (YTOP + 0.4) / (hi - lo)))
    ax = fig.add_axes([0, 0, 1, 1])
    hop_strip(ax)
    ax.set_xlim(lo, hi); ax.set_ylim(-0.4, YTOP); ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(os.path.expanduser("~/Documents/figs_1202/pogo_jump_preview.png"), dpi=300)
