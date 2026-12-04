"""
portrait_style.py (2026-10-22): ONE look for the three domains' vector-field portraits (pogo apex map, car state
slices, quad goal plane), so the figures read as a set:
  columns     sim pi_0 (the reference) | real pi_0 (corrupted) | real pi_1 .. pi_K (the stage's re-correction)
  background  |V - V_sim,pi0| in the domain's tolerance units: one blue sequential ramp, white = no deviation, fixed
              0..VMAX (clipped above, the colorbar says so) -- the same scale in every domain
  arrows      the field V, dark ink
  marks       goal = white star (ink edge); real runs (orbits / crossings / fixed point) = orange (categorical slot 2,
              surface ring); training goals = open ink circles; fall = critical-red x (status colour, never alone:
              always in the legend)
Colours: the dataviz skill's reference palette (sequential blue 100..500 -- capped at 500 so ink arrows keep >= 4:1 on
the darkest cell; categorical slot 2; status critical; text tokens).
"""
import matplotlib
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#d9d8d4"
RUN, FALL = "#eb6834", "#d03b3b"
CMAP = LinearSegmentedColormap.from_list("dev", [SURFACE, "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf"])
VMAX = 3.0
NORM = Normalize(0.0, VMAX)
CB_LABEL = "deviation from the sim field |V - V_sim,π₀|  (tolerance units)"


def col_title(kind, k=None, extra=""):
    if kind == "sim":
        return "sim, π₀  (reference)"
    return f"real, π{_sub(k)}" + ("  (corrupted)" if k == 0 else "") + (f"\n{extra}" if extra else "")


def _sub(k):
    return "".join("₀₁₂₃₄₅₆₇₈₉"[int(c)] for c in str(k))


def rc():
    matplotlib.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.titlecolor": INK, "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.grid": False, "legend.frameon": False,
        "legend.fontsize": 8})


def background(ax, X, Y, D, tri=False):
    """D: deviation in tolerance units on a grid (X, Y 2-D) or scattered points (tri=True)"""
    if tri:
        return ax.tripcolor(X, Y, D, shading="gouraud", cmap=CMAP, norm=NORM)
    return ax.pcolormesh(X, Y, D, cmap=CMAP, norm=NORM, shading="gouraud")


def arrows(ax, X, Y, U, V, **kw):
    kw.setdefault("angles", "xy")
    kw.setdefault("scale_units", "xy")
    kw.setdefault("scale", 1.0)
    return ax.quiver(X, Y, U, V, color=INK, alpha=0.85, width=0.005, headwidth=3.5, headlength=4, zorder=4, **kw)


def arrows_scaled(ax, X, Y, U, V, xspan, yspan, ncell, q=0.9, clip=1.3, ref=None):
    """arrows in axis-fraction units: the q-quantile arrow is ~0.9 grid cell (ncell cells per axis), longer ones clipped
    at `clip` cells -- direction everywhere, relative size up to the clip (one-hop maps move further than a cell).
    ref: the length (axis fractions) that maps to 0.9 cell -- pass the sim field's q-quantile so every column of a row
    shares one scale"""
    import numpy as np
    u, v = np.asarray(U, float) / xspan, np.asarray(V, float) / yspan
    L = np.hypot(u, v)
    cell = 1.0 / ncell
    if ref is None:
        ref = np.nanquantile(L, q) if np.isfinite(L).any() and np.nanquantile(L, q) > 0 else 1.0
    k = 0.9 * cell / ref
    Ls = L * k
    f = np.where(Ls > clip * cell, clip * cell / np.maximum(Ls, 1e-12), 1.0) * k
    return arrows(ax, X, Y, u * f * xspan, v * f * yspan)


def ref_len(U, V, xspan, yspan, q=0.9):
    import numpy as np
    return float(np.nanquantile(np.hypot(np.asarray(U, float) / xspan, np.asarray(V, float) / yspan), q))


def goal(ax, x, y):
    ax.plot(x, y, "*", color="white", mec=INK, mew=1.0, ms=13, zorder=7)


def runs(ax, x, y, line=False):
    if line:
        ax.plot(x, y, "-", color=RUN, lw=1.0, alpha=0.8, zorder=5)
    else:
        ax.plot(x, y, "o", color=RUN, mec=SURFACE, mew=1.0, ms=4.5, zorder=6)


def fixed_point(ax, x, y):
    ax.plot(x, y, "o", color=RUN, mec=SURFACE, mew=1.5, ms=8, zorder=6)


def train_goals(ax, x, y):
    ax.plot(x, y, "o", mfc="none", mec=INK, mew=1.2, ms=9, zorder=6)


def falls(ax, x, y):
    ax.plot(x, y, "x", color=FALL, ms=7, mew=2.0, zorder=7)


def finish(fig, axs, title, legend, cb_label=CB_LABEL):
    """colorbar (clipped above VMAX), a one-row legend of the marks used, the title"""
    import matplotlib.pyplot as plt
    sm = plt.cm.ScalarMappable(norm=NORM, cmap=CMAP)
    cb = fig.colorbar(sm, ax=axs, shrink=0.75, pad=0.015, extend="max")
    cb.set_label(cb_label, fontsize=8, color=INK2)
    cb.outline.set_edgecolor(GRID)
    H = {"goal": Line2D([], [], ls="", marker="*", color="white", mec=INK, ms=11, label="goal"),
         "orbit": Line2D([], [], color=RUN, lw=1.2, label="real runs"),
         "fixed": Line2D([], [], ls="", marker="o", color=RUN, mec=SURFACE, ms=7, label="their fixed point"),
         "cross": Line2D([], [], ls="", marker="o", color=RUN, mec=SURFACE, ms=5, label="real runs crossing here"),
         "train": Line2D([], [], ls="", marker="o", mfc="none", mec=INK, ms=8, label="training goals"),
         "fall": Line2D([], [], ls="", marker="x", color=FALL, mew=2, ms=7, label="fall")}
    fig.legend(handles=[H[k] for k in legend], loc="lower center", ncol=len(legend), bbox_to_anchor=(0.45, -0.02))
    fig.suptitle(title, fontsize=10, color=INK)
