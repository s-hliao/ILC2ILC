"""budget_figs2.py DATA.json NAME (2026-11-06, paper/FIGURE_PLAN_1106.md figures 1 / 2 / 4 / 5): the pogo budget figures
(final/pogo_budget/budget_figs.py: style, colours, legend names) for the car and the quadruped, panels from the data file.
DATA.json: {"panels": [[key, title, n_units, unit_word], ...],
            "sim":  {arm: {panel: [[sim_hours, mean, lo, hi], ...]}},
            "real": {arm: {panel: [[real_episodes_per_unit, mean, lo, hi], ...]}},
            "real_ticks": [0, 2, 8, ...], "real_label": "real laps per car", "ylabel": "normalized error"}
Writes NAME_sim.{pdf,png} and NAME_real.{pdf,png} to paper/final/ (either part may be absent)."""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # paper/final
for f in glob.glob("/usr/share/fonts/truetype/msttcorefonts/[Tt]imes*.ttf"):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Times New Roman", "TeX Gyre Termes", "Nimbus Roman", "STIXGeneral", "DejaVu Sans"],
                     "mathtext.fontset": "stix", "font.size": 7, "pdf.fonttype": 42})

# (2026-12-03, user: "larger symbols and text, especially the line graphs, but keep current size") the figure is
# 7.16 in wide but placed at \linewidth (3.5 in), so everything prints at ~0.49x: FS scales every font / line / marker.
FS = 1.55
FT = 1.2   # (2026-12-05, user: "make font sizes ... bigger"): fonts only, x1.2 (lines / markers keep FS)
plt.rcParams.update({"font.size": 7 * FS * FT})
INK, MUTED, GRID = "#222222", "#777777", "#e4e4e4"
# the pogo figures' colours / markers per arm (sim arms; the real-data arms reuse their source arm's colour)
# (2026-12-02) the user's colour coding, as pogo_budget_*_1202: ours red, PPO-based orange, RMA blue, FADA teal
RED, RED2, ORG, ORG2, BLU, TEAL = "#d7301f", "#ef6548", "#e08214", "#f2a93b", "#2f6fd0", "#2a9d8f"
# (2026-12-03, user) as pogo_budget_*_1202: colour = starting family (DistILC_sim red, PPO orange, RMA blue, FADA teal);
# marker ^ = a DistILC arm, o = everything else; within a colour the line style tells the arms apart
DASH = (0, (2, 1.4))   # (2026-12-03, user: "the dashes for distilcsim with no dr have to be way more apparent" / "no long dash, short dash or dots"): short dashes; with DR = solid
STY = {"DistILC": (RED, "^", DASH), "DistILC + DR": (RED, "^", "-"),
       "PPO + DR + DistILC": (ORG, "^", "-"), "PPO + DR + PPO on robot": (ORG, "o", "--"), "PPO + DR + GPS": (ORG, "o", "-."),
       "PPO": (ORG, "o", ":"), "PPO + DR": (ORG, "o", "-"),
       "RMA": (BLU, "o", "-"), "RMA, zero-shot": (BLU, "o", "none"), "RMA + DistILC": (BLU, "^", "-"),
       "FADA": (TEAL, "o", "-"), "FADA + adaptation": (TEAL, "o", ":"), "FADA (RMA) + adaptation": (TEAL, "o", "-.")}
TITLES = {"A": "A: within DR ranges", "B": "B: outside DR ranges", "C": "C: outside DR model class"}   # (2026-12-03) one line, larger font
SIM_N, HW_N = r"DistILC$_\mathrm{train}$", r"DistILC$_\mathrm{deploy}$"   # \dilcT, \dilcD (2026-12-03)
LAB = {"sim": {"DistILC": SIM_N, "DistILC + DR": SIM_N + " + DR"},
       "real": {"DistILC": SIM_N + " + " + HW_N, "DistILC + DR": SIM_N + " + DR + " + HW_N, "PPO + DR + DistILC": "PPO + DR + " + HW_N,
                "RMA + DistILC": "RMA + " + HW_N, "PPO + DR + PPO on robot": r"PPO + DR + PPO$_\mathrm{deploy}$",
                "FADA + adaptation": "FADA (PPO + DR)", "FADA (RMA) + adaptation": "FADA (RMA)"}}   # (2026-12-03) shortened for the larger font


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
        ax.spines[s].set_linewidth(0.6 * FS)
    ax.tick_params(colors=INK, labelsize=7 * FS * FT, width=0.6 * FS, length=2.5 * FS)
    ax.grid(True, axis="y", color=GRID, lw=0.5 * FS)
    ax.set_axisbelow(True)


def draw(ax, arm, pts, xf, label, ycap=None, key="real"):
    col, mk, ls = STY.get(arm, (MUTED, "o", "-"))
    a = np.array(sorted(pts), float)
    x = xf(a[:, 0])
    if ycap is not None and (a[:, 1] > ycap).any():     # (2026-11-07) off-scale: drawn at the cap with its value, never clipped silently
        for xi, yi in zip(x[a[:, 1] > ycap], a[a[:, 1] > ycap, 1]):
            ax.annotate(f"{yi:.0f}" if yi >= 100 else f"{yi:.1f}", (xi, ycap), xytext=(0, -9), textcoords="offset points", ha="center", fontsize=5.5 * FS * FT, color=col)
        a[:, 1:] = np.minimum(a[:, 1:], ycap)
    if len(a) > 1 and ls != "none":
        # (2026-12-03, user: "distilcsim should be a circle until it gets the distilc hw"): a DistILC arm's points are ^ only once
        # DistILC_hw has been applied (real rollouts > 0); its zero-shot point, and DistILC_sim alone (sim panel), are o
        if mk == "^" and (key == "sim" or a[0, 0] == 0):
            tri = [i for i in range(len(a)) if key != "sim" and a[i, 0] > 0]
            ax.plot(x, a[:, 1], color=col, lw=1.1 * FS, ls=ls, zorder=2)
            for idx, m in ((tri, "^"), ([i for i in range(len(a)) if i not in tri], "o")):
                if idx:
                    ax.plot(x[idx], a[idx, 1], color=col, ls="none", marker=m, ms=3.0 * FS, mec="white", mew=0.4 * FS, zorder=2.1)
            ax.plot([], [], color=col, lw=1.1 * FS, ls=ls, marker="o" if key == "sim" else "^", ms=3.0 * FS, mec="white",
                    mew=0.4 * FS, label=label)                 # legend proxy
            return
        ax.plot(x, a[:, 1], color=col, lw=1.1 * FS, ls=ls, marker=mk or None, ms=3.0 * FS, mec="white" if mk != "x" else col, mew=(0.4 if mk != "x" else 0.9) * FS, label=label)
    else:
        ax.errorbar(x, a[:, 1], yerr=[a[:, 1] - a[:, 2], a[:, 3] - a[:, 1]], color=col, marker=mk,
                    ms=(6 if mk == "*" else 4) * FS, ls="none", capsize=1.5 * FS, lw=0.8 * FS, label=label)


def panel_fig(D, key, xf, ticks, xlabel, name):
    P = D["panels"]
    share = D.get("sharey", True)
    fig, axs = plt.subplots(1, len(P), figsize=(D.get("figw", 7.16), 2.6), sharey=share)
    axs = np.atleast_1d(axs)
    ymax = max(p[3] for per in D[key].values() for pts in per.values() for p in pts)
    caps = D.get("ycap", {})                                # (2026-11-07) per-panel y cap: {panel: y}
    for ax, (pk, title, n, unit) in zip(axs, P):
        style(ax)
        for arm, per in D[key].items():
            if all(len(v) <= 1 for v in per.values()):     # (2026-12-03, user) no continuation (best iteration = zero-shot): not drawn
                continue
            if per.get(pk):
                draw(ax, arm, per[pk], xf, LAB[key].get(arm, arm), caps.get(pk), key)
        ax.set_title(TITLES.get(pk, f"{title} ({n} {unit})"), fontsize=7.5 * FS * FT, color=INK, pad=3)   # (2026-12-03) counts: in the caption
        ax.set_xticks(xf(np.array(ticks, float)))
        ax.set_xticklabels([str(t) for t in ticks])
        if ax is axs[len(axs) // 2]:
            ax.set_xlabel(xlabel, color=INK)          # (2026-12-03) once, under the middle panel
        if D.get("ylim"):                                 # (2026-11-08) explicit limits, e.g. a relative-change figure
            ax.set_ylim(*D["ylim"])
        elif pk in caps:
            ax.set_ylim(0, caps[pk] * 1.03)
        elif share:
            ax.set_ylim(0, ymax * 1.03)
        else:
            ax.set_ylim(0, None)
    axs[0].set_ylabel({"% change vs own zero-shot": "% vs zero-shot"}.get(D.get("ylabel"), D.get("ylabel", "normalized error")), color=INK)
    if D.get("ref_line"):                                   # (2026-11-07) e.g. the crash score
        for ax in axs:
            ax.axhline(D["ref_line"][0], color=MUTED, lw=0.5 * FS, ls=":")
    h, l = [], []
    for ax in axs:                                          # every arm once, whichever panel has it
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    ORDER = ["DistILC", "DistILC + DR", "PPO + DR + DistILC", "PPO + DR + PPO on robot", "FADA + adaptation",
             "FADA (RMA) + adaptation", "PPO + DR + GPS", "RMA", "RMA + DistILC"]       # (2026-12-03, user) the pogo figure's order
    rank = [ORDER.index(a) if a in ORDER else len(ORDER) for a in (next((k for k in D[key] if LAB[key].get(k, k) == ll), ll) for ll in l)]
    h, l = [h[i] for i in np.argsort(rank, kind="stable")], [l[i] for i in np.argsort(rank, kind="stable")]
    if D.get("legend_right"):                               # (2026-11-10) one-panel figures: the legend beside the panel
        fig.legend(h, l, loc="center right", ncol=1, frameon=False, labelcolor=INK, handlelength=1.8, bbox_to_anchor=(1.0, 0.5))
        fig.tight_layout(rect=(0, 0, D["legend_right"], 1))
    else:
        fig.legend(h, l, loc="lower center", ncol=3, frameon=False, labelcolor=INK, handlelength=1.7, handletextpad=0.4, columnspacing=0.6, labelspacing=0.2,
                   bbox_to_anchor=(0.5, 0.0), borderaxespad=0.4, borderpad=0.1)   # (2026-12-05) no padding under the legend
        for txt in fig.legends[-1].get_texts():
            if "DistILC" in txt.get_text():
                txt.set_fontweight("bold")
        fig.canvas.draw()                            # leave exactly the legend's height free below the panels
        lb = fig.legends[-1].get_window_extent().transformed(fig.transFigure.inverted()).y1
        fig.tight_layout(rect=(0, lb + 0.03, 1, 1), w_pad=0.6, pad=0.15)   # (2026-12-05, user: "leave some space for the legend to breathe")   # (2026-12-05, user: "use the white space ... to extend the graphs")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    D = json.load(open(sys.argv[1]))
    name = sys.argv[2]
    if D.get("sim"):
        hrs = sorted({p[0] for per in D["sim"].values() for pts in per.values() for p in pts})
        cand = [0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]
        ticks = [t for t in cand if hrs and hrs[0] * 0.7 <= t <= hrs[-1] * 1.4] or cand
        panel_fig(D, "sim", np.log10, ticks, "simulated hours (zero-shot)", f"{name}_sim")
    if D.get("real"):
        panel_fig(D, "real", lambda n: np.log2(1.0 + n), D.get("real_ticks", [0, 12, 36, 96, 384]),
                  D.get("real_label", "real episodes per robot"), f"{name}_real")
    print("->", OUT)
