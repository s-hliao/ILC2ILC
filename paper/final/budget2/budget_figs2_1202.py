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
INK, MUTED, GRID = "#222222", "#777777", "#e4e4e4"
# the pogo figures' colours / markers per arm (sim arms; the real-data arms reuse their source arm's colour)
# (2026-12-02) the user's colour coding, as pogo_budget_*_1202: ours red, PPO-based orange, RMA blue, FADA teal
RED, RED2, ORG, ORG2, BLU, TEAL = "#d7301f", "#ef6548", "#e08214", "#f2a93b", "#2f6fd0", "#2a9d8f"
STY = {"DistILC": (RED, "^", "-"), "DistILC + DR": (RED2, "v", "-"),
       "PPO + DR + DistILC": (ORG2, "^", "-"), "PPO + DR + PPO on robot": (ORG2, "", "--"), "PPO + DR + GPS": (ORG2, "x", "-."),
       "PPO": (ORG, "o", "-"), "PPO + DR": (ORG2, "^", "-"),
       "RMA": (BLU, "^", "-"), "RMA, zero-shot": (BLU, "^", "none"), "RMA + DistILC": (BLU, "s", "-"),
       "FADA": (TEAL, "h", "-"), "FADA + adaptation": (TEAL, "h", ":"), "FADA (RMA) + adaptation": (TEAL, "H", "-.")}
TITLES = {"A": "A: within DR\nparameter ranges", "B": "B: outside DR\nparameter ranges", "C": "C: outside the DR\nmodel class"}
SIM_N, HW_N = r"DistILC$_\mathrm{sim}$", r"DistILC$_\mathrm{hw}$"
LAB = {"sim": {"DistILC": SIM_N, "DistILC + DR": SIM_N + " + DR"},
       "real": {"DistILC": SIM_N + " + " + HW_N, "DistILC + DR": SIM_N + " + DR + " + HW_N, "PPO + DR + DistILC": "PPO + DR + " + HW_N,
                "RMA + DistILC": "RMA + " + HW_N, "PPO + DR + PPO on robot": r"PPO + DR + PPO$_\mathrm{hw}$",
                "FADA + adaptation": "FADA (from PPO + DR) + adaptation", "FADA (RMA) + adaptation": "FADA (from RMA) + adaptation"}}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=INK, labelsize=7, width=0.6, length=2.5)
    ax.grid(True, axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def draw(ax, arm, pts, xf, label, ycap=None):
    col, mk, ls = STY.get(arm, (MUTED, "o", "-"))
    a = np.array(sorted(pts), float)
    x = xf(a[:, 0])
    if ycap is not None and (a[:, 1] > ycap).any():     # (2026-11-07) off-scale: drawn at the cap with its value, never clipped silently
        for xi, yi in zip(x[a[:, 1] > ycap], a[a[:, 1] > ycap, 1]):
            ax.annotate(f"{yi:.0f}" if yi >= 100 else f"{yi:.1f}", (xi, ycap), xytext=(0, -9), textcoords="offset points", ha="center", fontsize=5.5, color=col)
        a[:, 1:] = np.minimum(a[:, 1:], ycap)
    if len(a) > 1 and ls != "none":
        ax.plot(x, a[:, 1], color=col, lw=1.1, ls=ls, marker=mk or None, ms=3.0, mec="white" if mk != "x" else col, mew=0.4 if mk != "x" else 0.9, label=label)
    else:
        ax.errorbar(x, a[:, 1], yerr=[a[:, 1] - a[:, 2], a[:, 3] - a[:, 1]], color=col, marker=mk,
                    ms=6 if mk == "*" else 4, ls="none", capsize=1.5, lw=0.8, label=label)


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
                draw(ax, arm, per[pk], xf, LAB[key].get(arm, arm), caps.get(pk))
        ax.set_title(f"{TITLES.get(pk, title)} ({n} {unit})", fontsize=7.5, color=INK, pad=3)
        ax.set_xticks(xf(np.array(ticks, float)))
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_xlabel(xlabel, color=INK)
        if D.get("ylim"):                                 # (2026-11-08) explicit limits, e.g. a relative-change figure
            ax.set_ylim(*D["ylim"])
        elif pk in caps:
            ax.set_ylim(0, caps[pk] * 1.03)
        elif share:
            ax.set_ylim(0, ymax * 1.03)
        else:
            ax.set_ylim(0, None)
    axs[0].set_ylabel(D.get("ylabel", "normalized error"), color=INK)
    if D.get("ref_line"):                                   # (2026-11-07) e.g. the crash score
        for ax in axs:
            ax.axhline(D["ref_line"][0], color=MUTED, lw=0.5, ls=":")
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
        fig.legend(h, l, loc="lower center", ncol=4, frameon=False, labelcolor=INK, handlelength=1.8, columnspacing=1.1,
                   bbox_to_anchor=(0.5, 0.0))
        for txt in fig.legends[-1].get_texts():
            if "DistILC" in txt.get_text():
                txt.set_fontweight("bold")
        fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=0.8)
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
