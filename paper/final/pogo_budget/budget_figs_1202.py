"""Pogo data budgets by dynamics coverage tier (A: inside the DR range; B: extrapolated along DR axes; C: outside the
model class, robots where positivity holds), normalized error max(apex / 2 cm, |dv| / 0.1 m/s) with a fall = 5,
mean and 95 % cluster-bootstrap CI over (seed, robot, goal), frozen test pass (seed 4301), 3 seeds:
  pogo_budget_sim   zero-shot error vs simulated hours of training data (every arm from the same 1.8 h Raibert clone)
  pogo_budget_real  error vs real rollouts per robot (0 = zero-shot)

Data: budget_data.json, made by ~/ilc_ws/log/pogo_servo/budget_data.py (rerun it, then this, to refresh).
Full text width (7.16 in), Times: Times New Roman text with STIX math, as method_diagram.py. Writes
pogo_budget_{sim,real}.{pdf,png} to paper/final/ (the generator lives in its own folder).
    python paper/final/pogo_budget/budget_figs.py      (any python with matplotlib)
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)                                          # paper/final

for f in glob.glob("/usr/share/fonts/truetype/msttcorefonts/[Tt]imes*.ttf"):
    font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Times New Roman", "TeX Gyre Termes", "Nimbus Roman", "STIXGeneral", "DejaVu Sans"],
                     "mathtext.fontset": "stix", "font.size": 7, "pdf.fonttype": 42})

INK = "#222222"
MUTED = "#777777"
GRID = "#e4e4e4"
TIERS = [("A", "A: within DR\nparameter ranges"), ("B", "B: outside DR\nparameter ranges"), ("C", "C: outside the DR\nmodel class")]
# arm -> (color, marker, linestyle); colors as the pogo data figures
# (2026-12-02, user: the cleaner colour coding of their version) colour = starting policy family: ours red, PPO-based orange,
# RMA blue, FADA teal; solid = with DistILC_hw (or the plain arm), dashed / dotted = baselines
RED, RED2, ORG, ORG2, BLU, TEAL = "#d7301f", "#ef6548", "#e08214", "#f2a93b", "#2f6fd0", "#2a9d8f"
STY = {"DistILC": (RED, "^", "-"),
       "DistILC + DR": (RED2, "v", "-"),
       "PPO": (ORG, "o", "-"),
       "PPO + DR": (ORG2, "^", "-"),
       "PPO + DR + DistILC": (ORG2, "^", "-"),
       "PPO + DR + PPO on robot": (ORG2, "", "--"),
       "PPO + DR + GPS": (ORG2, "x", "-."),
       "RMA (DR)": (BLU, "^", "-"),
       "RMA (DR), zero-shot": (BLU, "^", "none"),
       "RMA + DistILC": (BLU, "s", "-"),
       "FADA (DR)": (TEAL, "h", "-"),
       "FADA (DR) + adaptation": (TEAL, "h", ":"),
       "FADA (RMA) + adaptation": (TEAL, "H", "-.")}
SIM_END = {"DistILC": 33.0, "DistILC + DR": 33.0}     # (2026-10-30, user: "end ours at around 30 sim hours")
# legend names: subscript sim = the simulation stage, hw = the hardware (real-robot) stage (the paper's \oursS / \oursH)
SIM_N, HW_N = r"DistILC$_\mathrm{sim}$", r"DistILC$_\mathrm{hw}$"
LAB = {"sim": {"DistILC": SIM_N, "DistILC + DR": SIM_N + " + DR"},
       "real": {"DistILC": SIM_N + " + " + HW_N, "DistILC + DR": SIM_N + " + DR + " + HW_N,
                "PPO + DR + DistILC": "PPO + DR + " + HW_N, "PPO + DR + PPO on robot": r"PPO + DR + PPO$_\mathrm{hw}$",
                "RMA + DistILC": "RMA + " + HW_N, "FADA (DR) + adaptation": "FADA (from PPO + DR) + adaptation",
                "FADA (RMA) + adaptation": "FADA (from RMA) + adaptation"}}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=INK, labelsize=7, width=0.6, length=2.5)
    ax.tick_params(which="minor", length=1.5, width=0.4, colors=MUTED)
    ax.grid(True, axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def draw(ax, arm, pts, xf, label):
    col, mk, ls = STY[arm]
    a = np.array(pts, float)
    x = xf(a[:, 0])
    if len(a) > 1 and ls != "none":
        ax.plot(x, a[:, 1], color=col, lw=1.1, ls=ls, marker=mk or None, ms=3.0, mec="white" if mk != "x" else col, mew=0.4 if mk != "x" else 0.9, label=label)
    else:
        ax.errorbar(x, a[:, 1], yerr=[a[:, 1] - a[:, 2], a[:, 3] - a[:, 1]], color=col, marker=mk,
                    ms=4, ls="none", capsize=1.5, lw=0.8, label=label)


def panel_fig(D, key, xf, xticks, xlabel, name, ytop=None):
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.4 if key == "sim" else 2.7), sharey=True)   # (2026-11-10) real: 9 arms, 3 legend rows
    ymax = max(p[3] for arm in D[key].values() for pts in arm.values() for p in pts)
    for ax, (t, title) in zip(axs, TIERS):
        style(ax)
        for arm, per in D[key].items():
            pts = per.get(t)
            if key == "sim" and arm in ("RMA (DR)", "FADA (DR)") and pts and D["sim"].get("PPO", {}).get(t):
                # (2026-10-30, user: extend RMA, then FADA) RMA's teacher starts from the same 1.8 h Raibert clone
                # (runs/bc/policy_bc.npz) as every other arm, and FADA's hours are that clone + PPO + DR to its snapshot + its own
                # collection: both curves begin at that shared start point, as PPO's / PPO + DR's do
                pts = [D["sim"]["PPO"][t][0]] + pts
            if key == "sim" and arm in SIM_END and pts:
                pts = [p for p in pts if p[0] <= SIM_END[arm]]
            if arm == "RMA + DistILC" and pts and len(pts) == 1:
                continue        # best iteration = the zero-shot policy (A / B): the RMA zero-shot marker already shows it
            if pts:
                draw(ax, arm, pts, xf, LAB[key].get(arm, arm).replace(" (DR)", ""))   # (2026-10-30, user: no "(DR)" on RMA / FADA)
        ax.set_title(f"{title} ({len(D['tiers'][t])} robots)", fontsize=7.5, color=INK, pad=3)
        xt, xl = xticks
        ax.set_xticks(xf(np.array(xt, float)))
        ax.set_xticklabels(xl)
        ax.set_xlabel(xlabel, color=INK)
        ax.set_ylim(0, ytop or ymax * 1.03)   # ytop: curves above it run off the top edge, clipped at the frame
    axs[0].set_ylabel("normalized error", color=INK)
    hl = {}
    for ax in axs:                                       # union over panels (RMA + DistILC_hw is drawn on C only)
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            hl.setdefault(ll, hh)
    l, h = list(hl), list(hl.values())
    fig.legend(h, l, loc="lower center", ncol=4 if key == "sim" else 3, frameon=False, labelcolor=INK, handlelength=1.8,
               columnspacing=1.1, bbox_to_anchor=(0.5, 0.0))
    for txt in fig.legends[-1].get_texts():          # our method's arms in bold, as in the user's version
        if "DistILC" in txt.get_text():
            txt.set_fontweight("bold")
    fig.tight_layout(rect=(0, 0.15 if key == "sim" else 0.215, 1, 1), w_pad=1.0)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    D = json.load(open(os.path.join(HERE, "budget_data.json")))
    DB = json.load(open(os.path.join(HERE, "budget_data_best.json")))   # (2026-11-11) real panel: best-iteration rule (pogo_best_iter.py)
    panel_fig(D, "sim", np.log10, ([2, 5, 10, 30, 100, 500], ["2", "5", "10", "30", "100", "500"]),
              "simulated hours (zero-shot)", "pogo_budget_sim_1202", ytop=5.2)   # (2026-10-30, user: FADA's line runs out of frame; "expand the range": 3.5 -> 4.5; C's start (4.73, CI 5.04) hidden: -> 5.2)
    real_x = lambda n: np.log2(1.0 + n)                       # 0 (zero-shot) at the left, rollouts on a log scale
    panel_fig(DB, "real", real_x, ([0, 12, 36, 96, 384], ["0", "12", "36", "96", "384"]),
              "real rollouts per robot", "pogo_budget_real_1202")
    print("->", OUT)
