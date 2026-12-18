"""Car hardware, every run drawn out (2026-12-02): rows = arms, columns = zero-shot, the three practice trials, the final
evaluation. Data: ~/hw_results/car_1122_1124 (sessions as flown). Colours follow the pogo figures: PPO-based orange, RMA blue,
plan gray dashed; zero-shot light, practice trials mid, final (after DistILC_hw) dark."""
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import paper_style  # noqa: E402  (shared rc: fonts, size; OUT = ../figures)
import json, os, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')   # copied from ~/hw_results/car_1122_1124 (sessions as flown)
OUT = paper_style.OUT
ORG = ("#f6c27a", "#f2a93b", "#c96a0b")      # zero-shot, practice, final
BLU = ("#9dbdf0", "#5b8fe0", "#1f4fa8")
INK, MUTED, PLAN = "#222222", "#777777", "#9c9c9c"
ARMS = [  # label, plan, colours, [(column title, run)]
    ("PPO+DR, rubber tires, peanut", "mocap_peanutM_b0_free_x110", ORG,
     ["1124_rubber/res_00000", "1124_rubber/res_00001", "1124_rubber/res_00002", "1124_rubber/res_00003", "1124_rubber/res_00004"]),
    ("PPO+DR, rubber tires, faster peanut", "mocap_peanutM_b0_free_x115", ORG,
     ["1124_rubber/res_00006", "1124_rubber/res_00007", "1124_rubber/res_00008", "1124_rubber/res_00009", "1124_rubber/res_00010"]),
    ("RMA, plastic tires, drift figure-8", "mocap_fig8R125_b18_f1123_k105_rot25", BLU,
     ["1123_plastic/res_00026", "1123_plastic/res_00035", "1123_plastic/res_00036", "1123_plastic/res_00038", "1123_plastic/res_00039"]),
]
COLS = ["zero-shot", "practice 1", "practice 2", "practice 3", r"after DistILC$_\mathrm{deploy}$"]
fig, axs = plt.subplots(len(ARMS), 5, figsize=(7.16, 4.6))
for r, (label, plan, cols, runs) in enumerate(ARMS):
    p = np.load(f'{R}/plans_filmed/{plan}.npz')
    first = json.load(open(f'{R}/sessions/{runs[-1]}.json'))
    pxy = p['xy'] + np.array(first.get('track_offset', [0, 0]))
    allxy = []
    for c, run in enumerate(runs):
        ax = axs[r, c]
        d = np.load(f'{R}/sessions/{run}.npz'); j = json.load(open(f'{R}/sessions/{run}.json'))
        xy = d['x_true'][:, :2]; allxy.append(xy)
        col = cols[0] if c == 0 else cols[2] if c == 4 else cols[1]
        ax.plot(pxy[:, 0], pxy[:, 1], color=PLAN, lw=0.8, ls='--', zorder=1)
        ax.plot(xy[:, 0], xy[:, 1], color=col, lw=0.9, zorder=2)
        crash = bool(j.get('crash'))
        if crash:
            ax.plot(*xy[-1], marker='X', ms=6, color='#c0392b', mec='white', mew=0.8, zorder=3)
        laps = j.get('laps', 0)
        txt = f"crash, {laps:.1f} laps" if crash else f"{laps:.0f} laps" if abs(laps - round(laps)) < 0.06 else f"{laps:.1f} laps"
        ax.text(0.5, -0.04, txt, transform=ax.transAxes, ha='center', va='top', fontsize=6.5,
                color='#c0392b' if crash else MUTED)
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        if r == 0:
            ax.set_title(COLS[c], fontsize=7.5, color=INK, pad=3, fontweight='bold' if c == 4 else 'normal')
    A = np.vstack(allxy + [pxy]); lo, hi = A.min(0) - 0.1, A.max(0) + 0.1
    for c in range(5):
        axs[r, c].set_xlim(lo[0], hi[0]); axs[r, c].set_ylim(lo[1], hi[1])
    axs[r, 0].text(-0.08, 0.5, label, transform=axs[r, 0].transAxes, rotation=90, ha='right', va='center', fontsize=7, color=INK)
h = [plt.Line2D([], [], color=PLAN, ls='--', lw=0.9), plt.Line2D([], [], color=ORG[1], lw=1), plt.Line2D([], [], color=BLU[1], lw=1),
     plt.Line2D([], [], color='#c0392b', marker='X', ls='', ms=6, mec='white')]
fig.legend(h, ['plan', 'PPO+DR runs', 'RMA runs', 'crash / left the track'], loc='lower center', ncol=4, frameon=False, fontsize=7)
fig.tight_layout(rect=(0.03, 0.05, 1, 1), h_pad=1.2, w_pad=0.3)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'car_hw_runs_1202.{ext}'), dpi=300)
print('ok')
