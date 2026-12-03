"""Car hardware path overlays (11-22..24 set): plan vs zero-shot vs after DistILC_hw."""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R = '/home/henry/hw_results/car_1122_1124'
OUT = '/tmp/claude-1009/-home-henry-ilc-ws/7d0b8e2b-7de4-4a0e-8e5f-5066c296f188/scratchpad/carhw/car_hw_paths'
PANELS = [  # title, plan, zero-shot run, after run
    ('PPO+DR, rubber, peanut', 'mocap_peanutM_b0_free_x110', '1124_rubber/res_00000', '1124_rubber/res_00004'),
    ('PPO+DR, rubber, faster peanut', 'mocap_peanutM_b0_free_x115', '1124_rubber/res_00006', '1124_rubber/res_00010'),
    ('RMA, plastic, drift figure-8', 'mocap_fig8R125_b18_f1123_k105_rot25', '1123_plastic/res_00026', '1123_plastic/res_00039'),
]
GRAY, ZS, AFT = '#9c9c9c', '#f47230', '#257de0'
plt.rcParams.update({'font.family': 'serif', 'font.size': 7, 'axes.linewidth': 0.5, 'pdf.fonttype': 42})
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.1))
for ax, (title, plan, zs, af) in zip(axs, PANELS):
    p = np.load(f'{R}/plans_filmed/{plan}.npz')
    off = np.array(json.load(open(f'{R}/sessions/{af}.json')).get('track_offset', [0, 0]))
    pxy = p['xy'] + off
    ax.plot(pxy[:, 0], pxy[:, 1], color=GRAY, lw=1.0, ls='--', zorder=1)
    for run, col, lw in ((zs, ZS, 1.0), (af, AFT, 1.0)):
        d = np.load(f'{R}/sessions/{run}.npz'); j = json.load(open(f'{R}/sessions/{run}.json'))
        xy = d['x_true'][:, :2]
        ax.plot(xy[:, 0], xy[:, 1], color=col, lw=lw, alpha=0.9, zorder=2)
        if j.get('crash'):
            ax.plot(*xy[-1], marker='X', ms=8, color=col, mec='white', mew=1.0, zorder=3)
    ax.set_title(title, fontsize=7.5)
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color('#cccccc')
h = [plt.Line2D([], [], color=GRAY, ls='--', lw=1), plt.Line2D([], [], color=ZS, lw=1),
     plt.Line2D([], [], color=AFT, lw=1), plt.Line2D([], [], color=ZS, marker='X', ls='', ms=7, mec='white')]
fig.legend(h, ['plan', 'zero-shot', r'after DistILC$_\mathrm{hw}$', 'crash'], loc='lower center', ncol=4, frameon=False, fontsize=7)
fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.6)
fig.savefig(OUT + '.pdf'); fig.savefig(OUT + '.png', dpi=200)
print('ok')
