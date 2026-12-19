"""(2026-12-03, user: "a very small pogo stick jumping below each flow diagram to show how it is converging") flow_strip.py +
a strip under each panel: one perturbed drop (the most perturbed validation drop) flown for HOP_T s on that panel's system under its
policy, the stick drawn every SNAP s, with ground ticks at the goal pace (0.8 m/s x t). Hop data in flow_hop_data.npz. Writes
pogo_flow_hop.{pdf,png}; flow_strip.py / pogo_flow.pdf are unchanged.
Pogo: the hardware stage re-converging the closed-loop flow, one thin row read left to right (2026-10-30, the paper
version of presentation_2026-10-26/scripts/flow_iters_pogo.py; user: "it needs to be thin, along a line going left to
right", no orange lines, the individual points instead).
  panels      the real offset stick under pi_0 (corrupted) .. pi_4 (ours, nominal sim, servo leg: runs/v3/nom_s0_curve),
              after the sim under pi_0 (the reference the stage pulls toward), leftmost
  background  |V - V_sim,pi0| in tolerance units (2 cm apex, 0.1 m/s), white = the sim's field
  arrows      the apex-to-apex return map (next apex - apex) at the goal (0.8 m/s, 0.62 m)
  points      the apexes of 4 perturbed drops x 20 hops (where the old orbit lines turned); star = goal (2026-10-30, user: no tolerance box)
The fields are computed once into flow_strip_data.npz (delete it to recompute). Full text width (7.16 in), Times as the
other paper/final figures. Writes pogo_flow.{pdf,png} to paper/final/.
    POGO_LEG=servo python paper/final/pogo_flow/flow_strip.py      (the pogo env: needs log/dilc/flows/pogo/flows_pogo)
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)                                          # paper/final
DATA = os.path.join(HERE, "flow_strip_data.npz")
FL = "/home/henry/ilc_ws/log/dilc/flows"
SERVO = "/home/henry/ilc_ws/log/pogo_servo"
ROBOT, ARM = "real_offset", "nom_s0"
GOAL = np.array((0.8, 0.62))                                         # (apex speed m/s, apex height m)
N, K = 13, 4


def compute():
    sys.path[:0] = [FL, f"{FL}/pogo"]
    import flows_pogo as fp
    assert fp.C.LEG == "servo"
    R = f"{SERVO}/runs/v3/{ARM}_curve"
    pols = [f"{SERVO}/runs/nom_s0/policy_pick.npz"] + [f"{R}/it{k}/{ROBOT}_policy.npz" for k in (1, 2, 3)] + [f"{R}/{ROBOT}_policy.npz"]
    g = GOAL
    hs = np.linspace(g[1] - 0.08, g[1] + 0.08, N)
    vs = np.linspace(g[0] - 0.5, g[0] + 0.5, N)
    VV, HH = np.meshgrid(vs, hs)
    flat = np.stack([HH.ravel(), VV.ravel()], -1)
    Gl = np.repeat(g[None], len(flat), 0)
    X0, Gr = fp.drop_apexes(g[None])

    def field(p, system):
        return fp.fly_hop(p, flat[:, 0], flat[:, 1], Gl, system)[0] - flat, fp.orbit(p, X0, Gr, system, hops=fp.N_HOPS)

    Vs, Os = field(pols[0], "sim")
    V, O = zip(*[field(p, ROBOT) for p in pols])
    np.savez(DATA, vs=vs, hs=hs, Vs=Vs, Os=Os, V=np.array(V), O=np.array(O), tol=np.array(fp.TOL), goal=g)


HOP = os.path.join(HERE, "flow_hop_data.npz")
HOP_T, SNAP, DROP = 2.0, 0.25, 1


def compute_hops():
    """10 s of each of the 4 validation drops per panel. Per apex the task error max(|h - h*| / 2 cm, |vx - v*| / 0.1 m/s)
    (the stage's error rows, C.ERR_SCALE); late = mean over hops 10-15 and the 4 drops (the steady state). The strip
    draws drop DROP's first HOP_T s."""
    os.environ.setdefault("POGO_LEG", "servo")
    sys.path[:0] = ["/home/henry/ilc_ws/src/ilc_pogo"]
    import pogo_paths  # noqa: F401  (ilc_pogo's folders)
    import common as C
    import policies
    import real_pogo as rp
    assert C.LEG == "servo"
    R = f"{SERVO}/runs/v3/{ARM}_curve"
    pols = [f"{SERVO}/runs/nom_s0/policy_pick.npz"] * 2 + [f"{R}/it{k}/{ROBOT}_policy.npz" for k in (1, 2, 3)] + [f"{R}/{ROBOT}_policy.npz"]
    systems = ["sim"] + [ROBOT] * (K + 1)
    G = np.repeat(GOAL[None], 4, 0)
    x0 = rp.start_states(G, 1.0, np.random.default_rng(C.VAL_SEED))
    T, Ts = int(round(10.0 / C.DT)), int(round(HOP_T / C.DT))
    X, PHI, LATE, LH, LV = [], [], [], [], []
    for p, s_ in zip(pols, systems):
        pp = dict(C.NOMINAL) if s_ == "sim" else rp.robot_params(s_)
        res = rp.simulate(policies.as_policy(p), G, x0, pp, T)
        assert not res["failed_end"].any()
        late, lh, lv = [], [], []
        for d in range(4):
            xd = res["x"][d]
            ap = [t for t in range(1, T) if xd[t, 5] < 0.5 and xd[t - 1, 3] > 0 >= xd[t, 3]]
            late.append(apex_err(xd[ap[9:15]], C.ERR_SCALE).mean())
            lh.append(np.abs(xd[ap[9:15], 1] - GOAL[1]).mean())
            lv.append(np.abs(xd[ap[9:15], 2] - GOAL[0]).mean())
        X.append(res["x"][DROP, :Ts + 1])
        PHI.append(res["x"][DROP, :Ts + 1, 6] + pp.get("phi_off", 0.0))
        LATE.append(np.mean(late))
        LH.append(np.mean(lh))
        LV.append(np.mean(lv))
    np.savez(HOP, X=np.array(X), PHI=np.array(PHI), LATE=np.array(LATE), LH=np.array(LH), LV=np.array(LV), dt=C.DT, l0=C.NOMINAL["l0"], tol=C.ERR_SCALE)


def apex_err(xa, tol):
    return np.maximum(np.abs(xa[:, 1] - GOAL[1]) / tol[0], np.abs(xa[:, 2] - GOAL[0]) / tol[1])


def draw_hop(ax, X, PHI, dt, l0, ink, run, lh, lv):
    """one drop: the body trail, the stick at every apex (older = lighter) and at mid-stance (faint), the goal apex height,
    each apex dot coloured by its task error on the flow panels' scale; label = the steady-state error (hops 10-15, 4 drops)."""
    ax.axhline(0, color="#777777", lw=0.5)
    ax.axhline(GOAL[1], color="#8a8a8a", lw=0.5, ls=(0, (2, 1.5)), zorder=1)
    ax.plot(X[:, 0], X[:, 1], color="#9a9a9a", lw=0.55, zorder=2)
    vz, st = X[:, 3], X[:, 5]
    idx = [0]
    for j in range(1, len(X)):
        if st[j] < 0.5 and vz[j - 1] > 0 >= vz[j] and (j - idx[-1]) * dt > 0.1:
            idx.append(j)
    for j in [j for j in range(1, len(X) - 1) if st[j] > 0.5 and X[j - 1, 1] > X[j, 1] <= X[j + 1, 1]]:
        ax.plot([X[j, 0], X[j, 4]], [X[j, 1], 0.0], color=ink, lw=0.45, alpha=0.25, solid_capstyle="round", zorder=3)
    for n, j in enumerate(idx):
        x, z = X[j, 0], X[j, 1]
        fp = (X[j, 4], 0.0) if st[j] > 0.5 else (x + l0 * np.sin(PHI[j]), z - l0 * np.cos(PHI[j]))
        a = 0.35 + 0.65 * n / max(1, len(idx) - 1)
        ax.plot([x, fp[0]], [z, fp[1]], color=ink, lw=0.6, alpha=a, solid_capstyle="round", zorder=3)
        ax.plot(x, z, "o", color=run, mec="white", mew=0.3, ms=2.8, alpha=a, zorder=4)
    ax.text(0.5, -0.06, f"err. {lh * 100:.1f} cm, {lv:.3f} m/s", transform=ax.transAxes, ha="center",
            va="top", fontsize=5.6, color="#444444")
    ax.set_aspect("equal")
    ax.set_xlim(-0.1, GOAL[0] * HOP_T + 0.15)
    ax.set_ylim(-0.02, 0.70)
    ax.axis("off")


def main():
    if not os.path.exists(DATA):
        compute()
    if not os.path.exists(HOP):
        compute_hops()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    sys.path[:0] = [FL]
    import portrait_style as ps

    for f in glob.glob("/usr/share/fonts/truetype/msttcorefonts/[Tt]imes*.ttf"):
        font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": ["Times New Roman", "TeX Gyre Termes", "Nimbus Roman", "STIXGeneral", "DejaVu Sans"],
                         "mathtext.fontset": "stix", "font.size": 7, "pdf.fonttype": 42})
    D = np.load(DATA)
    vs, hs, Vs, tol, g = D["vs"], D["hs"], D["Vs"], D["tol"], D["goal"]
    VV, HH = np.meshgrid(vs, hs)
    xs, ys = vs[-1] - vs[0], hs[-1] - hs[0]
    rl = ps.ref_len(Vs[:, 1], Vs[:, 0], xs, ys)
    sub = slice(None, None, 2)                                       # arrows on every other grid node (7 x 7)
    panels = [(D["V"][k], D["O"][k], rf"$\pi_{k}$" + (" (real, before)" if k == 0 else "")) for k in range(K + 1)]
    panels.insert(0, (Vs, D["Os"], r"sim, $\pi_0$ (reference)"))   # (2026-10-30, user: the reference on the left, as before)

    fig, AX = plt.subplots(2, len(panels), figsize=(7.16, 2.0), sharey="row", gridspec_kw={"height_ratios": [1.0, 0.36]})
    axs, hax = AX[0], AX[1]
    for i, (ax, (V, O, ttl)) in enumerate(zip(axs, panels)):
        dV = np.linalg.norm((V - Vs) / tol, axis=1)
        im = ps.background(ax, VV, HH, dV.reshape(HH.shape))
        Vx, Vh = V[:, 1].reshape(HH.shape), V[:, 0].reshape(HH.shape)
        q = ps.arrows_scaled(ax, VV[sub, sub], HH[sub, sub], Vx[sub, sub], Vh[sub, sub], xs, ys, (N - 1) // 2, ref=rl)
        q.width, q.headwidth, q.headlength = 0.009, 3.2, 3.6
        q.set_alpha(0.75)
        pts = O.reshape(-1, 2)                                       # every drop's every apex (h, v)
        ax.plot(pts[:, 1], pts[:, 0], "o", color=ps.RUN, mec="white", mew=0.3, ms=2.4, zorder=6, clip_on=True)
        ax.plot(g[0], g[1], "*", color="white", mec=ps.INK, mew=0.6, ms=6.5, zorder=7)
        ax.set_xlim(vs[0], vs[-1])
        ax.set_ylim(hs[0], hs[-1])
        ax.set_title(ttl, fontsize=7.5, pad=9)
        # (2026-10-30, user: the deviation back, as "mean error", in the panel's caption line rather than a box)
        ax.text(0.5, 1.02, f"mean error {np.nanmean(dV):.2f}", transform=ax.transAxes, ha="center", va="bottom",
                fontsize=6, color="#555555")
        ax.set_xticks([0.4, 0.8, 1.2])
        ax.tick_params(labelsize=6, length=2, width=0.5, pad=1.5)
        for s in ax.spines.values():
            s.set_linewidth(0.5)
            s.set_color("#777777")
    axs[0].set_yticks([0.56, 0.62, 0.68])
    axs[0].set_ylabel("apex height (m)", fontsize=7, labelpad=1.5)
    fig.subplots_adjust(left=0.062, right=0.925, top=0.85, bottom=0.12, wspace=0.2, hspace=0.42)
    p0 = axs[0].get_position()
    for ax in axs:
        ax.set_xlabel("apex speed (m/s)", fontsize=6, labelpad=0.5)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], ls="none", marker="*", color="white", mec=ps.INK, mew=0.6, ms=6.5),
                Line2D([], [], ls="none", marker="o", color=ps.RUN, mec="white", mew=0.3, ms=3),
                Line2D([], [], color=ps.INK, lw=0.8, marker=">", ms=2.5, alpha=0.75),
                Line2D([], [], color="#8a8a8a", lw=0.6, ls=(0, (2, 1.5)))],
               ["goal", "apexes of 4 perturbed drops (20 hops each)", "next-apex flow",
                "goal apex height (below)"],
               loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=4, frameon=False, fontsize=6, handlelength=1.4,
               columnspacing=1.0, handletextpad=0.4)
    for a, b in zip(axs[1:-1], axs[2:]):                             # left-to-right reading: an arrow between the iterations
        p, n = a.get_position(), b.get_position()
        fig.text((p.x1 + n.x0) / 2, p.y0 + p.height / 2, r"$\rightarrow$", ha="center", va="center", fontsize=7, color=ps.INK)
    p = axs[-1].get_position()
    cax = fig.add_axes([p.x1 + 0.012, p.y0, 0.009, p.height])
    cb = fig.colorbar(im, cax=cax, extend="max")
    Hd = np.load(HOP)
    for i, ax in enumerate(hax):
        draw_hop(ax, Hd["X"][i], Hd["PHI"][i], float(Hd["dt"]), float(Hd["l0"]), ps.INK, ps.RUN, Hd["LH"][i], Hd["LV"][i])
    cb.set_ticks([0, 1, 2, 3])
    cb.set_label("deviation from sim", fontsize=6, labelpad=2)
    cb.ax.tick_params(labelsize=5.5, length=1.5, width=0.4)
    cb.outline.set_linewidth(0.4)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"pogo_flow_hop.{ext}"), dpi=300)
    print("->", OUT)


if __name__ == "__main__":
    main()
