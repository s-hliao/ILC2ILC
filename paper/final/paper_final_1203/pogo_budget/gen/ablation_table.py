#!/usr/bin/env python3
"""
ablation_table.py (2026-10-26): ablation.sh + simdata_curve.sh -> the DR / no-DR table (sim data, zero-shot, real-trial
phase) and two figures (servo leg, validation goals, 3 seeds; success = mean over the 6 sticks):
  fig_sim_data.png    zero-shot success vs the sim data a policy was trained on (log x); the curves of the snapshot
                      runs (ours, PPO no DR, PPO + DR) and one mark per arm (filled = DR, open = no DR)
  fig_real_data.png   success vs real trials per stick for every arm's real-trial phase (the optimal variant of each
                      method drawn bold)
-> ablation_table.md, fig_sim_data.png, fig_real_data.png (this directory).
"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = f"{HERE}/runs"
V3 = f"{R}/v3"
SEEDS = (0, 1, 2)


def log_hours(d, event=None):
    """the sim hours a run logged (its 'done' line, or the last line of an event kind)"""
    f = f"{d}/log.jsonl"
    if not os.path.exists(f):
        return np.nan
    h = np.nan
    for l in open(f):
        j = json.loads(l)
        if "sim_hours" in j and (event is None or j.get("event") == event):
            h = j["sim_hours"]
    return h


BC = log_hours(f"{R}/bc")


def succ(path):
    """mean success over the sticks of one summary.json, or nan"""
    if not os.path.exists(path):
        return np.nan
    ev = json.load(open(path))["eval"]
    return 100 * float(np.mean([v["success"] for v in ev.values()]))


def fada_hours(arm, s, src_hours):
    p = f"{V3}/{arm}_s{s}_zs/summary.json"
    if not os.path.exists(p):
        return np.nan
    return src_hours + json.load(open(p)).get("sim_hours", np.nan)


# arm -> per seed (sim hours, zero-shot summary, {real trials: summary})
def arms():
    A = {}
    for s in SEEDS:
        h_nom = BC + log_hours(f"{R}/nom_s{s}")
        h_ppo_dr = BC + log_hours(f"{R}/ppo_dr_s{s}")
        h_ppo_nodr = BC + log_hours(f"{R}/ppo_nodr_s{s}")
        h_rma = BC + log_hours(f"{R}/rmaR1full_s{s}")

        h_teach = BC + log_hours(f"{R}/rmaR1full_s{s}", "ppo")

        pf = lambda n: {0: f"{V3}/{n}_s{s}_zs/summary.json", 12: f"{V3}/{n}_s{s}_PF/summary_it2.json",
                        24: f"{V3}/{n}_s{s}_PF/summary_it4.json", 36: f"{V3}/{n}_s{s}_PF/summary.json"}
        pr = lambda n: {k: f"{V3}/{n}_ep{k}/summary.json" for k in (0, 24, 48, 96, 192, 384)}
        ppo_nodr_zs = f"{V3}/ppo_nodr_s{s}_ep0/summary.json"
        if not os.path.exists(ppo_nodr_zs):
            ppo_nodr_zs = f"{R}/simdata/ppo_nodr_s{s}_it500/summary.json"
        rows = {
            ("ours", "no DR"): (h_nom, pf("nom")),
            ("ours", "DR"): (h_nom + log_hours(f"{R}/drNomInit_s{s}"), pf("drNomInit")),
            ("ours + bias", "no DR"): (BC + log_hours(f"{R}/nomB20_s{s}"), pf("nomB20")),
            ("PPO", "no DR"): (h_ppo_nodr, {**pr(f"ppo_nodr_s{s}"), 0: ppo_nodr_zs}),
            ("PPO", "DR"): (h_ppo_dr, {**pr(f"ppo_s{s}"), 0: f"{V3}/ppo_dr_s{s}_zs/summary.json"}),
            ("RMA", "DR"): (h_rma, {0: f"{V3}/rmaR1_s{s}_zs/summary.json"}),
            ("RMA oracle", "DR"): (h_teach, pr(f"rma_oracle_s{s}")),
            ("FADA", "no DR"): (fada_hours("fadaNoDR", s, h_ppo_nodr),
                                {0: f"{V3}/fadaNoDR_s{s}_zs/summary.json", 24: f"{V3}/fadaNoDR_s{s}_hw24/summary.json"}),
            ("FADA", "DR"): (fada_hours("fadaF3h8", s, h_ppo_dr),
                             {0: f"{V3}/fadaF3h8_s{s}_zs/summary.json", 24: f"{V3}/fadaF3h8_s{s}_hw24/summary.json"}),
            ("FADA oracle", "no DR"): (fada_hours("fadaOrNoDR", s, h_ppo_nodr),
                                       {0: f"{V3}/fadaOrNoDR_s{s}_zs/summary.json", 24: f"{V3}/fadaOrNoDR_s{s}_hw24/summary.json"}),
            ("FADA oracle", "DR"): (fada_hours("fadaOr", s, h_ppo_dr),
                                    {0: f"{V3}/fadaOr_s{s}_zs/summary.json", 24: f"{V3}/fadaOr_s{s}_hw24/summary.json"}),
        }
        for k, (h, d) in rows.items():
            A.setdefault(k, []).append((h, {b: succ(p) for b, p in d.items()}))
    return A


METHODS = ["ours", "ours + bias", "PPO", "RMA", "RMA oracle", "FADA", "FADA oracle"]
COL = dict(zip(METHODS, ["#2a78d6", "#6250d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))   # dataviz slots 1,7,2-6
REAL_NOTE = {"RMA": "no real-data learning in its recipe (online adaptation only)"}


def stats(v):
    v = np.array([x for x in v if np.isfinite(x)])
    return (np.mean(v), v.min(), v.max(), len(v)) if len(v) else (np.nan, np.nan, np.nan, 0)


def best_real(A, m):
    """the variant (DR / no DR) with the higher success at its largest real budget measured"""
    best = None
    for v in ("no DR", "DR"):
        if (m, v) not in A:
            continue
        bud = sorted({b for _, d in A[(m, v)] for b in d})
        top = max(bud)
        sc = stats([d.get(top, np.nan) for _, d in A[(m, v)]])[0]
        if np.isfinite(sc) and (best is None or sc > best[1]):
            best = (v, sc)
    return best[0] if best else None


def table(A):
    L = ["# DR vs no DR, every method: sim data, zero-shot, real-trial phase (pogo, servo leg, validation goals)", "",
         "Success = mean over the 6 sticks; mean over 3 seeds [min, max]. Sim hours include the 1.8 h Raibert-cloned start.",
         "", "| method | variant | sim hours | zero-shot % | real-trial phase: success % at trials per stick |",
         "|---|---|---|---|---|"]
    for m in METHODS:
        for v in ("no DR", "DR"):
            if (m, v) not in A:
                continue
            rs = A[(m, v)]
            h = stats([r[0] for r in rs])
            z = stats([r[1].get(0, np.nan) for r in rs])
            bud = sorted({b for _, d in rs for b in d if b > 0})
            real = ", ".join(f"{b}: {stats([d.get(b, np.nan) for _, d in rs])[0]:.1f}" for b in bud
                             if stats([d.get(b, np.nan) for _, d in rs])[3])
            real = real or REAL_NOTE.get(m, "-")
            zt = f"{z[0]:.1f} [{z[1]:.0f}, {z[2]:.0f}]" if z[3] else "pending"
            L.append(f"| {m} | {v} | {h[0]:.1f} | {zt} | {real} |")
    L += ["", "Optimal variant per method (higher success at its largest real budget): " +
          "; ".join(f"{m}: {best_real(A, m)}" for m in METHODS)]
    return "\n".join(L)


def curves():
    """the snapshot runs: (sim hours, zero-shot success) per seed for ours / PPO no DR / PPO + DR"""
    out = {}
    for s in SEEDS:
        lg = [json.loads(l) for l in open(f"{R}/nom_s{s}/log.jsonl") if '"ilc"' in l]
        hrs = {j["it"] + 1: j["sim_hours"] for j in lg}
        pts = [(BC, succ(f"{R}/simdata/bc_s0_it000/summary.json"))]
        for it in range(5, 41, 5):
            pts.append((BC + hrs.get(it, np.nan), succ(f"{R}/simdata/ours_s{s}_it{it:03d}/summary.json")))
        out.setdefault("ours", []).append(pts)
        for arm, nm in (("ppo_nodr", "PPO no DR"), ("ppo_drc", "PPO + DR")):
            per = log_hours(f"{R}/{arm}_s{s}") / 500.0
            pts = [(BC, succ(f"{R}/simdata/bc_s0_it000/summary.json"))]
            for it in (1, 2, 5, 10, 20, 50, 100, 150, 200, 250, 300, 400, 500):
                pts.append((BC + per * it, succ(f"{R}/simdata/{arm}_s{s}_it{it:03d}/summary.json")))
            out.setdefault(nm, []).append(pts)
    return out


def figures(A):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#d9d8d4", "#fcfcfb"
    matplotlib.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID,
                                "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "font.size": 11,
                                "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    # 1: sim data
    fig, ax = plt.subplots(figsize=(10, 6))
    C = curves()
    cc = {"ours": (COL["ours"], "-"), "PPO no DR": (COL["PPO"], "--"), "PPO + DR": (COL["PPO"], "-")}
    for nm, runs in C.items():
        xs = np.nanmean([[p[0] for p in r] for r in runs], 0)
        ys = np.array([[p[1] for p in r] for r in runs])
        ok = np.isfinite(ys).all(0)
        if ok.sum() < 2:
            continue
        col, ls = cc[nm]
        ax.plot(xs[ok], ys[:, ok].mean(0), ls=ls, color=col, lw=2, zorder=2)
        ax.fill_between(xs[ok], ys[:, ok].min(0), ys[:, ok].max(0), color=col, alpha=0.12, lw=0, zorder=1)
        ax.annotate(f"{nm} (snapshots)", (xs[ok][-1], ys[:, ok].mean(0)[-1]), xytext=(6, 0), textcoords="offset points",
                    fontsize=10, color=INK2, va="center")
    for m in METHODS:
        for v, filled in (("no DR", False), ("DR", True)):
            if (m, v) not in A:
                continue
            h = stats([r[0] for r in A[(m, v)]])
            z = stats([r[1].get(0, np.nan) for r in A[(m, v)]])
            if not (z[3] and np.isfinite(h[0])):
                continue
            ax.errorbar([h[0]], [z[0]], yerr=[[z[0] - z[1]], [z[2] - z[0]]], fmt="o", ms=10, color=COL[m],
                        mfc=COL[m] if filled else SURF, mec=COL[m], mew=2, capsize=3, zorder=4)
    ax.set_xscale("log")
    ax.set_xlabel("sim data the policy was trained on (sim hours, log scale)")
    ax.set_ylabel("zero-shot success on the 6 real sticks (%)")
    ax.set_ylim(-3, 103)
    ax.set_title("Zero-shot success vs sim data (pogo, servo leg; mean of 3 seeds, bars = seed range)", loc="left")
    H = [Line2D([], [], ls="", marker="o", ms=9, color=COL[m], label=m) for m in METHODS]
    H += [Line2D([], [], ls="", marker="o", ms=9, color=INK2, label="DR"),
          Line2D([], [], ls="", marker="o", ms=9, mfc=SURF, mec=INK2, mew=2, label="no DR")]
    ax.legend(handles=H, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(f"{HERE}/fig_sim_data.png", dpi=130)
    plt.close(fig)
    # 2: real data
    fig, ax = plt.subplots(figsize=(10, 6))
    for m in METHODS:
        opt = best_real(A, m)
        for v in ("no DR", "DR"):
            if (m, v) not in A:
                continue
            rs = A[(m, v)]
            bud = sorted({b for _, d in rs for b in d})
            pts = [(b, stats([d.get(b, np.nan) for _, d in rs])) for b in bud]
            pts = [(b, s_) for b, s_ in pts if s_[3]]
            if len(pts) < 2:
                continue
            x = np.array([b for b, _ in pts], float)
            y = np.array([s_[0] for _, s_ in pts])
            bold = v == opt
            ax.plot(np.maximum(x, 3), y, "-o" if v == "DR" else "--o", color=COL[m], lw=2.6 if bold else 1.2,
                    alpha=1.0 if bold else 0.55, mfc=COL[m] if v == "DR" else SURF, mec=COL[m], ms=7 if bold else 5)
            if bold:
                ax.annotate(f"{m} ({v})", (max(x[-1], 3), y[-1]), xytext=(6, 0), textcoords="offset points", fontsize=10,
                            color=INK2, va="center")
    ax.set_xscale("log")
    ax.set_xticks([3, 6, 12, 24, 48, 96, 192, 384])
    ax.set_xticklabels(["0", "6", "12", "24", "48", "96", "192", "384"])
    ax.set_xlabel("real trials per stick (3 s each; log scale, 0 = zero-shot)")
    ax.set_ylabel("success on the 6 real sticks (%)")
    ax.set_ylim(-3, 103)
    ax.set_title("After moving to the sticks: success vs real data (bold = each method's better variant; solid = DR, "
                 "dashed = no DR)", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{HERE}/fig_real_data.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    A = arms()
    t = table(A)
    open(f"{HERE}/ablation_table.md", "w").write(t + "\n")
    print(t)
    figures(A)
    print("figures:", f"{HERE}/fig_sim_data.png", f"{HERE}/fig_real_data.png")
