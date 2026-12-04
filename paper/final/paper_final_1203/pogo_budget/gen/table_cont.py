#!/usr/bin/env python3
"""table_cont.py (2026-10-27; user: "instead of success vs failure ... a metric that isn't so lossy"): the pogo arms on
CONTINUOUS errors from the same eval runs (summary.json 'runs': per stick x goal x drop, hop_metrics after the first 2
hops), validation goals unless a summary_test*.json is named.
  apex   RMS apex error (cm), median over non-fall runs     (success needs <= 2)
  |dv|   |mean speed - v*| (m/s), median over non-fall runs (success needs <= 0.10)
  nerr   normalized error max(apex / 2 cm, |dv| / 0.1) per run, falls = 5; mean over runs (<= 1 is a success;
         unlike the success rate it sees how far a miss is)
  falls  share of runs that fell
Per arm: mean over seeds; per stick: nerr. Bootstrap 95 % CI of nerr over (seed, stick, goal) clusters.
    python table_cont.py [ARM=GLOB ...]       (GLOB: summary.json paths, {s} = seed)
"""
import glob
import json
import sys

import numpy as np

FALL = 5.0
ARMS = [
    ("ours nominal zs", "runs/v3/nom_s{s}_zs/summary.json"),
    ("ours+DR drF it20 zs", "runs/drfix/drF_s{s}_it020/summary.json"),
    ("ours+DR drG1e-3 it40 zs", "runs/drfix/drG1e-3_s{s}_it040/summary.json"),
    ("ours+DR drP it20 zs", "runs/drfix/drP_s{s}_it020/summary.json"),
    ("ours+DR drNomInit zs", "runs/v3/drNomInit_s{s}_zs/summary.json"),
    ("PPO+DR zs", "runs/v3/ppo_dr_s{s}_zs/summary.json"),
    ("RMA zs", "runs/v3/rmaR1_s{s}_zs/summary.json"),
    ("FADA F3h8 zs", "runs/v3/fadaF3h8_s{s}_zs/summary.json"),
    ("ours nominal +36 (PF)", "runs/v3/nom_s{s}_PF/summary.json"),
    ("PPO+DR +36 (PF)", "runs/v3/ppo_dr_s{s}_PF/summary.json"),
    ("ours+DR drG1e-3 +36 (PF)", "runs/v3/drG1e-3_s{s}_PF/summary.json"),
]


def run_err(r):
    if r["failed"] or r["rms_apex"] is None:
        return FALL, None, None
    ap, dv = r["rms_apex"], abs(r["v_err"])
    return max(ap / 0.02, dv / 0.10), ap * 100, dv


def arm_rows(pat):
    out = []                                      # (seed, stick, goal index, nerr, apex, dv, fell)
    for s in range(3):
        f = pat.format(s=s)
        if not glob.glob(f):
            continue
        d = json.load(open(f))
        R = d["runs"] if isinstance(d["runs"], dict) else d["per_run"]     # ppo_real.py keeps them under per_run
        for stick, rs in R.items():
            for i, r in enumerate(rs):
                n, ap, dv = run_err(r)
                out.append((s, stick, tuple(r["goal"]), n, ap, dv, n == FALL))
    return out


def boot(rows, rng, B=2000):
    cl = {}
    for r in rows:
        cl.setdefault((r[0], r[1], r[2]), []).append(r[3])
    m = np.array([np.mean(v) for v in cl.values()])
    bs = [m[rng.integers(0, len(m), len(m))].mean() for _ in range(B)]
    return m.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    arms = ARMS
    if len(sys.argv) > 1:
        arms = [tuple(x.split("=", 1)) for x in sys.argv[1:]]
    rng = np.random.default_rng(0)
    sticks = None
    print(f"{'arm':26s} {'seeds':>5s} {'nerr [95% CI]':>22s} {'apex cm':>8s} {'|dv|':>6s} {'falls':>6s} {'succ':>5s} | nerr per stick")
    for name, pat in arms:
        rows = arm_rows(pat)
        if not rows:
            print(f"{name:26s}   (missing)")
            continue
        sticks = sticks or sorted({r[1] for r in rows}, key=lambda k: ["real_nom", "real_mass", "real_spring", "real_act",
                                                                       "real_offset", "real_prog"].index(k) if k in
                                                                       ["real_nom", "real_mass", "real_spring", "real_act",
                                                                        "real_offset", "real_prog"] else 99)
        m, lo, hi = boot(rows, rng)
        ok = [r for r in rows if not r[6]]
        ap = np.median([r[4] for r in ok]) if ok else np.nan
        dv = np.median([r[5] for r in ok]) if ok else np.nan
        fl = np.mean([r[6] for r in rows])
        sc = np.mean([r[3] <= 1.0 for r in rows])
        per = " ".join(f"{k.replace('real_', '')[:6]} {np.mean([r[3] for r in rows if r[1] == k]):4.2f}" for k in sticks)
        print(f"{name:26s} {len({r[0] for r in rows}):5d} {m:6.2f} [{lo:5.2f}, {hi:5.2f}]   {ap:8.2f} {dv:6.3f} {100 * fl:5.1f}% "
              f"{100 * sc:4.0f}% | {per}")


if __name__ == "__main__":
    main()
