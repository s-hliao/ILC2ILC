#!/usr/bin/env python3
"""tierc_table.py (2026-10-28): tier C of the pogo coverage table (tierc.sh: the unmodelled robots, servo leg, test
seed 4301), on the normalized error of table_cont.py (max(apex / 2 cm, |dv| / 0.1 m/s), a fall = 5; mean with a
cluster-bootstrap 95 % CI over (seed, robot, goal)).

INCLUSION RULE (fixed 2026-10-28, before tierc.sh ran; user: "select the ones where we have positivity ... positivity
is assumed"; "include ours + DR"): a robot is in tier C iff positivity holds for it, measured on OUR stages' own trials
only (ours nominal and ours + DR, the 3 seeds each, pooled) -- the median of cos(predicted, measured change of the error
vector) between consecutive kept trials (hw_stage.py 'positivity') is >= POS_MIN. No baseline's result enters the rule.
Every frozen stick of tiers A / B passes it (pooled median 0.77-0.92). The excluded robots and their medians are listed with the table.
    python tierc_table.py        -> src/paper/pogo/results_tierc.md (and stdout)
"""
import json
import os

import numpy as np

from table_cont import arm_rows, boot

POS_MIN = 0.5
O = "runs/tierc"
ROB = ["real_dead", "real_bias", "real_lag", "real_ground", "real_legm", "real_dead2", "real_dead3", "real_lag2",
       "real_lag3", "real_ground2", "real_ground3", "real_legm2", "real_legm3"]
ARMS = [("Ours (nominal sim), zero-shot", f"{O}/nom_s{{s}}_zs/summary.json", 0),
        ("Ours + DR, zero-shot", f"{O}/drP_s{{s}}_zs/summary.json", 0),
        ("PPO + DR, zero-shot", f"{O}/ppo_dr_s{{s}}_zs/summary.json", 0),
        ("RMA (DR, history), zero-shot", f"{O}/rma_s{{s}}_zs/summary.json", 0),
        ("FADA (DR; published), zero-shot", f"{O}/fadaF3h8_s{{s}}_zs/summary.json", 0),
        ("FADA (DR; published) + 24", f"{O}/fadaF3h8_s{{s}}_hw24/summary.json", 24),
        ("Ours (nominal) + 12 trials", f"{O}/nom_s{{s}}_PF/summary_it2.json", 12),
        ("Ours (nominal) + 36 trials", f"{O}/nom_s{{s}}_PF/summary.json", 36),
        ("Ours + DR + 12 trials", f"{O}/drP_s{{s}}_PF/summary_it2.json", 12),
        ("Ours + DR + 36 trials", f"{O}/drP_s{{s}}_PF/summary.json", 36),
        ("PPO + DR + our stage, 12 trials", f"{O}/ppo_dr_s{{s}}_PF/summary_it2.json", 12),
        ("PPO + DR + our stage, 36 trials", f"{O}/ppo_dr_s{{s}}_PF/summary.json", 36)]


def positivity():
    pooled = {r: [] for r in ROB}
    for arm in ("nom", "drP"):                    # ours nominal + ours + DR, pooled
        for s in range(3):
            f = f"{O}/{arm}_s{s}_PF/summary.json"
            if os.path.exists(f):
                for r, q in json.load(open(f))["positivity"].items():
                    pooled.setdefault(r, []).extend(x["cos"] for x in q)
    return {r: (float(np.median(v)) if v else float("nan"), len(v)) for r, v in pooled.items()}


def table(robots, title):
    rng = np.random.default_rng(0)
    short = [r.replace("real_", "") for r in robots]
    lines = [f"### {title}", "", "| arm | real trials / robot | nerr [95 % CI] | success | falls | " + " / ".join(short) + " |",
             "|---|---|---|---|---|---|"]
    for name, pat, n in ARMS:
        rows = [x for x in arm_rows(pat) if x[1] in robots]
        if not rows:
            lines.append(f"| {name} | {n} | (missing) | | | |")
            continue
        m, lo, hi = boot(rows, rng)
        per = " / ".join(f"{np.mean([x[3] for x in rows if x[1] == r]):.2f}" if any(x[1] == r for x in rows) else "-"
                         for r in robots)
        lines.append(f"| {name} | {n} | {m:.2f} [{lo:.2f}, {hi:.2f}] | {100 * np.mean([x[3] <= 1 for x in rows]):.0f} % | "
                     f"{100 * np.mean([x[6] for x in rows]):.1f} % | {per} |")
    return lines + [""]


def main():
    pos = positivity()
    inc = [r for r in ROB if pos[r][0] >= POS_MIN]
    exc = [r for r in ROB if r not in inc]
    lines = ["# Pogo tier C: outside the model class (servo leg, test seed 4301, 3 seeds)", "",
             f"Inclusion (fixed before the run): positivity holds, median cos >= {POS_MIN} on our stages' own trials "
             "(ours nominal + ours + DR, pooled). nerr = max(RMS apex / 2 cm, |dv| / 0.1 m/s), a fall = 5; <= 1 is a success.", "",
             "| robot | positivity (median cos, ours nominal + DR) | trial pairs | tier C |", "|---|---|---|---|"]
    lines += [f"| {r.replace('real_', '')} | {pos[r][0]:.2f} | {pos[r][1]} | {'yes' if r in inc else 'no'} |" for r in ROB]
    lines += [""] + table(inc, "Tier C (positivity holds)")
    lines += table(exc, "Excluded robots (positivity fails; appendix)") if exc else []
    txt = "\n".join(lines)
    print(txt)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "paper", "pogo", "results_tierc.md")
    open(out, "w").write(txt + "\n")
    print("->", os.path.abspath(out))


if __name__ == "__main__":
    main()
