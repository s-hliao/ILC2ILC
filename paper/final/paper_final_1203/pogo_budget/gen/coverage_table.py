#!/usr/bin/env python3
"""coverage_table.py (2026-10-28): the pogo arms by COVERAGE TIER, on the normalized error of table_cont.py
(max(apex / 2 cm, |dv| / 0.1 m/s), a fall = 5; mean with a cluster-bootstrap 95 % CI over (seed, robot, goal)).
All runs are the frozen test pass (seed 4301, servo leg, 3 seeds):
  A  inside the DR range         real_pogo.TIER_A_ROBOTS (12: each   runs/tierab/, runs/tierab_ppo36/ (tierab.sh)
                                 DR axis alone, both directions, 0.75 of its half-range)
  B  outside the range of a DR   real_pogo.TIER_B_ROBOTS (12: the    same
     parameter                   same at 1.5 of the half-range; damping both upward)
  C  outside the model class     prog + the tier C robots that  runs/v3/*/summary_test4301.json (prog) + runs/tierc/
                                 pass positivity               (tierc_table.py; inclusion by its positivity rule, on
                                                               our stages' trials only)
(2026-10-29: A / B were nom, mass, spring / act, offset; replaced by the systematic tiers, defined before any run.)
Only arms evaluated in both tierc.sh and the main table are listed.
    python coverage_table.py        -> src/paper/pogo/results_coverage.md (and stdout)
"""
import os

import numpy as np

import real_pogo

from table_cont import arm_rows, boot
from tierc_table import POS_MIN, ROB as TIERC_ROB, positivity

F = "summary_test4301.json"
V = "runs/v3"
T = "runs/tierc"
TIERS = [("A", list(real_pogo.TIER_A_ROBOTS)), ("B", list(real_pogo.TIER_B_ROBOTS))]
# (label, real trials / robot, main-table pattern, tier C pattern)
ARMS = [("Ours (nominal sim), zero-shot", 0, f"{V}/nom_s{{s}}_zs/{F}", f"{T}/nom_s{{s}}_zs/summary.json"),
        ("Ours + DR, zero-shot", 0, f"{V}/drP_s{{s}}_zs/{F}", f"{T}/drP_s{{s}}_zs/summary.json"),
        ("PPO + DR, zero-shot", 0, f"{V}/ppo_dr_s{{s}}_zs/{F}", f"{T}/ppo_dr_s{{s}}_zs/summary.json"),
        ("RMA (DR, history), zero-shot", 0, f"{V}/rmaR1_s{{s}}_zs/{F}", f"{T}/rma_s{{s}}_zs/summary.json"),
        ("FADA (DR; published), zero-shot", 0, f"{V}/fadaF3h8_s{{s}}_zs/{F}", f"{T}/fadaF3h8_s{{s}}_zs/summary.json"),
        ("FADA (DR; published) + 24", 24, f"{V}/fadaF3h8_s{{s}}_hw24/{F}", f"{T}/fadaF3h8_s{{s}}_hw24/summary.json"),
        ("Ours (nominal) + 12 trials", 12, f"{V}/nom_s{{s}}_PF/it2/{F}", f"{T}/nom_s{{s}}_PF/summary_it2.json"),
        ("Ours (nominal) + 24 trials", 24, f"{V}/nom_s{{s}}_PF/it4/{F}", f"{T}/nom_s{{s}}_PF/summary_it4.json"),
        ("Ours (nominal) + 36 trials", 36, f"{V}/nom_s{{s}}_PF/{F}", f"{T}/nom_s{{s}}_PF/summary.json"),
        ("Ours + DR + 12 trials", 12, f"{V}/drP_s{{s}}_PF/it2/{F}", f"{T}/drP_s{{s}}_PF/summary_it2.json"),
        ("Ours + DR + 24 trials", 24, f"{V}/drP_s{{s}}_PF/it4/{F}", f"{T}/drP_s{{s}}_PF/summary_it4.json"),
        ("Ours + DR + 36 trials", 36, f"{V}/drP_s{{s}}_PF/{F}", f"{T}/drP_s{{s}}_PF/summary.json"),
        ("PPO + DR + our stage, 12 trials", 12, f"{V}/ppo_dr_s{{s}}_PF/it2/{F}", f"{T}/ppo_dr_s{{s}}_PF/summary_it2.json"),
        ("PPO + DR + our stage, 24 trials", 24, f"{V}/ppo_dr_s{{s}}_PF/it4/{F}", f"{T}/ppo_dr_s{{s}}_PF/summary_it4.json"),
        ("PPO + DR + our stage, 36 trials", 36, f"{V}/ppo_dr_s{{s}}_PF/{F}", f"{T}/ppo_dr_s{{s}}_PF/summary.json")]
# PPO + DR fine-tuned by PPO on each robot (ppo_real.py, privileged reward / critic; tier C: tierc_ppo.sh). 36 trials:
# the short runs (checkpoints 24 36), the six sticks evaluated directly on the test set (summary.json)
ARMS += [(f"PPO + DR + PPO on robot, {n}", n, f"{V}/ppo_s{{s}}_ep{n}/{F}", f"{T}/ppo_s{{s}}_ep{n}/summary.json")
         for n in (24, 96, 384)]
ARMS.insert(len(ARMS) - 2, ("PPO + DR + PPO on robot, 36", 36, "runs/ppo36/ppo_s{s}_ep36/summary.json",
                            "runs/tierc_ppo36/ppo_s{s}_ep36/summary.json"))


def main():
    pos = positivity()
    tierc = [r for r in TIERC_ROB if pos[r][0] >= POS_MIN]
    tiers = TIERS + [("C", ["real_prog"] + tierc)]
    rng = np.random.default_rng(0)
    lines = ["# Pogo by coverage tier (frozen test pass, seed 4301, servo leg, 3 seeds)", "",
             "nerr = per run max(RMS apex error / 2 cm, |mean speed error| / 0.1 m/s), a fall = 5; mean over runs with a "
             "cluster-bootstrap 95 % CI over (seed, robot, goal). <= 1 is a success. Tiers: **A** inside the DR range "
             "(12 robots: each DR axis alone, both directions, at 0.75 of its half-range); **B** outside the range of a DR "
             "parameter (12: the same at 1.5 of the half-range); **C** outside the model class: "
             f"prog + the {len(tierc)} tier C robots that pass positivity (results_tierc.md: "
             + ", ".join(r.replace("real_", "") for r in tierc) + "). Source: coverage_table.py.", "",
             "| arm | real trials / robot | A nerr [95 % CI] | B nerr [95 % CI] | C nerr [95 % CI] | A success | B success | C success |",
             "|---|---|---|---|---|---|---|---|"]
    for name, n, pat, patc in ARMS:
        patab = patc.replace("runs/tierc_ppo36/", "runs/tierab_ppo36/").replace(f"{T}/", "runs/tierab/")
        rows = arm_rows(pat) + arm_rows(patc) + arm_rows(patab)
        nerr, succ = [], []
        for _, robots in tiers:
            sub = [x for x in rows if x[1] in robots]
            if not sub:
                nerr.append("(missing)")
                succ.append("")
                continue
            m, lo, hi = boot(sub, rng)
            nerr.append(f"{m:.2f} [{lo:.2f}, {hi:.2f}]")
            succ.append(f"{100 * np.mean([x[3] <= 1 for x in sub]):.0f} %")
        lines.append(f"| {name} | {n} | " + " | ".join(nerr + succ) + " |")
    txt = "\n".join(lines) + "\n"
    print(txt)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "paper", "pogo", "results_coverage.md")
    open(out, "w").write(txt)
    print("->", os.path.abspath(out))


if __name__ == "__main__":
    main()
