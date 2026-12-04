"""car_fig2_heldout_tiers_data.py [OUT.json] (2026-12-02, user: "regenerate the car graph, showing gps is worse"): figure 2's tier panels
A / B / C scored on the HELD-OUT peanut (car_fig2_data.py's sources and scorer, fig2_src/, imported unchanged), split by tier as
car_fig2_prac_tiers_data.py does. Same protocol as the pogo figure (held-out goals). DistILC-stage arms: the staged held-out SB runs
(its 0-3; the 8-iteration x8 runs were scored on the practised plan only). FIG2_REL=1: % change vs the run's own zero-shot."""
import json
import os
import sys

import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else None
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], os.path.join(HERE, "fig2_src"), "/dev/null"]
import car_fig2_data as m                # noqa: E402
import car_fig2_prac_tiers_data as t     # noqa: E402

OUT = OUT or os.path.join(HERE, "car_fig2_heldout_tiers" + ("_rel" if m.REL else "") + ".json")


def make_cm(pre):
    def cm(e, k):
        cars = [c for c in e[k] if c.startswith(pre)]
        if m.REL:
            return float(np.mean([(e[k][c]["score"] / e["0"][c]["score"] - 1) * 100 for c in cars]))
        return float(np.mean([e[k][c]["score"] for c in cars]))
    return cm


def main():
    R = {a: {} for a in ("PPO + DR + DistILC", "RMA + DistILC", "DistILC", "DistILC + DR", "PPO + DR + PPO on robot",
                         "PPO + DR + GPS", "FADA + adaptation", "FADA (RMA) + adaptation")}
    for key, *_ in t.PANELS:
        m.cm = make_cm("tier" + key.lower() + "_")
        R["PPO + DR + DistILC"][key] = m.sb("tier", "freePPON")
        R["RMA + DistILC"][key] = m.sb("tier", "rmaN")
        R["DistILC"][key] = m.sb("tier", "ours")
        R["DistILC + DR"][key] = m.sb("tier", "oursdr")
        R["PPO + DR + PPO on robot"][key] = m.ppo("tier")
        R["PPO + DR + GPS"][key] = m.gps("tier")
        R["FADA + adaptation"][key] = m.fada("tier", "NP")
        R["FADA (RMA) + adaptation"][key] = m.fada("tier", "NR")
    D = {"panels": t.PANELS, "real": R, "real_ticks": [0, 2, 6, 24, 96, 384], "real_label": "laps on the deployment car (sim-to-sim)",
         "ylabel": "normalized error (held-out track)", "sharey": False, "ycap": {"A": 1.2, "B": 1.6, "C": 1.2}}
    if m.REL:
        D.update(ylabel="% change vs own zero-shot\n(held-out track)", sharey=True, ycap={"A": 45.0, "B": 45.0, "C": 45.0},
                 ylim=[-50, 47], ref_line=[0.0])
    json.dump(D, open(OUT, "w"), indent=1)
    for arm, per in R.items():
        print(f"{arm:26s}", " | ".join(f"{p}: " + " ".join(f"{x:.0f}:{v:.1f}" for x, v, lo, hi in pts) for p, pts in per.items()))
    print("->", OUT)


if __name__ == "__main__":
    main()
