#!/usr/bin/env bash
# Rebuild every paper figure from the data staged in this folder (no simulation, no hardware, any python3 with numpy + matplotlib).
# Outputs: figures/*.{pdf,png}. Fonts / size: paper_style.py.
#   bash build_all.sh            figures from the staged data files
#   bash build_all.sh --data     first recompute the car-sim JSON from the staged run summaries (fig2_src_*), then draw
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}

if [[ "${1:-}" == "--data" ]]; then
  (cd car_sim && $PY car_fig2_x8_data.py car_fig2_x8.json && FIG2_REL=1 $PY car_fig2_x8_data.py car_fig2_x8_rel.json)
  # combined score (2026-12-04): reads the *_practised_runs.json per-run files; axis caps re-set as staged
  (cd car_sim && FIG2_SCORE=comb $PY car_fig2_x8_data.py car_fig2_x8_comb.json && FIG2_SCORE=comb FIG2_REL=1 $PY car_fig2_x8_data.py car_fig2_x8_comb_rel.json \
     && $PY -c "import json; [json.dump(dict(json.load(open(n)), ycap={p: c for p in 'ABC'}, **({'ylim': [-50, 57]} if 'rel' in n else {'ylabel': 'normalized error (combined)'})), open(n, 'w'), indent=1) for n, c in (('car_fig2_x8_comb_rel.json', 55.0), ('car_fig2_x8_comb.json', 1.55))]")
  (cd pogo_budget && $PY pogo_best_iter.py budget_data.json budget_data_best.json)
fi

# 1. pogo data budgets: sim (zero-shot vs sim hours) and real (error vs real rollouts per robot)
$PY pogo_budget/budget_figs_1202.py
# 2. car sim-to-sim stage, % change vs own zero-shot (paper) and absolute error (alternative)
(cd car_sim && $PY budget_figs2_1202.py car_fig2_x8_rel.json car_fig2pracrel_1202 && $PY budget_figs2_1202.py car_fig2_x8.json car_fig2prac_abs_1202)
# 2b. the same with the COMBINED score rms_ey/0.1 + max(0, 1 - pace)/0.1 (2026-12-04, user: "it should be combined")
(cd car_sim && $PY budget_figs2_1202.py car_fig2_x8_comb_rel.json car_fig2pracrel_comb_1204 && $PY budget_figs2_1202.py car_fig2_x8_comb.json car_fig2prac_abs_comb_1204)
# 3. car hardware, every run drawn out
$PY car_hw/fig_car_hw_runs_1202.py
# 4. pogo flow strips + hopping stick (fields/hops cached in pogo_flow/*.npz)
POGO_LEG=servo $PY pogo_flow/flow_strip_hop.py
# 5. method diagram
$PY pogo_method/method_diagram.py
ls -l figures/*.pdf
