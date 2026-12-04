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
  (cd pogo_budget && $PY pogo_best_iter.py budget_data.json budget_data_best.json)
fi

# 1. pogo data budgets: sim (zero-shot vs sim hours) and real (error vs real rollouts per robot)
$PY pogo_budget/budget_figs_1202.py
# 2. car sim-to-sim stage, % change vs own zero-shot (paper) and absolute error (alternative)
(cd car_sim && $PY budget_figs2_1202.py car_fig2_x8_rel.json car_fig2pracrel_1202 && $PY budget_figs2_1202.py car_fig2_x8.json car_fig2prac_abs_1202)
# 3. car hardware, every run drawn out
$PY car_hw/fig_car_hw_runs_1202.py
# 4. pogo flow strips + hopping stick (fields/hops cached in pogo_flow/*.npz)
POGO_LEG=servo $PY pogo_flow/flow_strip_hop.py
# 5. method diagram
$PY pogo_method/method_diagram.py
ls -l figures/*.pdf
