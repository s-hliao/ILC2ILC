# Paper figures, final package (staged 2026-12-03)

Every figure in the paper is rebuilt from the data in this folder. No simulation or hardware is needed, only python3 with numpy and matplotlib.

    bash build_all.sh              # -> figures/*.{pdf,png}
    bash build_all.sh --data       # first recompute the car-sim JSON (from the staged run summaries) and the pogo best-iteration file

- **Style:** `paper_style.py` holds the style shared by every figure script:
  - Times text (Times New Roman if installed, else the Nimbus Roman / TeX Gyre Termes clones), STIX math;
  - 7 pt, full text width 7.16 in, 300 dpi;
  - TrueType fonts embedded (`pdf.fonttype 42`);
  - the arm colours: ours red, PPO-based orange, RMA blue, FADA teal.
  - Changing a font or size there changes it in all figures.
- **Rebuild check:**
  - `figures/_as_built_1203/` holds the figures as they were before staging.
  - After staging, six of the seven rebuilt PNGs are **pixel-identical** to those copies (checked 2026-12-03).
  - The method diagram differs only in font. It was built on 10-29 on a machine with Times New Roman installed; matcha has no Times New Roman, so it now renders in Nimbus Roman (the Times clone the other figures use). The layout is unchanged.

| paper figure | output (figures/) | script | data in this folder |
|---|---|---|---|
| Method (pogo ILC batches) | `method_pogo_ilc` | `pogo_method/method_diagram.py` | none (schematic) |
| Pogo flow + hopping stick | `pogo_flow_hop` | `pogo_flow/flow_strip_hop.py` | `pogo_flow/flow_strip_data.npz` (fields), `flow_hop_data.npz` (hops) |
| Pogo budgets, sim | `pogo_budget_sim_1202` | `pogo_budget/budget_figs_1202.py` | `pogo_budget/budget_data.json` |
| Pogo budgets, real | `pogo_budget_real_1202` | same | `budget_data_best.json` (best-iteration rule) |
| Car sim-to-sim stage (% vs own zero-shot) | `car_fig2pracrel_1202_real` | `car_sim/budget_figs2_1202.py` | `car_sim/car_fig2_x8_rel.json` |
| (alt.) car, absolute error | `car_fig2prac_abs_1202_real` | same | `car_sim/car_fig2_x8.json` |
| Car hardware runs | `car_hw_runs_1202` | `car_hw/fig_car_hw_runs_1202.py` | `car_hw/data/` (15 sessions + 3 plans, as flown) |

## Where the data comes from (one level further back)

- **Car sim.**
  - `car_sim/car_fig2_x8_data.py` (with `FIG2_REL=1` for the % version) makes the JSON from the per-run `summary.json` / `sb_practised.json` files.
    - DistILC-stage arms: `fig2_src_x8/` (ube `ilc2real_fix/runs/screen/SB_tier_*_x8`, synced by `sync_fig2_x8.sh`).
    - Baselines: `fig2_src_prac/` (PPO_hw, GPS, FADA).
  - Scored on the **practised plan**, 3 network seeds, tiers A/B/C.
  - Each DistILC_deploy curve stops at the iteration with the lowest error pooled over the 36 tier cars (best-iteration rule).
  - DistILC_train + DistILC_deploy stops at its zero-shot point, so the figure does not draw it.
- **Pogo budgets.**
  - `pogo_budget/gen/budget_data.py` makes `budget_data.json`. It needs `~/ilc_ws/log/pogo_servo/runs/`, so run it from `~/ilc_ws/log/pogo_servo`.
  - It is scored on the frozen test pass (seed 4301), 8 held-out goals, 3 seeds.
  - `pogo_best_iter.py` then applies the best-iteration rule **per tier panel**.
- **Pogo flow.**
  - The two `.npz` files are recomputed if deleted. That needs the pogo env: `~/ilc_ws/src/ilc_pogo`, `~/ilc_ws/log/dilc/flows/pogo`.
  - The five policies drawn (π0 = `runs/nom_s0/policy_pick.npz`; π1..π4 = the `real_offset` stage, `runs/v3/nom_s0_curve`) are copied to `pogo_flow/policies/` for the record.
- **Car hardware.**
  - Sessions as flown 2026-11-23/24, copied from `~/hw_results/car_1122_1124/`.
  - Rows:
    - PPO+DR, rubber, peanut (`1124_rubber/res_00000-00004`);
    - PPO+DR, rubber, faster peanut (`res_00006-00010`);
    - RMA, plastic, drift figure-8 (`1123_plastic/res_00026, 35, 36, 38, 39`).
  - Columns: zero-shot, practice 1-3, after DistILC_deploy.

## Numbers behind the pogo flow figure (MEASURED, from `pogo_flow/flow_hop_data.npz`)

- Robot `real_offset` (leg-angle offset 0.05 rad, damping b = 15); goal 0.8 m/s, 0.62 m apex.
- Steady apex error: hops 10-15 of 10 s rollouts, mean over the 4 perturbed drops.

| panel | normalized error | height error | speed error |
|---|---|---|---|
| sim, π0 (reference) | 0.084 | 0.09 cm | 0.008 m/s |
| real, π0 | 2.95 | 2.30 cm | 0.295 m/s |
| π1 | 0.80 | 0.17 cm | 0.080 m/s |
| π2 | 0.145 | 0.12 cm | 0.014 m/s |
| π3 | 0.033 | 0.03 cm | 0.003 m/s |
| π4 | 0.033 | 0.07 cm | 0.001 m/s |

- Speed error falls monotonically. Height error stays below 0.2 cm after π0, but it is not monotone (π3 0.03 cm → π4 0.07 cm).
- The normalized error is max(|Δh| / 2 cm, |Δv| / 0.1 m/s).
- `pogo_flow/caption_pogo_flow_1030_OLD_FIGURE.tex` is the caption of the **old** flow figure (no hopping strip). Its text and numbers do not describe `pogo_flow_hop`.

## Not in this package

- `hero_pogo_ilc.pdf` (made by the user, not generated here).
- Superseded figures in `paper/final/` (e.g. `pogo_flow`, `car_fig2pracrel_real`, `car_fig2_heldout_1202_real`).

## Car sim figure, combined score (2026-12-04, user: "rescore, it should be combined")

- **Score:** `car_fig2pracrel_comb_1204` / `car_fig2prac_abs_comb_1204` use the hardware scorer's form, RMS(e_y)/10 cm + max(0, 1 - pace)/0.1, a spin-out = 5. The `_1202` figures keep the old max form.
- **Per-run data:** the max form was stored as 4-run means only, so every policy was re-evaluated with `ladder_eval_runs.py` (= `ladder_eval.py` + per-run records). Results are in `*_practised_runs.json` next to each `*_practised.json`.
  - DistILC arms on matcha (`~/ilc_ws/src/ilc_f1tenth/ilc2real_fix_1204`, a copy of ube's code); baselines on Lambda (`ilc2real/rescore_comb_1204.sh`).
  - Check: the re-run means equal the stored ones exactly (25,056 values, max |diff| 0).
- **Rebuild:** `FIG2_SCORE=comb` makes the data scripts read `score_comb`; the best-iteration rule is re-applied on it (PPO + DR + DistILC_deploy now stops at iteration 7, not 8).
