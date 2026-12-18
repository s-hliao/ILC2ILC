# Archive: superseded F1TENTH code

| folder | what | replaced by |
|---|---|---|
| `trajectory_ilc/` | October 2026: ILC on one control sequence per track. The `.py` files are the first iLQR version; `successful_defect_aware_20261008/` is its working snapshot; `lifted_linear_tire_20261009/` is the lifted-QP version, paused (resume from its `PROGRESS.md`) | `../distilc` (a network instead of a sequence) |
| `ilc2real_ubefix/` | November 2026 copy of the code on `ube`, with its saved runs | `../distilc` |
| `ilc2real_fix_1204/` | December 2026 copy with the constrained ILC step and the slide fix | `../distilc` |

The two `ilc2real_*` copies are kept for reference and do not run from here: their track path no longer exists.
Set `F1T_TRACKS` to `../tracks/tight` and fix the `mb_sim` import in `mb_car.py` if you need to.
