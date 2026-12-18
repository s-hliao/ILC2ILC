# Quad payload falls, full-body G: overnight 2026-12-15 report

**Verdict: FAIL. No hardware payload stage is prepared** (pre-registered rule in PASS_RULE.md).

## Confirmation (fresh seeds 3-5): MEASURED
Falls per run, mean +- 95 % CI, 10 jittered runs per policy.

| policy | room_c0 | room_c36 | room_rev_c0 | sum | vs zs |
|---|---|---|---|---|---|
| zero-shot | 2.00+-0.00 | 5.10+-0.20 | 3.00+-0.00 | 10.1 | - |
| FB_s3 | 1.60 | 5.10 | 3.90 | 10.6 | +5 % |
| FB_s4 | 1.90 | 5.60 | 4.60 | 12.1 | +20 % |
| FB_s5 | 1.80 | 4.50 | 3.60 | 9.9 | -2 % |

- **Repeated-run evals of the original seeds (s0-s2):**
  - On room_c0 alone the falls dropped 47 %. Over all three courses the drops were only -35/-24/-14 %.
  - The room_c0 result was course-specific.
- **room_rev_c0:**
  - Every stage net is worse than zero-shot, by more than the 95 % CI.
  - The falls are new ones: goal 5 goes from 0 to 0.6-1.0 falls per run, and goal 10 from 0 to about 0.6.
- **Speed:**
  - Goals/min goes up 5-19 % for most nets.
  - FB_s5 is unstable: room_c36 is 13 % slower, which breaks the 10 % limit.

## What we learned
- **MEASURED:** the full-body G predicts normal walking better than SRB: corr 0.4-0.6 vs 0.2-0.4, and about 2x the J drop it actually achieves.
- **MEASURED:** no model predicts the tip-over window.
- **MEASURED:** an oracle G (the true payload model) does not cut falls either: 11/8/6 vs 10-11 single-run.
- **MEASURED:** on a fixed course, repeating with the oracle G cuts room_c0 falls from 1.9 to 0.7 by iteration 4. With the deployable G the same repetition only gets to 1.4.
- **INFERRED:** the binding limit is how few fall examples there are (about 5 falls in 40 random-goal walks), not model accuracy.
- **Bug fixed** in `hw/stage_goalwalk_fb_hw.py`: the old hw script never called `set_policy()`, so the hw G always linearized the zero-shot policy (every earlier hw stage). The fix is not in the old script.
- **Method fix:** single course runs are coin flips. Evaluate with `scripts/course_eval_multi.py` (10 runs, CI).

## Ready to use (no hardware flight prepared)
- `ilc_go1lla/fullbody.py`
- `scripts/stage_goalwalk_fb.py`
- `hw/stage_goalwalk_fb_hw.py` (replay-tested on LF_book2 logs)
- `scripts/course_eval_multi.py`
