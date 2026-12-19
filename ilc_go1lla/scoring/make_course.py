"""make_course.py (2026-12-13): a fixed COURSE of goals for the Go1 goal walker, shared by the robot (hw walker_node_course.py) and the
sim (scoring/course_eval.py), so zero-shot, after-stage and sim walk the SAME goals.

Protocol (user 12-13): the robot walks goal 1, 2, ... in order, each walk starting where the last one ended. If it falls (or an abort
damps it), the operator resets it where it fell and it walks on to the SAME goal; otherwise it goes on until it has reached every goal.

Goals: each one --hop m (default 1.0 m = the practised distance) from the previous goal in a random direction, at least --margin m
inside --bounds (the area the trunk must stay in). Start: --start (x y yaw_deg), default the middle of the area facing +x.
    python scoring/make_course.py --bounds -2.19 0.69 -1.65 1.15 --goals 12 --seed 0 --out courses/foam_c0.json
"""
import argparse, json, math, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--bounds', type=float, nargs=4, required=True, help='x_lo x_hi y_lo y_hi (mocap world, m)')
ap.add_argument('--goals', type=int, default=12)
ap.add_argument('--hop', type=float, nargs='+', default=[1.0], help='m between goals: one value, or lo hi (uniform)')
ap.add_argument('--margin', type=float, default=0.4)
ap.add_argument('--start', type=float, nargs=3, default=None, help='x y yaw_deg; default the middle, facing +x')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--name', default='')
ap.add_argument('--out', required=True)
a = ap.parse_args()
lo_x, hi_x, lo_y, hi_y = a.bounds
m = a.margin
start = a.start or [(lo_x + hi_x) / 2, (lo_y + hi_y) / 2, 0.0]
rng = np.random.default_rng(a.seed)
goals, p = [], np.array(start[:2], float)
for k in range(a.goals):
    for _ in range(10000):
        r = a.hop[0] if len(a.hop) == 1 else rng.uniform(a.hop[0], a.hop[1])
        th = rng.uniform(-math.pi, math.pi)
        g = p + r * np.array([math.cos(th), math.sin(th)])
        if lo_x + m <= g[0] <= hi_x - m and lo_y + m <= g[1] <= hi_y - m:
            break
    else:
        raise SystemExit(f'no goal {a.hop} m from {p} inside the bounds')
    goals.append([round(float(g[0]), 3), round(float(g[1]), 3)]); p = g
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(dict(name=a.name or os.path.splitext(os.path.basename(a.out))[0], bounds=a.bounds, margin=m, hop=a.hop, seed=a.seed,
               start=[round(float(x), 3) for x in start], goals=goals), open(a.out, 'w'), indent=1)
print(f'{a.out}: {len(goals)} goals, start {start}, first {goals[:3]}')
