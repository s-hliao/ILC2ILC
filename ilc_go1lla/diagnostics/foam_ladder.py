"""(2026-12-06) Foam GRADES for the walker: map the sim foam (floor solref [tc, dampratio], solimp width; elliptic cones, as
walkenv.perturb_model / zeroshot_cases foamE) to two numbers that can ALSO be measured on a real foam sample on the bench:
  stand_sink_cm   Go1 standing in its home pose (PD at the default pose, nominal mass): how far the feet sit below the
                  surface they stand on when the floor is rigid (mean over the 4 feet, last 1 s of 3 s).
  puck_sink_cm    a 3.2 kg puck (a quarter of the Go1, foot-sized sphere) resting on the foam: static sink.
  puck_rebound    the same puck dropped from 5 cm: rebound height / drop height (0 = dead foam, 1 = elastic).
Bench version: a 3.2 kg weight on a Go1-foot-sized pad (static sink with a ruler / mocap), and the drop (video or mocap).
CPU MuJoCo only, no policy.   ~/venvs/pg0/bin/python diagnostics/foam_ladder.py --out results/foam_ladder_1206.json
"""
import argparse, itertools, json, os, sys
import numpy as np
import mujoco
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from ilc_go1lla import goalwalk as GW, walkenv as WE       # noqa: E402
from mujoco_playground._src.locomotion.go1 import go1_constants as C   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--tc', type=float, nargs='+', default=[0.02, 0.04, 0.06, 0.1, 0.15, 0.2])
ap.add_argument('--width', type=float, nargs='+', default=[0.01, 0.02, 0.05, 0.08, 0.12])
ap.add_argument('--dr', type=float, nargs='+', default=[1.0, 2.0])
ap.add_argument('--out', required=True)
a = ap.parse_args()

env = GW.GoalWalker(config=GW.default_config('vel2'))
M0 = env.mj_model
FLOOR = WE.FLOOR
SITES = [M0.site(s).id for s in C.FEET_SITES]


def set_foam(m, tc, width, dr, geom):
    m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    if tc is not None:
        m.geom_solref[geom] = [tc, dr]
        m.geom_solimp[geom] = [0.0, 0.95, width, 0.5, 2.0]


def stand_feet_z(tc, width, dr):
    m = _copy(M0)
    set_foam(m, tc, width, dr, FLOOR)
    d = mujoco.MjData(m)
    d.qpos[:] = np.asarray(env._init_q)
    d.ctrl[:] = np.asarray(env._default_pose)
    mujoco.mj_forward(m, d)
    n = int(3.0 / m.opt.timestep)
    zs = []
    for k in range(n):
        mujoco.mj_step(m, d)
        if k >= n - int(1.0 / m.opt.timestep):
            zs.append([d.site_xpos[s][2] for s in SITES])
    return float(np.mean(zs)), float(d.qpos[2])


def _copy(m):
    import copy
    return copy.deepcopy(m)


PUCK = """<mujoco><option timestep="0.002" cone="elliptic"/><worldbody>
<geom name="floor" type="plane" size="2 2 0.1"/>
<body name="puck" pos="0 0 {z}"><freejoint/><geom type="sphere" size="0.02" mass="3.2"/></body></worldbody></mujoco>"""


def puck(tc, width, dr):
    m = mujoco.MjModel.from_xml_string(PUCK.format(z=0.02 + 0.05))
    set_foam(m, tc, width, dr, 0)
    d = mujoco.MjData(m)
    zs = []
    for _ in range(int(3.0 / m.opt.timestep)):
        mujoco.mj_step(m, d); zs.append(d.qpos[2])
    zs = np.array(zs)
    rest = zs[-200:].mean()
    k_imp = np.argmin(zs[:int(0.6 / m.opt.timestep)])               # first bottom-out
    reb = zs[k_imp:k_imp + int(0.6 / m.opt.timestep)].max()
    return dict(puck_sink_cm=round(100 * (0.02 - rest), 2), puck_rebound=round(float(max(0.0, (reb - rest)) / 0.05), 3),
                puck_max_sink_cm=round(100 * (0.02 - zs.min()), 2))


z_rigid, h_rigid = stand_feet_z(None, None, None)
res = dict(rigid=dict(feet_z=z_rigid, trunk_h=h_rigid), grades=[])
for tc, w, dr in itertools.product(a.tc, a.width, a.dr):
    z, h = stand_feet_z(tc, w, dr)
    r = dict(tc=tc, width=w, dr=dr, stand_sink_cm=round(100 * (z_rigid - z), 2), trunk_drop_cm=round(100 * (h_rigid - h), 2), **puck(tc, w, dr))
    res['grades'].append(r)
    print(json.dumps(r), flush=True)
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
json.dump(res, open(a.out, 'w'), indent=1)
