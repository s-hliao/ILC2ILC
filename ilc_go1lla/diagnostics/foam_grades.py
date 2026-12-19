"""(2026-12-06) Five sim foam GRADES (elliptic cones; walkenv foam = floor solref [tc, dr] + solimp width), firm -> very soft,
picked from diagnostics/foam_ladder.py (results/foam_ladder_1206.json) by the static sink of a 3.2 kg puck (a quarter of the Go1 on a
foot-sized 2 cm sphere). 'deploy' is the foam fitted to the robot's real falls (11-24, foamE:0.1,0.05,2.0).
Bench counterpart: press a Go1-foot-sized ball into the foam sample with 1-4 kg and measure the sink; drop 3.2 kg from 5 cm.
    ~/venvs/pg0/bin/python diagnostics/foam_grades.py      # prints each grade's puck force-sink curve (the bench table)
"""
GRADES = {                     # name: (tc s, width m, dampratio)
    'firm': (0.02, 0.02, 2.0),
    'medium': (0.04, 0.05, 2.0),
    'deploy': (0.1, 0.05, 2.0),
    'soft': (0.15, 0.08, 2.0),
    'xsoft': (0.2, 0.12, 2.0),
}


def spec(name):
    tc, w, dr = GRADES[name]
    return f'foamE:{tc},{w},{dr}'


if __name__ == '__main__':
    import json
    import numpy as np
    import mujoco
    X = """<mujoco><option timestep="0.002" cone="elliptic"/><worldbody><geom type="plane" size="2 2 0.1"/>
<body pos="0 0 {z}"><freejoint/><geom type="sphere" size="0.02" mass="{m}"/></body></worldbody></mujoco>"""
    for name, (tc, w, dr) in GRADES.items():
        row = dict(grade=name, tc=tc, width=w, dr=dr)
        for m in (1.0, 2.0, 3.2, 4.0):
            mm = mujoco.MjModel.from_xml_string(X.format(z=0.02, m=m))
            mm.geom_solref[0] = [tc, dr]; mm.geom_solimp[0] = [0.0, 0.95, w, 0.5, 2.0]
            d = mujoco.MjData(mm)
            for _ in range(1500):
                mujoco.mj_step(mm, d)
            row[f'sink_cm_{m:g}kg'] = round(100 * (0.02 - float(np.mean(d.qpos[2]))), 2)
        mm = mujoco.MjModel.from_xml_string(X.format(z=0.07, m=3.2))
        mm.geom_solref[0] = [tc, dr]; mm.geom_solimp[0] = [0.0, 0.95, w, 0.5, 2.0]
        d = mujoco.MjData(mm); zs = []
        for _ in range(1500):
            mujoco.mj_step(mm, d); zs.append(d.qpos[2])
        row['drop5cm_max_sink_cm'] = round(100 * (0.02 - min(zs)), 2)
        print(json.dumps(row))
