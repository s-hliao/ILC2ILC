"""The perturbation cases (LLA-MPPI-style); see ilc_go1lla/walkenv.py for their meaning."""
CASES = {
    'nominal': {},
    'weakFR50': dict(weak_leg=('FR', 0.5)),
    'weakFR35': dict(weak_leg=('FR', 0.35)),
    'weakFR20': dict(weak_leg=('FR', 0.2)),
    'weakFR12': dict(weak_leg=('FR', 0.12)),
    'lockFR': dict(weak_leg=('FR', 0.0)),
    'lockRL': dict(weak_leg=('RL', 0.0)),
    'payload2R': dict(payload=(2.0, -0.10, 0.08)),
    'payload3R': dict(payload=(3.0, -0.10, 0.08)),
    'payload3L': dict(payload=(3.0, 0.10, 0.08)),
    'payload4R': dict(payload=(4.0, -0.10, 0.08)),
    'payload5R': dict(payload=(5.0, -0.10, 0.08)),
    'foam': dict(foam=(0.08, 0.10)),
    'foam_mid': dict(foam=(0.11, 0.12)),
    'foam_soft': dict(foam=(0.15, 0.15)),
    'combo': dict(weak_leg=('FR', 0.5), payload=(3.0, -0.10, 0.08), foam=(0.08, 0.10)),
    # (11-26) harsher combos for the falls -> no-falls screen (use with --cone elliptic)
    'comboW35P4S': dict(weak_leg=('FR', 0.35), payload=(4.0, -0.10, 0.08), foam=(0.2, 0.15, 1.0)),
    'comboW20F': dict(weak_leg=('FR', 0.2), foam=(0.1, 0.05, 2.0)),
    'comboW35F': dict(weak_leg=('FR', 0.35), foam=(0.1, 0.05, 2.0)),
    'comboP5F': dict(payload=(5.0, -0.10, 0.08), foam=(0.1, 0.05, 2.0)),
    # elliptic-cone versions for stage_goalwalk.py (which has no --cone flag); identical to the screen's --cone elliptic
    'comboW20FE': dict(weak_leg=('FR', 0.2), foam=(0.1, 0.05, 2.0), cone='elliptic'),
    'comboP5FE': dict(payload=(5.0, -0.10, 0.08), foam=(0.1, 0.05, 2.0), cone='elliptic'),
    # (11-27) HARDWARE-FEASIBLE: the Go1 carries up to 5 lb = 2.27 kg (user); 10 cm right, 8 cm up, as payload*R
    'comboP2FE': dict(payload=(2.27, -0.10, 0.08), foam=(0.1, 0.05, 2.0), cone='elliptic'),
    'payload2RE': dict(payload=(2.27, -0.10, 0.08), cone='elliptic'),
    'weakFR35E': dict(weak_leg=('FR', 0.35), cone='elliptic'),
    'weakFR50E': dict(weak_leg=('FR', 0.5), cone='elliptic'),
}


def parse_case(c):
    """A CASES name, or a spec: foam:tc,width[,dampratio] | payload:m,dy,dz | weak:leg,scale."""
    if c in CASES:
        return dict(CASES[c])
    kind, vals = c.split(':')
    if kind == 'weak':
        leg, sc = vals.split(',')
        return dict(weak_leg=(leg, float(sc)))
    v = tuple(float(x) for x in vals.split(','))
    if kind == 'foamE':                                         # (11-24) foam + elliptic friction cones (goalstage.GoalSimWalker only)
        return dict(foam=v, cone='elliptic')
    return {'foam': dict(foam=v), 'payload': dict(payload=v)}[kind]
