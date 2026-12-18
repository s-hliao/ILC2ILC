#!/usr/bin/env python3
"""make_tracks.py COMMAND [options]: writes the track files (x, y, theta, speed) of ../tracks/tight/ (use with F1T_TRACKS).

    tight     square2fast and figfast shortened to fit the room       [--each 0.5] [--each-fig 0.25] [--plot PNG]
    extra     more training tracks: both mirrored, and a stadium
    big       oval and bean for the plastic car (turns R 1.65 m)      [--peanuts: the deep-waisted peanuts as well]
    fig8      a figure-eight of two circular lobes                    NAME --R 0.95 --alpha 60 [--rot 26] [--speed 2.5] [--any-size]
    heldout   mocap_squareH, the held-out rounded square              [--scale 0.9]
    scaled    a published centre line, scaled (ORCA, ETHZMobil)       TRACK_JSON|CENTER_TXT [--scale 4.3] [--name orca43]

An existing track file of the same name is OVERWRITTEN: give --dst DIR to write elsewhere first. A track that changes needs its plans
solved again. (2026-12-18: one file from make_{tight,extra,big,fig8,heldout,orca}_track(s).py.)
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # distilc/
sys.path.insert(0, HERE)
import distilc_paths                             # noqa: E402,F401  (distilc's folders)
import tracks                                    # noqa: E402

RAW = os.path.join(HERE, '..', 'tracks', 'raw')
TIGHT = os.path.join(HERE, '..', 'tracks', 'tight')
BOX = ((-2.19, 0.69), (-2.25, 1.65))                          # fig8: the room box (square2fast's and figfast's footprint)
CX, CY, BW, BH, MARGIN = -0.75, -0.30, 3.5, 5.0, 0.1          # big: 3.5 x 5 m about the room box's centre, footprint MARGIN inside


# ---- shared ---------------------------------------------------------------------------------------------------------------
def heading(x, y):
    return np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))


def load(folder, name):
    h = dict(np.load(os.path.join(folder, f'{name}.npz'), allow_pickle=True))
    return h, np.asarray(h['x'], float), np.asarray(h['y'], float)


def track(folder, name):
    """The arc-length spline the pipeline uses."""
    tracks.TRACK_DIR = folder
    return tracks.Track(name)


def save(dst, name, x, y, **fields):
    """Writes the track (heading recomputed) and prints its size as the pipeline sees it."""
    np.savez(os.path.join(dst, f'{name}.npz'), **{**fields, 'x': x, 'y': y, 'theta': heading(x, y)})
    t = track(dst, name)
    print(f'{name}: {np.ptp(x):.2f} x {np.ptp(y):.2f} m (x {x.min():.2f}..{x.max():.2f}, y {y.min():.2f}..{y.max():.2f}), '
          f'length {t.length:.2f} m, tightest radius {1 / np.abs(t.kappa_smooth()).max():.2f} m, turns {t.turns:+.0f}, '
          f'design speed {t.design_speed:.2f} m/s')


def arc(c, r, a0, a1, ds=0.01):
    n = max(2, int(abs(a1 - a0) * r / ds))
    t = np.linspace(a0, a1, n, endpoint=False)
    return np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)]


def line(p, q, ds=0.01):
    n = max(2, int(np.hypot(*(np.subtract(q, p))) / ds))
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    return np.asarray(p) + t * (np.asarray(q) - np.asarray(p))


# ---- tight ----------------------------------------------------------------------------------------------------------------
def cut_straights(x, y, c, r):
    """square2fast: its two long sides are straight (heading within 4 deg of +-y) for y in -0.76..0.27; the band [c - r/2, c + r/2]
    inside that is cut out and the two halves joined, so the corners are unchanged and the straights just shorter."""
    keep = np.abs(y - c) >= r / 2
    return x[keep], np.where(y > c, y - r / 2, y + r / 2)[keep], keep


def squash(y, f):
    """figfast (no straights): a uniform y-scale about the centre, the gentlest option on curvature (max |kappa| 1.59 -> 2.13 1/m;
    lobe-local bands: 2.9-3.6 1/m)."""
    c = 0.5 * (y.min() + y.max())
    return c + (y - c) * f


def tight(a):
    """(user, 2026-10-09) the two tracks shortened in their long (y) direction, for a room with small tolerances."""
    rows = []
    for name in ('mocap_square2fast', 'mocap_figfast'):
        h, x, y = load(RAW, name)
        ext = y.max() - y.min()
        if name == 'mocap_square2fast':
            x2, y2, keep = cut_straights(x, y, 0.5 * (y.min() + y.max()), 2 * a.each)
        else:
            x2, y2, keep = x, squash(y, (ext - 2 * a.each_fig) / ext), np.ones(len(x), bool)
        for k in [k for k, v in h.items() if np.ndim(v) >= 1 and np.shape(v)[-1] == len(x) and k not in ('x', 'y', 'theta')]:
            h[k] = np.asarray(h[k])[..., keep]                # per-waypoint fields (speed, vs) follow the kept waypoints
        save(a.dst, name, **{**h, 'x': x2, 'y': y2})
        old, new = track(RAW, name), track(a.dst, name)
        ko, kn = np.abs(old.kappa_smooth()), np.abs(new.kappa_smooth())
        print(f'  from the original: y extent {ext:.2f} -> {np.ptp(y2):.2f} m, length {old.length:.2f} -> {new.length:.2f} m, '
              f'max |kappa| {ko.max():.2f} -> {kn.max():.2f} 1/m, 95th pct {np.percentile(ko, 95):.2f} -> {np.percentile(kn, 95):.2f}')
        rows.append((name, x, y, x2, y2))
    if a.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(9, 6))
        for k, (name, x, y, x2, y2) in enumerate(rows):
            ax[k].plot(x, y, color='0.7', lw=1, label='original')
            ax[k].plot(x2, y2, color='#0072B2', lw=2, label='tight')
            ax[k].set_aspect('equal'); ax[k].grid(alpha=0.3); ax[k].set_title(name)
        ax[0].legend(fontsize=8)
        fig.savefig(a.plot, dpi=90)


# ---- extra ----------------------------------------------------------------------------------------------------------------
def stadium(R=0.55, S=1.2, c=(-0.75, -0.25), n=500):
    """Counter-clockwise: up the right straight, the top half circle, down the left, the bottom half circle."""
    x, y = np.zeros(n), np.zeros(n)
    for i, si in enumerate(np.linspace(0, 2 * S + 2 * np.pi * R, n, endpoint=False)):
        if si < S:                                            # right straight, going up
            x[i], y[i] = R, -S / 2 + si
        elif si < S + np.pi * R:                              # top arc
            b = (si - S) / R
            x[i], y[i] = R * np.cos(b), S / 2 + R * np.sin(b)
        elif si < 2 * S + np.pi * R:                          # left straight, going down
            x[i], y[i] = -R, S / 2 - (si - S - np.pi * R)
        else:                                                 # bottom arc
            b = np.pi + (si - 2 * S - np.pi * R) / R
            x[i], y[i] = R * np.cos(b), -S / 2 + R * np.sin(b)
    return x + c[0], y + c[1]


def extra(a):
    """(2026-10-27) on the two training tracks alone our networks overfit them (held-out squareH: 72-75 % vs ~97 % for PPO+DR / the
    plan LQR). These stay inside square2fast's footprint, and none is a rounded square like the held-out track: both tracks mirrored in x
    (the other turning direction), and a stadium (radius 0.55 m, straights 1.2 m, 2.9 m/s)."""
    for name in ('mocap_square2fast', 'mocap_figfast'):
        h, x, y = load(TIGHT, name)
        save(a.dst, f'{name}M', **{**h, 'x': 2 * (0.5 * (x.min() + x.max())) - x, 'y': y})
    x, y = stadium()
    save(a.dst, 'mocap_stadT', x, y, speed=np.full(len(x), 2.9))


# ---- big ------------------------------------------------------------------------------------------------------------------
def oval(R, Ls):
    """Counter-clockwise stadium, straights along y of length Ls, centred at 0."""
    h = Ls / 2
    return np.concatenate([line((R, -h), (R, h)), arc((0, h), R, 0, np.pi), line((-R, h), (-R, -h)), arc((0, -h), R, np.pi, 2 * np.pi)])


def bean(R, d, R2):
    """Counter-clockwise: lobes centred (0, +-d), radius R; concave arcs centred (+-xc, 0), radius R2, tangent to both lobes.
    Returns the points and the waist's half-width."""
    xc = np.sqrt((R + R2) ** 2 - d ** 2)
    g = np.arctan2(d, xc)                                     # angle of the lobe-centre -> arc-centre lines from the x axis
    return np.concatenate([arc((0, d), R, -g, np.pi + g),                     # top lobe, over the top (CCW)
                           arc((-xc, 0), R2, g, -g),                          # west concave arc (CW around its centre)
                           arc((0, -d), R, np.pi - g, 2 * np.pi + g),         # bottom lobe, under the bottom (CCW)
                           arc((xc, 0), R2, np.pi + g, np.pi - g)]), xc - R2  # east concave arc (CW)


def big(a):
    """(2026-11-07, user: plastic must run >= 2 m/s, "can make it wider if necessary") sized to the plastic car's MEASURED steering limit
    (curvature at full lock 0.72 1/m at 1.75-2.0 m/s, 0.60 at 2.0-2.25 -> turns of radius >= ~1.65 m). The oval is for practice; the bean
    is held out (its curvature changes sign). Each is written counter-clockwise (NAME) and clockwise (NAME + 'CW').
    --peanuts ("needs to be a much deeper waist"): lobes filling the 4.8 m length, slower corners accepted."""
    def both_ways(name, P):
        P = P + np.array([CX, CY]) - 0.5 * (P.min(0) + P.max(0))
        w, h = np.ptp(P[:, 0]), np.ptp(P[:, 1])
        assert w <= BW - 2 * MARGIN + 1e-6 and h <= BH - 2 * MARGIN + 1e-6, (name, w, h)
        for nm, Q in ((name, P), (name + 'CW', P[::-1])):
            save(a.dst, nm, Q[:, 0], Q[:, 1], speed=np.array(2.5))

    R = (BW - 2 * MARGIN) / 2                                 # 1.65 m: the widest turn the box allows
    both_ways('mocap_oval165', oval(R, BH - 2 * MARGIN - 2 * R))
    shapes = [('mocap_bean165', R, R)]
    if a.peanuts:
        shapes += [(f'mocap_pnut{int(round(r * 100))}w{int(round(r2 * 100))}', r, r2) for r, r2 in ((1.25, 1.0), (1.2, 0.8), (1.15, 0.7))]
    for name, r, r2 in shapes:
        P, waist = bean(r, (BH - 2 * MARGIN) / 2 - r, r2)
        both_ways(name, P)
        print(f'  lobes R {r:.2f}, concave arcs R {r2:.2f}, waist half-width {waist:.2f} m = {waist / r:.0%} of the lobes')


# ---- fig8 -----------------------------------------------------------------------------------------------------------------
def fig8(a, n=600):
    """(2026-10-31, user: figfast "with more forgiving geometry ... still needs to be challenging, just not infeasible") two lobes of
    radius R joined by straights that cross at half-angle alpha from the lobes' axis, rotated and centred in the room box. figfast's
    tightest radius is 0.58 m, below the car's kinematic limit (wheelbase / tan(s_max) = 0.93 m)."""
    alpha = np.radians(a.alpha)
    l = a.R / np.sin(alpha) * np.cos(alpha)
    turn = np.pi + 2 * alpha
    # from the crossing: straight, left lobe, straight through the crossing, right lobe
    segs = [(l, 0.0), (a.R * turn, 1 / a.R), (2 * l, 0.0), (a.R * turn, -1 / a.R), (l, 0.0)]
    ds = sum(s for s, _ in segs) / n
    h, x, y, P = np.pi / 2 - alpha, 0.0, 0.0, []
    for s, k in segs:
        for _ in range(int(round(s / ds))):
            P.append((x, y))
            x += ds * np.cos(h + ds * k / 2)
            y += ds * np.sin(h + ds * k / 2)
            h += ds * k
    c, s = np.cos(np.radians(a.rot)), np.sin(np.radians(a.rot))
    P = np.array(P) @ np.array([[c, s], [-s, c]])
    P += np.array([np.mean(BOX[0]), np.mean(BOX[1])]) - 0.5 * (P.min(0) + P.max(0))
    w, h = np.ptp(P[:, 0]), np.ptp(P[:, 1])
    assert a.any_size or (w <= np.ptp(BOX[0]) + 1e-3 and h <= np.ptp(BOX[1]) + 1e-3), (w, h)
    save(a.dst, a.name, P[:, 0], P[:, 1], speed=np.array(a.speed))


# ---- heldout, scaled ------------------------------------------------------------------------------------------------------
def heldout(a):
    """The held-out track of the car's perturbation suite: llampc's mocap_square (3.1 x 3.1 m, tightest radius 0.82 m) scaled about its
    centre to fit the room. Needs ../tracks/raw/mocap_square.npz, which is not in this repo (it is LLA-MPC's)."""
    h, x, y = load(RAW, 'mocap_square')
    cx, cy = 0.5 * (x.min() + x.max()), 0.5 * (y.min() + y.max())
    save(a.dst, 'mocap_squareH', **{**h, 'x': cx + (x - cx) * a.scale, 'y': cy + (y - cy) * a.scale})


def scaled(a):
    """(2026-11-05, user: "harder track like ethzurich orca") SIMULATION ONLY: too big for the mocap room. Sources:
    ORCA       github.com/alexliniger/MPCC C++/Params/track.json; x4.3 (the 1:43 cars' scale over the F1TENTH's): 77 m a lap, R 0.80 m
    ETHZMobil  github.com/jainachin/bayesrace bayes_race/tracks/src/ethzMobil_center.txt; --name ethzmobil43: 55 m, R 1.28 m"""
    if a.source.endswith('.txt'):                             # two rows, x and y
        x, y = np.loadtxt(a.source, delimiter=',')
    else:
        t = json.load(open(a.source))
        x, y = np.asarray(t['X'], float), np.asarray(t['Y'], float)
    assert x.shape == y.shape and x.ndim == 1 and np.all(np.isfinite(x)) and np.all(np.isfinite(y)), 'bad centreline'
    cx, cy = 0.5 * (x.min() + x.max()), 0.5 * (y.min() + y.max())
    save(a.dst, a.name, (x - cx) * a.scale, (y - cy) * a.scale, speed=np.float64(2.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True, metavar='COMMAND')

    def command(f):
        p = sub.add_parser(f.__name__, description=f.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        p.add_argument('--dst', default=TIGHT, help='output directory (default ../tracks/tight)')
        p.set_defaults(run=f)
        return p

    p = command(tight)
    p.add_argument('--each', type=float, default=0.5, help="m taken off each end of square2fast's long direction")
    p.add_argument('--each-fig', type=float, default=0.25, help="m taken off each end of figfast's: 0.5 makes its lobes (0.47 m) tighter "
                   "than the car steers through on mu 0.2; 0.25 (0.58 m) is the user's choice (2026-10-09)")
    p.add_argument('--plot', default=None, help='save a before / after picture here')
    command(extra)
    command(big).add_argument('--peanuts', action='store_true', help='also the three deep-waisted peanuts')
    p = command(fig8)
    p.add_argument('name')
    p.add_argument('--R', type=float, required=True, help='lobe radius (m)')
    p.add_argument('--alpha', type=float, required=True, help='crossing half-angle from the lobe axis (deg)')
    p.add_argument('--rot', type=float, default=0.0, help='rotation in the room (deg)')
    p.add_argument('--speed', type=float, default=2.5, help='design speed (m/s)')
    p.add_argument('--any-size', action='store_true', help='allow a track larger than the room box')
    command(heldout).add_argument('--scale', type=float, default=0.9)
    p = command(scaled)
    p.add_argument('source', metavar='TRACK_JSON|CENTER_TXT')
    p.add_argument('--scale', type=float, default=4.3)
    p.add_argument('--name', default='orca43')
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    a.run(a)


if __name__ == '__main__':
    main()
