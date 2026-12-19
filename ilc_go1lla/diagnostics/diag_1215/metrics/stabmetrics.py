"""(12-18) Signed tip-over stability margins (positive = stable), jax (also works on numpy inputs). For each edge of the support
polygon (convex hull of the 4 feet, ordered around their centroid), worst edge wins.
  cp   : signed distance (m) of the capture point (CoM + v*tau) inside the edge      [Pratt 2006 / DCM]
  orb  : (g/h) x|x| - v|v|, x = CoM distance inside the edge, v = outward CoM speed  [LIP orbital energy, Kajita]
  esm  : g * (rise of the CoM to pass over the edge, signed) - 0.5 v_out+^2  (m^2/s^2) [Messuri & Klein 1985; dynamic ESM]
  fa   : signed angle between the net non-support force (g - a) and the edge->CoM direction, x |f| [Papadopoulos & Rey 1996]
  tilt : -(tilt angle) (baseline)"""
import jax.numpy as jnp
G, H = 9.81, 0.28
TAU = (H / G) ** 0.5
NAMES = ('cp', 'orb', 'esm', 'fa', 'tilt')


def margins(com, v, acc, feet, upz):
    """com (3,), v (3,) CoM velocity, acc (3,), feet (4, 3) world, upz = body z-axis . world z."""
    c = feet.mean(0)
    ang = jnp.arctan2(feet[:, 1] - c[1], feet[:, 0] - c[0])
    order = jnp.argsort(ang)
    P = feet[order]; Q = jnp.roll(P, -1, axis=0)                # edges P_i -> Q_i, counter-clockwise
    e = Q - P; eh = e[:, :2] / (jnp.linalg.norm(e[:, :2], axis=1, keepdims=True) + 1e-9)
    n_in = jnp.stack([-eh[:, 1], eh[:, 0]], 1)                   # inward normal (CCW polygon)
    x_in = jnp.sum((com[None, :2] - P[:, :2]) * n_in, 1)         # CoM horizontal distance inside each edge
    v_out = -jnp.sum(v[None, :2] * n_in, 1)                      # outward CoM speed
    xi = com[:2] + v[:2] * TAU
    cp = jnp.min(jnp.sum((xi[None] - P[:, :2]) * n_in, 1))
    orb = jnp.min((G / H) * x_in * jnp.abs(x_in) - v_out * jnp.abs(v_out))
    # ESM: CoM rotating about the edge line; R = CoM - its projection on the edge line (3-D)
    e3 = e / (jnp.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
    r = com[None] - P; R = r - jnp.sum(r * e3, 1, keepdims=True) * e3
    Rn = jnp.linalg.norm(R, axis=1)
    rise = jnp.where(x_in >= 0, Rn - R[:, 2], -(Rn - R[:, 2]))
    esm = jnp.min(G * rise - 0.5 * jnp.maximum(v_out, 0.0) ** 2)
    # force-angle (Papadopoulos & Rey 1996): in the plane perpendicular to each edge, coordinates (u = inward horizontal, w = up);
    # l = CoM -> edge, f = net non-support force per unit mass (gravity - acceleration); theta = signed angle from l to f,
    # positive when f is rotated inward of l (force line passes inside the edge); measure = theta * |f_perp|.
    f = jnp.array([0.0, 0.0, -G]) - acc
    hz = com[2] - 0.5 * (P[:, 2] + Q[:, 2])
    lu, lw = -x_in, -hz
    fu = jnp.sum(f[None, :2] * n_in, 1); fw = jnp.full_like(fu, f[2])
    th = jnp.arctan2(fw, fu) - jnp.arctan2(lw, lu)
    th = (th + jnp.pi) % (2 * jnp.pi) - jnp.pi
    fa = jnp.min(th * jnp.sqrt(fu ** 2 + fw ** 2))
    tilt = -jnp.arccos(jnp.clip(upz, -1, 1))
    return jnp.stack([cp, orb, esm, fa, tilt])
