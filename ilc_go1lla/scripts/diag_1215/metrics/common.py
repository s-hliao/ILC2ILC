import sys, math, numpy as np, mujoco, jax, jax.numpy as jnp
sys.path.insert(0, '/tmp/claude-1009/-home-henry-ilc-ws/7d0b8e2b-7de4-4a0e-8e5f-5066c296f188/scratchpad/metrics')
import stabmetrics as SM
DT = 0.02
_vm = jax.jit(jax.vmap(SM.margins))
def traj_metrics(m, fs, p, quat, qj):
    """per-step [cp, orb, esm, fa, tilt] from a logged trajectory (CoM velocity / acceleration by central differences)."""
    d = mujoco.MjData(m); n = len(p); com = np.zeros((n, 3)); feet = np.zeros((n, 4, 3)); upz = np.zeros(n)
    for k in range(n):
        d.qpos[:3] = p[k]; d.qpos[3:7] = quat[k]; d.qpos[7:] = qj[k]; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        com[k] = d.subtree_com[1]; feet[k] = d.site_xpos[fs]; upz[k] = d.xmat[1][8]
    v = np.gradient(com, DT, axis=0); a = np.gradient(v, DT, axis=0)
    return np.asarray(_vm(jnp.asarray(com), jnp.asarray(v), jnp.asarray(a), jnp.asarray(feet), jnp.asarray(upz)))
