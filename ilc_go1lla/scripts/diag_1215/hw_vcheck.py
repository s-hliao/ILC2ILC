import sys, numpy as np
sys.path.insert(0, '.')
from ilc_go1lla.srb import quat_R
z = np.load('runs/hw/q1213/LF_book2/walks/walk_000.npz', allow_pickle=True)
q, v, p = z['quat'], z['v'], z['p']
R = np.array([np.asarray(quat_R(x)) for x in q])
# angular velocity from finite differences: dR = R_{k+1} R_k^T (world), R_k^T R_{k+1} (body)
def vee(M): return 0.5 * np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
ww = np.array([vee(R[k + 1] @ R[k].T) / 0.02 for k in range(len(R) - 1)]); wb = np.array([vee(R[k].T @ R[k + 1]) / 0.02 for k in range(len(R) - 1)])
vl = (p[1:] - p[:-1]) / 0.02
c = lambda a, b: [round(float(np.corrcoef(a[:, i], b[:, i])[0, 1]), 2) for i in range(3)]
print('logged v[:,3:6] vs FD body omega corr', c(v[:-1, 3:6], wb), '| vs FD world omega', c(v[:-1, 3:6], ww))
print('logged v[:,0:3] vs FD world linvel corr', c(v[:-1, :3], vl), '| vs body', c(v[:-1, :3], np.einsum('kji,kj->ki', R[:-1], vl)))
