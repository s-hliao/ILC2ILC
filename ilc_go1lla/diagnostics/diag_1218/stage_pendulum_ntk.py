"""diagnostics/diag_1218/stage_pendulum_ntk.py (12-19): copy of stages/stage_pendulum.py with --step ntk (EXPLORATORY, not the
paper's step): the GN step in the network's function space (ilc_go1lla/ntkstep.py), one solve over all segments; --ntk-delta = its
regularizer. --step box keeps the original step. Original docstring:

stage_pendulum.py (2026-12-18): the DistILC stage for the PENDULUM walker (ilc_go1lla/pendwalk.py), same loop as
stages/stage_continuous.py with the XA settings (rows = task rows with the training kernel + the pole row; box-GN step, beta 0.5,
cap, max_lag 25, cross K; refit with age decay, no anchor):
  - the "real" robot = the pendulum walker with a different pole (--real-pole M_TIP L FRICTIONLOSS);
  - G from the NOMINAL pole (ilc_go1lla/pendG.py), or from the real pole with --oracle-G 1 (diagnostic only);
  - practice: --practice random goals in the room, or --fixed-course (the same course every iteration: classic ILC repetition).
(12-19, ILC-ability fixes, user: "keep going until you finish") --smooth K: G averaged over K linearizations at action noise
N(0, --smooth-sigma^2) (randomized smoothing); --trust 1: the cap follows rho = realized / predicted J change (x2 if > 0.75,
x0.5 if < 0.25, within [0.01, 0.2]); --real-th-offset / --real-th-delay: the real pole sensor's zero offset (deg) / delay (steps).
Logged per iteration: goals reached, robot falls, pole stop hits, share of time on a stop, rms pole angle, practice J.
    python stages/stage_pendulum.py --params P --real-pole 0.45 0.40 0.0 --room -2.39 1.92 -2.56 2.50 --out runs/pend/X
"""
import argparse, json, os, pickle, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from ilc_go1lla import ntkstep as NT
from ilc_go1lla import srb as S, goalstage as GS, boxgn as BG, pendwalk as PW, pendstage as PS, pendG as PG   # noqa: E402
import jax                                                                      # noqa: E402
import jax.numpy as jnp                                                         # noqa: E402
import optax                                                                    # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--params', required=True)
ap.add_argument('--real-pole', type=float, nargs=3, required=True, help='tip mass (kg), length (m), pivot frictionloss (N m)')
ap.add_argument('--oracle-G', type=int, default=0)
ap.add_argument('--real-th-offset', type=float, default=0.0)
ap.add_argument('--real-th-delay', type=int, default=0)
ap.add_argument('--smooth', type=int, default=0)
ap.add_argument('--smooth-sigma', type=float, default=0.02)
ap.add_argument('--trust', type=int, default=0)
ap.add_argument('--fixed-course', default='')
ap.add_argument('--room', type=float, nargs=4, required=True)
ap.add_argument('--room-margin', type=float, default=0.4)
ap.add_argument('--reset-inset', type=float, default=0.15)
ap.add_argument('--hop', type=float, nargs=2, default=[1.0, 1.5])
ap.add_argument('--iters', type=int, default=5)
ap.add_argument('--practice', type=int, default=8)
ap.add_argument('--extra', type=float, default=3.0)
ap.add_argument('--max-falls', type=int, default=3)
ap.add_argument('--cross', type=int, default=25)
ap.add_argument('--beta', type=float, default=0.5)
ap.add_argument('--delta', type=float, default=0.05)
ap.add_argument('--cap', type=float, default=0.03)
ap.add_argument('--max-lag', type=int, default=25)
ap.add_argument('--window', type=int, default=10)
ap.add_argument('--age-decay', type=float, default=0.5)
ap.add_argument('--fit-steps', type=int, default=800)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--step', default='ntk', choices=['ntk', 'box'])
ap.add_argument('--ntk-delta', type=float, default=1.0)
ap.add_argument('--out', required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
log = open(os.path.join(a.out, 'progress.jsonl'), 'a')
T0, DT, W, NR = time.time(), 0.02, a.window, PG.NR
lo_x, hi_x, lo_y, hi_y = a.room
GS.TASK_KERNEL = True
GS.TASK_SLOW_D = PW.default_config('run').get('slow_d'); GS.TASK_VMAX = PW.default_config('run').get('vmax')


def emit(d):
    d = dict(d, wall_s=round(time.time() - T0, 1))
    log.write(json.dumps(d) + '\n'); log.flush(); print(json.dumps(d), flush=True)


NOM_POLE = PW.PendCfg()
REAL_POLE = PW.PendCfg(m_tip=a.real_pole[0], L=a.real_pole[1], frictionloss=a.real_pole[2])
real = PS.PendChainWalker(a.params, REAL_POLE, th_offset_deg=a.real_th_offset, th_delay=a.real_th_delay)
nom = PS.PendChainWalker(a.params, NOM_POLE)
KIN = S.LegKin(GS.GoalSimWalker('runs/goalwalk/run_full_lambda/lightF_s0.pkl', 'run').env.mj_model)   # legs only (fall check)
norm_p, pol0 = real.params[0], real.params[1]
net = real.net
rng = np.random.default_rng(500 + a.seed)
rng_s = np.random.default_rng(1300 + a.seed)
CAP = [a.cap]; TR = dict(J_prev=None, Jp_prev=None)


def set_policy(walker, pol):
    walker.params = (norm_p, pol) + tuple(walker.params[2:])
    walker._chain = jax.jit(walker._rollout_chain, static_argnames=('n',))


def yaw_of(q):
    return float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)))


def next_goals(p, k):
    mg, out = a.room_margin, []
    for _ in range(k):
        for _ in range(1000):
            b, h = rng.uniform(-np.pi, np.pi), rng.uniform(*a.hop)
            g = p + h * np.array([np.cos(b), np.sin(b)])
            if lo_x + mg <= g[0] <= hi_x - mg and lo_y + mg <= g[1] <= hi_y - mg:
                break
        out.append(g.astype(np.float32)); p = g
    return out


def flight(walker, goals, pose):
    """Goals back to back (fall / leaving the room -> stood up there, pole upright, same goal). Returns segments, end pose, scores."""
    segs, gi0, nf = [], 0, np.zeros(len(goals), int)
    G = np.asarray(goals, np.float32); sc = dict(falls=0, stop_hits=0, stop_steps=0, th_sq=0.0, steps=0)
    while gi0 < len(G):
        rem = G[gi0:]
        prev = np.concatenate([[pose[:2]], rem[:-1]])
        budget = np.array([GS.goal_budget_steps(np.linalg.norm(g - p), a.extra) for g, p in zip(rem, prev)])
        n = int(np.ceil((budget.sum() + 10) / 500) * 500)
        out = walker.rollout_chain(rem, budget, pose, n)
        done = np.where(out['gi'] >= len(rem))[0]
        end = int(done[0]) if len(done) else n
        kf = S.fall_index_feet({k: out[k][:end] for k in ('p', 'quat', 'qj')}, KIN)
        P = out['p'][:end, :2]
        outside = np.where((P[:, 0] < lo_x) | (P[:, 0] > hi_x) | (P[:, 1] < lo_y) | (P[:, 1] > hi_y))[0]
        left = len(outside) > 0 and (kf is None or outside[0] < kf)
        stop = int(outside[0]) if left else (int(kf) if kf is not None else end)
        ps = PS.pole_scores(out, REAL_POLE.theta_max_deg, stop)
        sc['stop_hits'] += ps['stop_hits']; sc['stop_steps'] += int(round(ps['stop_share'] * stop)); sc['th_sq'] += ps['th_rms'] ** 2 * stop
        sc['steps'] += stop; sc['falls'] += int(kf is not None and not left)
        s = 0
        for k in range(stop):
            if out['reach'][k] or out['tmo'][k]:
                segs.append((out, s, k + 1, gi0 + int(out['gi'][k]), 'reached' if out['reach'][k] else 'missed')); s = k + 1
        if stop >= end:
            pose = np.array([*out['p'][end - 1, :2], yaw_of(out['quat'][end - 1])], np.float32)
            break
        j = gi0 + int(out['gi'][stop])
        segs.append((out, s, stop, j, 'left' if left else 'fell'))
        nf[j] += 1
        pose = np.array([*np.clip(out['p'][stop, :2], [lo_x + a.reset_inset, lo_y + a.reset_inset], [hi_x - a.reset_inset, hi_y - a.reset_inset]),
                         yaw_of(out['quat'][stop])], np.float32)
        gi0 = j + 1 if nf[j] >= a.max_falls else j
    return segs, pose, sc


def pi(pol, obs):
    logits = net.policy_network.apply(norm_p, pol, {'state': obs})
    return jnp.tanh(jnp.split(logits, 2, axis=-1)[0])


@jax.jit
def fit_loss(pol, obs, tgt, wts):
    return jnp.sum(wts[:, None] * (pi(pol, obs) - tgt) ** 2) / jnp.sum(wts)


def refit(pol, buf):
    obs = jnp.asarray(np.concatenate([b['obs'] for b in buf])); tgt = jnp.asarray(np.concatenate([b['tgt'] for b in buf]))
    wts = jnp.asarray(np.concatenate([np.full(len(b['obs']), a.age_decay ** b['age']) for b in buf]), jnp.float32)
    opt = optax.adam(a.lr); st = opt.init(pol); gfn = jax.jit(jax.value_and_grad(fit_loss))
    for _ in range(a.fit_steps):
        l, gr = gfn(pol, obs, tgt, wts)
        up, st = opt.update(gr, st, pol); pol = optax.apply_updates(pol, up)
    return pol, float(l)


BUCKET = 100
pol, buf = pol0, []
pose = np.array([(lo_x + hi_x) / 2, (lo_y + hi_y) / 2, 0.0], np.float32)
model_w = real if a.oracle_G else nom
for it in range(a.iters + 1):                                   # the last pass only scores the final network
    set_policy(real, pol); set_policy(nom, pol)
    if a.fixed_course:
        C = json.load(open(a.fixed_course)); goals = [np.asarray(g_, np.float32) for g_ in C['goals']]
        pose = np.array([C['start'][0], C['start'][1], np.radians(C['start'][2])], np.float32)
    else:
        goals = next_goals(pose[:2], a.practice)
    segs, pose, sc = flight(real, goals, pose)
    oc = [x[4] for x in segs]
    score = dict(it=it, reached=oc.count('reached'), missed=oc.count('missed'), falls=sc['falls'], stop_hits=sc['stop_hits'],
                 stop_share=round(sc['stop_steps'] / max(sc['steps'], 1), 4), th_rms=round(float(np.sqrt(sc['th_sq'] / max(sc['steps'], 1))), 3),
                 walk_s=round(sc['steps'] * DT, 1))
    if it == a.iters:
        emit(dict(final=True, **score)); break
    targets, Js, Jp, NTS = [], [], [], []
    Gq = np.asarray(goals, np.float32)
    for i_seg, (out, s, e, gi, outcome) in enumerate(segs):
        n_keep = None
        gseq_full = Gq[np.minimum(np.asarray(out['gi']) + (gi - int(out['gi'][s])), len(Gq) - 1)]   # goal active at each step of out
        if a.cross > 0 and outcome in ('reached', 'missed') and i_seg + 1 < len(segs) and segs[i_seg + 1][0] is out and segs[i_seg + 1][1] == e:
            n_keep = e - s; e = min(e + a.cross, segs[i_seg + 1][2], len(out['p']) - 1)
        n_use = ((e - s - 1) // W) * W + 1
        if n_use < 2 * W + 1:
            continue
        n_keep = min(n_keep, n_use) if n_keep is not None else n_use
        Lb = int(np.ceil((n_use - 1) / BUCKET) * BUCKET) + 1
        idx = np.minimum(np.arange(s, s + Lb), len(out['p']) - 1)
        meas = dict(qpos=np.concatenate([out['p'][idx], out['quat'][idx], out['qj'][idx], out['th'][idx, None]], 1),
                    qvel=np.concatenate([out['v'][idx], out['qd'][idx], out['thd'][idx, None]], 1), a=out['a'][idx], obs_state=out['obs_state'][idx])
        _eps = None
        if a.smooth:
            _eps = rng_s.normal(0, a.smooth_sigma, (a.smooth, Lb, 12)).astype(np.float32); _eps[:, n_keep:] = 0.0
        rows, G = PG.make_G_pend(model_w, nom, meas, gseq_full[idx], W=W, last_a0=out['a'][s - 1] if s > 0 else None, eps=_eps)
        G = np.nan_to_num(np.array(G)); rows = np.array(rows)
        G = G.reshape(G.shape[0], Lb, 12); G[:, n_keep:, :] = 0.0
        nw_use = (n_use - 1) // W
        rows[nw_use * NR:] = 0.0; G[nw_use * NR:] = 0.0
        for j in range(len(rows) // NR):
            G[j * NR:(j + 1) * NR, :max(0, (j + 1) * W - a.max_lag)] = 0.0
        G = G.reshape(len(rows), Lb * 12)
        Js.append(float(np.mean(rows[:nw_use * NR] ** 2)))
        if a.step == 'ntk':
            NTS.append(dict(obs=meas['obs_state'][:n_keep], G=G.reshape(len(rows), Lb, 12)[:nw_use * NR, :n_keep].reshape(nw_use * NR, -1).astype(np.float64),
                            rows=rows[:nw_use * NR].astype(np.float64), a=meas['a'][:n_keep]))
            continue
        N = G.T @ G; lam = a.delta * np.trace(N) / (n_use * 12)
        dstar, _ = BG.box_gn(G.astype(np.float64), rows.astype(np.float64), lam, meas['a'].astype(np.float64), b=1.0, N=N.astype(np.float64))
        du = (a.beta * dstar).reshape(Lb, 12)[:n_use]
        r = np.sqrt(np.mean(du ** 2))
        if r > CAP[0]:
            du *= CAP[0] / r
        _dfull = np.zeros((Lb, 12)); _dfull[:len(du)] = du
        Jp.append(float(np.mean((rows + G @ _dfull.ravel())[:nw_use * NR] ** 2)))
        targets.append(dict(obs=meas['obs_state'][:n_keep], tgt=np.clip(meas['a'][:n_keep] + du[:n_keep], -1, 1)))
    if a.step == 'ntk' and NTS:
        dus, ninfo = NT.ntk_step(pi, pol, NTS, delta=a.ntk_delta, beta=a.beta, cap=CAP[0])
        for sg, du in zip(NTS, dus):
            targets.append(dict(obs=sg['obs'], tgt=np.clip(sg['a'] + du, -1, 1)))
        Jp = [ninfo['J_pred']]; score.update(ntk_rms=ninfo['rms'], ntk_scale=ninfo['scale'])
    _J, _Jp = (float(np.mean(Js)) if Js else None), (float(np.mean(Jp)) if Jp else None)
    rho = None
    if a.trust and TR['J_prev'] is not None and _J is not None and TR['J_prev'] - TR['Jp_prev'] > 1e-9:
        rho = (TR['J_prev'] - _J) / (TR['J_prev'] - TR['Jp_prev'])
    score.update(cap_used=CAP[0], rho_last_step=rho, J_predicted_next=_Jp)
    if a.trust and rho is not None:
        CAP[0] = min(0.2, CAP[0] * 2) if rho > 0.75 else max(0.01, CAP[0] * 0.5) if rho < 0.25 else CAP[0]
    TR['J_prev'], TR['Jp_prev'] = _J, _Jp
    for b in buf:
        b['age'] += 1
    buf += [dict(b, age=0) for b in targets]
    pol, loss = refit(pol, buf) if buf else (pol, None)
    emit(dict(practice_J=float(np.mean(Js)) if Js else None, n_seg_used=len(targets), loss=loss, **score))
    pickle.dump(dict(norm=norm_p, pol=pol), open(os.path.join(a.out, f'policy_it{it}.pkl'), 'wb'))
emit(dict(done=True))
