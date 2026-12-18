"""diag_stage_links_1213.py (2026-12-13; user: "investigate why ... our stage should be helping, especially in the constrained case"):
which link of ONE stage iteration breaks for the cheap-DR walker (ck026) on the fitted foam (foamE:0.1,0.05,2.0), where the 40-walk
constrained-step stage ADDS falls (course: 4 -> 17/12/7/12). Exactly stage_goalwalk.py's first iteration (progress rows, nominal-model G,
--box 1 constrained step, beta 0.5, delta 0.05, max_lag 25, cap 0.03, fall-truncated rows, refit 800 Adam steps lr 1e-4), on --n
practice goals at 1 m, then:
  L1 STEP      each walk re-flown with its own du added open loop (same goal, same start): falls, J, predicted vs realized row change
  L2 REFIT     refit on all walks' targets (anchor --anchor-w): how well the network reproduces the targets on the visited states
               (rms(pi'(o) - tgt) vs rms(du); cos(pi'(o) - a, du)); then the refitted network flies the SAME goals (closed loop): falls, J
  L3 TRANSFER  the refitted network on --held held-out bearings vs zero-shot: falls, arrivals, progress error
Inspect-only.  python scripts/diag_stage_links_1213.py --params P --case C --n 16 --anchor-w 0 --out results/diag_links_1213/a0.json
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ilc_go1lla import srb as S, goalstage as GS, goalwalk as GW, boxgn as BG   # noqa: E402
import jax, jax.numpy as jnp, optax                                            # noqa: E402
from zeroshot_cases import parse_case                                          # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--params', required=True); ap.add_argument('--case', required=True)
ap.add_argument('--n', type=int, default=16); ap.add_argument('--held', type=int, default=48)
ap.add_argument('--anchor-w', type=float, default=0.0); ap.add_argument('--box', type=float, default=1.0)
ap.add_argument('--cap', type=float, default=0.03); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--fall-rows', type=int, default=0, help='(as stage_goalwalk_tilt.py, user-approved 12-08) keep a fallen walk\'s rows up to the fall')
ap.add_argument('--tilt-w', type=float, default=1.0); ap.add_argument('--tilt-clip', type=float, default=0.6)
ap.add_argument('--ref-speed', type=float, default=1.0, help='GN rows: the nominal reference replayed this much faster (speed)')
ap.add_argument('--rows', default='progress', choices=['progress', 'task'])
ap.add_argument('--out', required=True)
a = ap.parse_args()
W, BETA, DELTA, LAG, FALL_MARGIN, FIT, LR = 10, 0.5, 0.05, 25, 10, 800, 1e-4
real = GS.GoalSimWalker(a.params, 'vel2', **parse_case(a.case)); nom = GS.GoalSimWalker(a.params, 'vel2')
KIN = S.LegKin(real.env.mj_model); NR = GS.NRS[a.rows]
norm_p, pol0 = real.params[0], real.params[1]; net = real.net
_REF = {}
_REFS = {}


def ref_fast(g):
    """stage_goalwalk_tilt.ref_for with --ref-speed (GN rows only; J / eval keep the 1.0 reference so every arm is scored alike)"""
    k = tuple(np.round(g, 5))
    if k not in _REFS:
        ref = ref_for(g)
        if a.ref_speed != 1.0:
            n0 = ref['n']; src = np.minimum(np.arange(n0) * a.ref_speed, n0 - 1); i0 = np.arange(n0)
            pp = np.stack([np.interp(src, i0, ref['p'][:, c]) for c in range(2)], 1).astype(np.float32)
            yaw = np.interp(src, i0, ref['yaw']).astype(np.float32)
            dp = np.gradient(pp, GS.DT, axis=0); sp = np.linalg.norm(dp, axis=1)
            ref = dict(p=pp, yaw=yaw, tan=(dp / np.maximum(sp, 1e-6)[:, None]).astype(np.float32), speed=sp.astype(np.float32), n=n0)
        _REFS[k] = ref
    return _REFS[k]


def gn_row_fn(g):
    """stage_goalwalk_tilt.gn_row_fn: roll / pitch rows x tilt_w, clipped at tilt_clip with --fall-rows"""
    if a.rows == 'task':
        return GS.row_fn_for('task', g)
    base = GS.row_fn_for('progress', g, ref_fast(g))
    if a.tilt_w == 1.0 and not a.fall_rows:
        return base
    lim = a.tilt_clip / S.ATT_SCALE if a.fall_rows else 1e9

    def f(p, R, t):
        r = base(p, R, t)
        return jnp.concatenate([r[:-2], a.tilt_w * jnp.clip(r[-2:], -lim, lim)])
    return f


def ref_for(g):
    k = tuple(np.round(g, 5))
    if k not in _REF:
        _REF[k] = GS.reference(nom.rollout(g, GS.walk_steps(g, W)))
    return _REF[k]


def set_policy(w, pol):
    w.params = (norm_p, pol) + tuple(w.params[2:]); w._roll = jax.jit(w._rollout, static_argnames=('n',))


def fly(g, du=None):
    n = GS.walk_steps(g, W)
    out = real.rollout(g, n, du=du)
    kf = S.fall_index_feet(out, KIN)
    e = np.asarray(S.measured_rows(out, g, W=W, row_fn=GS.row_fn_for(a.rows, g, ref_for(g)), nr=NR))
    e = e if kf is None else e[:max(1, (kf // W)) * NR]          # score up to the fall (as the stage's rows)
    J = float(np.mean(e ** 2)) + (100.0 * (1 - kf / n) if kf is not None else 0.0)
    d = np.linalg.norm(out['p'][:, :2] - g, axis=1); end = n if kf is None else kf
    arr = np.where(d[:end] < GW.ARRIVE)[0]
    return out, kf, e, J, n, (float(arr[0] * 0.02) if len(arr) and kf is None else None)


def step_for(out, kf, g, n):
    n_use = n if kf is None else min(n, ((kf - (0 if (a.fall_rows or a.rows == 'task') else FALL_MARGIN) - 1) // W) * W + 1)
    if n_use < 2 * W + 1:
        return None
    cut = {k: v[:n_use] for k, v in out.items()}
    rows, G = S.make_G(real, cut, g, W=W, cmd_fn=GS.cmd_fn_for(g), row_fn=gn_row_fn(g), nr=NR)
    G = np.array(G); nr = G.shape[0] // NR
    Gr = G.reshape(nr, NR, n_use, 12)
    for j in range(nr):
        Gr[j, :, :max(0, (j + 1) * W - LAG)] = 0.0
    G = Gr.reshape(G.shape); N = G.T @ G; lam = DELTA * np.trace(N) / N.shape[0]
    if a.box > 0:
        dstar, info = BG.box_gn(G.astype(np.float64), np.asarray(rows, np.float64), lam, cut['a'], b=a.box, N=N.astype(np.float64))
        du = BETA * dstar; at_b = float(info['at_bound'])
    else:
        du = -BETA * np.linalg.solve(N + lam * np.eye(N.shape[0]), G.T @ rows); at_b = None
    r = float(np.sqrt(np.mean(du ** 2)))
    if r > a.cap:
        du *= a.cap / r
    du = du.reshape(n_use, 12)
    pred = np.asarray(rows) + G @ du.reshape(-1)
    return dict(n_use=n_use, du=du, obs=cut['obs_state'], act=cut['a'], tgt=np.clip(cut['a'] + du, -1, 1), rows=np.asarray(rows),
                pred=pred, at_bound=at_b, step_rms=float(np.sqrt(np.mean(du ** 2))))


def pi(pol, obs):
    return jnp.tanh(jnp.split(net.policy_network.apply(norm_p, pol, {'state': obs}), 2, axis=-1)[0])


rng_a = np.random.default_rng(1); ao, aa = [], []
for b in rng_a.uniform(-180, 180, 6):
    g = np.array([np.cos(np.radians(b)), np.sin(np.radians(b))], np.float32); o = nom.rollout(g, GS.walk_steps(g, W))
    ao.append(o['obs_state']); aa.append(o['a'])
ao, aa = np.concatenate(ao), np.concatenate(aa)


@jax.jit
def fit_loss(pol, obs, tgt, aobs, aact):
    # = stage_goalwalk.fit_loss with all weights 1 (one iteration: every target has age 0)
    return jnp.sum((pi(pol, obs) - tgt) ** 2) / obs.shape[0] + a.anchor_w * jnp.mean((pi(pol, aobs) - aact) ** 2)


def refit(pol, obs, tgt):
    obs, tgt = jnp.asarray(obs), jnp.asarray(tgt); opt = optax.adam(LR); st = opt.init(pol)
    gfn = jax.jit(jax.value_and_grad(fit_loss)); key = np.random.default_rng(a.seed)
    for _ in range(FIT):
        ia = key.integers(0, len(ao), 4096)
        l, gr = gfn(pol, obs, tgt, jnp.asarray(ao[ia]), jnp.asarray(aa[ia])); up, st = opt.update(gr, st, pol)
        pol = optax.apply_updates(pol, up)
    return pol


T0 = time.time()
rng = np.random.default_rng(100 + a.seed)
goals = [np.array([np.cos(t), np.sin(t)], np.float32) for t in np.radians(rng.uniform(-180, 180, a.n))]
res = dict(args=vars(a), walks=[])
set_policy(real, pol0)
steps = []
for g in goals:
    out, kf, e, J, n, tg = fly(g)
    st = step_for(out, kf, g, n)
    w = dict(goal=g.tolist(), zs=dict(fell=kf is not None, kf=kf, J=J, t_goal=tg))
    if st is not None:
        du_full = np.zeros((n, 12), np.float32); du_full[:st['n_use']] = st['du']
        o2, kf2, e2, J2, _, tg2 = fly(g, du=du_full)
        m = min(len(e), len(e2), len(st['pred']))
        dr_pred, dr_real = (st['pred'] - st['rows'])[:m], e2[:m] - e[:m]
        cos = float(dr_pred @ dr_real / (np.linalg.norm(dr_pred) * np.linalg.norm(dr_real) + 1e-12))
        w['L1'] = dict(fell=kf2 is not None, kf=kf2, J=J2, t_goal=tg2, J_pred=float(np.mean(st['pred'] ** 2)), cos_pred_real=cos,
                       ratio_real_pred=float(np.linalg.norm(dr_real) / (np.linalg.norm(dr_pred) + 1e-12)), step_rms=st['step_rms'],
                       at_bound=st['at_bound'])
        steps.append(st)
    res['walks'].append(w); print(json.dumps(w), f'{time.time() - T0:.0f}s', flush=True)
obs = np.concatenate([s['obs'] for s in steps]); tgt = np.concatenate([s['tgt'] for s in steps])
act = np.concatenate([s['act'] for s in steps]); du = np.concatenate([s['du'] for s in steps])
pol1 = refit(pol0, obs, tgt)
a1 = np.asarray(pi(pol1, jnp.asarray(obs))); a0 = np.asarray(pi(pol0, jnp.asarray(obs)))
ch = a1 - a0
res['L2_fit'] = dict(rms_du=float(np.sqrt(np.mean(du ** 2))), rms_resid=float(np.sqrt(np.mean((a1 - tgt) ** 2))),
                     rms_change=float(np.sqrt(np.mean(ch ** 2))), cos_change_du=float((ch * du).sum() / (np.linalg.norm(ch) * np.linalg.norm(du) + 1e-12)),
                     act_vs_pi0=float(np.sqrt(np.mean((act - a0) ** 2))))
print('L2_fit', res['L2_fit'], flush=True)
set_policy(real, pol1)
res['L2_fly'] = []
for g in goals:
    out, kf, e, J, n, tg = fly(g); res['L2_fly'].append(dict(fell=kf is not None, kf=kf, J=J, t_goal=tg))
held = [np.array([np.cos(np.radians(b)), np.sin(np.radians(b))], np.float32) for b in (-180 + 360 / a.held * (np.arange(a.held) + 0.5))]
for name, pol in (('zero_shot', pol0), ('refit', pol1)):
    set_policy(real, pol); rr = []
    for g in held:
        out, kf, e, J, n, tg = fly(g); rr.append(dict(fell=kf is not None, J=J, t_goal=tg))
    res[f'L3_{name}'] = rr
summ = lambda L, k: (sum(x[k]['fell'] for x in L if k in x), float(np.mean([x[k]['J'] for x in L if k in x])), sum(k in x for x in L))
res['summary'] = dict(
    zs=summ(res['walks'], 'zs'), L1_step=summ(res['walks'], 'L1'),
    L1_cos_median=float(np.median([w['L1']['cos_pred_real'] for w in res['walks'] if 'L1' in w])),
    L1_ratio_median=float(np.median([w['L1']['ratio_real_pred'] for w in res['walks'] if 'L1' in w])),
    L2_refit_same_goals=(sum(x['fell'] for x in res['L2_fly']), float(np.mean([x['J'] for x in res['L2_fly']]))),
    L2_fit=res['L2_fit'],
    L3_falls=(sum(x['fell'] for x in res['L3_zero_shot']), sum(x['fell'] for x in res['L3_refit'])),
    L3_arrived=(sum(x['t_goal'] is not None for x in res['L3_zero_shot']), sum(x['t_goal'] is not None for x in res['L3_refit'])))
print('SUMMARY', json.dumps(res['summary']), flush=True)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(res, open(a.out, 'w'))
