"""DistILC stage for the GOAL-CONDITIONED Go1 walker on HARDWARE (2026-12-13). The math is scripts/stage_goalwalk.py's (the sim arms,
quad_hyp_jobs_1207.sh): progress rows vs the base network's walk on the NOMINAL sim robot, SRB G from the measured walk with the
NOMINAL model (measured saturation, load stance, --max-lag), the CONSTRAINED step (--box 1: GN step solved inside |a| <= 1,
ilc_go1lla/boxgn.py), rms cap, targets pi(o) + du, refit of the ONE network (anchor 0), rollback rule. The practice walks are the
robot's: each iteration is a COURSE (user 12-13: a fall -> the operator resets it -> it walks to the SAME goal; else on to the next goal)
flown with ~/go1_walk/hw/walker_node_course.py.

  --backend files   iteration k: OUT/it<k>/policy.npz + course.json (--practice goals, chained, --dist m apart, inside --bounds);
                    --remote USER@HOST:DIR mirrors it<k>/ there; the operator runs
                        python3 walker_node_course.py course DIR/it<k> --policy DIR/it<k>/policy.npz --course DIR/it<k>/course.json
                    and presses c; the driver waits for it<k>/course_summary.json, pulls it<k>/walks/, steps, refits, writes it<k+1>/.
                    OUT/ABORT (or REMOTE/ABORT) stops it.
  --backend replay  one GN step + refit from existing walk logs (--replay-dir, *.npz): the pipeline check on real / CPU-sim logs.
Every walk is used (retries after falls included). A walk aborted for stale mocap is dropped; a fall / leaving the area truncates its
rows FALL_MARGIN steps before (as the sim). Only the network's part of a walk is used (until the hand-over to the stand controller).

    ~/venvs/pg0/bin/python hw/stage_goalwalk_hw.py --params runs/goalwalk/A3ck/s00026214400/params.pkl --backend files \
        --bounds -2.19 0.69 -1.65 1.15 --out runs/hw/qstage_ck026_foam --remote nsh1609@172.26.79.206:/home/nsh1609/go1_walk/qstage_ck026_foam
"""
import argparse, glob, json, math, os, pickle, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, os.path.join(HERE, '..', 'scripts')); sys.path.insert(0, HERE)
from ilc_go1lla import srb as S, goalstage as GS, boxgn as BG   # noqa: E402
import jax                                               # noqa: E402
import jax.numpy as jnp                                  # noqa: E402
import optax                                             # noqa: E402
import walker_core_m1121 as C                            # noqa: E402  (the robot's constants: KD, DT)
from export_policy import to_npz, check                  # noqa: E402

FALL_MARGIN = 10
POST_S = 2.0                                             # walker_core_goal.POST_S: the network stands this long after arrival
ap = argparse.ArgumentParser()
ap.add_argument('--params', required=True)
ap.add_argument('--variant', default='vel2')
ap.add_argument('--backend', required=True, choices=('files', 'replay'))
ap.add_argument('--remote', default='')
ap.add_argument('--replay-dir', default='')
ap.add_argument('--poll', type=float, default=3.0)
ap.add_argument('--rows', default='task', choices=['time', 'progress', 'goal', 'task'])   # 12-13 user: task = the training reward's goal/stability terms
ap.add_argument('--iters', type=int, default=5, help='5 x 8 = 40 practice walks (the hardware budget, user 12-06)')
ap.add_argument('--practice', type=int, default=8, help='course goals per iteration (retries after falls add walks)')
ap.add_argument('--dist', type=float, default=1.0)
ap.add_argument('--bounds', type=float, nargs=4, required=True, help='x_lo x_hi y_lo y_hi of the area (trunk, mocap world)')
ap.add_argument('--margin', type=float, default=0.4)
ap.add_argument('--beta', type=float, default=0.5)
ap.add_argument('--delta', type=float, default=0.05)
ap.add_argument('--cap', type=float, default=0.03)
ap.add_argument('--max-lag', type=int, default=25)
ap.add_argument('--window', type=int, default=10)
ap.add_argument('--anchor-w', type=float, default=0.0)
ap.add_argument('--age-decay', type=float, default=0.5)
ap.add_argument('--fit-steps', type=int, default=800)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--rollback', type=float, default=1e9)
ap.add_argument('--box', type=float, default=1.0, help='constrained step (user 12-13); 0 = solve-then-clip')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
log = open(os.path.join(a.out, 'progress.jsonl'), 'a')
json.dump(vars(a), open(os.path.join(a.out, 'args.json'), 'w'), indent=1)
T0 = time.time()


def emit(d):
    d = dict(d, wall_s=round(time.time() - T0, 1))
    log.write(json.dumps(d) + '\n'); log.flush(); print(json.dumps(d), flush=True)


nom = GS.GoalSimWalker(a.params, a.variant)             # NOMINAL model: G, references, anchors
KIN = S.LegKin(nom.env.mj_model)
W, NR = a.window, GS.NRS[a.rows]
norm_p, pol0 = nom.params[0], nom.params[1]
net = nom.net
_REF = {}


def ref_for(g):
    key = tuple(np.round(g, 5))
    if key not in _REF:
        _REF[key] = GS.reference(nom.rollout(g, GS.walk_steps(g, W)))
    return _REF[key]


def set_policy(pol):
    nom.params = (norm_p, pol) + tuple(nom.params[2:])
    nom._roll = jax.jit(nom._rollout, static_argnames=('n',))


# ---------------------------------------------------------------- walk logs -> the simulated rollout's fields (as hw/stage_goal_hw.py)
def log_to_out(z):
    meta = json.loads(str(z['meta']))
    qd, tau_now = z['qd'], z['tau_now']
    tau_act = tau_now + (C.KD * qd if meta.get('tau_includes_kd', True) else 0.0)
    tau = np.concatenate([tau_act[1:], tau_act[-1:]])
    out = dict(p=z['p'], quat=z['quat'], qj=z['qj'], v=z['v'], qd=qd, cmd=z['cmd'], a=z['a'], contact=z['contact'],
               obs_state=z['obs_state'], tau=tau, q_after=z['q_after'])
    return {k: np.asarray(v, np.float32) for k, v in out.items()}, meta


def walk_data(path):
    """-> dict(g, out, kf, n_use, status) or None (stale mocap / too short)."""
    z = np.load(path, allow_pickle=True)
    out, meta = log_to_out(z)
    g = np.asarray(z['goal'], np.float32)[:2]
    ab = meta.get('abort')
    if ab and ab['reason'].startswith('mocap stale'):
        return dict(path=path, status='dropped (mocap stale)')
    n_log = len(out['p'])
    t_sw = (meta['arrived']['t'] + POST_S) if 'arrived' in meta else float(meta.get('t_max', CG_T_MAX(g)))
    n_net = min(n_log, int(round(t_sw / C.DT)), GS.walk_steps(g, W))      # the network's part (then the stand controller)
    kf = S.fall_index_feet(out, KIN)
    if ab:
        kf = ab['step'] if kf is None else min(kf, ab['step'])
    n_use = n_net if kf is None else min(n_net, ((kf - (0 if a.rows == 'task' else FALL_MARGIN) - 1) // W) * W + 1)
    n_use = ((n_use - 1) // W) * W + 1
    status = 'arrived' if 'arrived' in meta else ('abort: ' + ab['reason'] if ab else 'short')
    if n_use < 2 * W + 1:
        return dict(path=path, status=status + ' (too short to use)')
    return dict(path=path, g=g, out=out, kf=kf, n_use=n_use, status=status)


def CG_T_MAX(g):
    return float(np.linalg.norm(g)) / 0.8 + 4.0                         # walker_core_goal.t_max


def objective(e, kf, n):
    J = float(np.mean(e ** 2))
    if kf is not None:
        J += 100.0 * (1.0 - kf / n)
    return J


# ---------------------------------------------------------------- refit (stage_goalwalk.py, unchanged)
rng_a = np.random.default_rng(1)
anc_obs, anc_act = [], []
for b in rng_a.uniform(-180, 180, 6):
    g = np.array([a.dist * np.cos(np.radians(b)), a.dist * np.sin(np.radians(b))], np.float32)
    o = nom.rollout(g, GS.walk_steps(g, W)); anc_obs.append(o['obs_state']); anc_act.append(o['a'])
anc_obs, anc_act = np.concatenate(anc_obs), np.concatenate(anc_act)


def pi(pol, obs):
    logits = net.policy_network.apply(norm_p, pol, {'state': obs})
    return jnp.tanh(jnp.split(logits, 2, axis=-1)[0])


@jax.jit
def fit_loss(pol, obs, tgt, wts, aobs, aact):
    lt = jnp.sum(wts[:, None] * (pi(pol, obs) - tgt) ** 2) / jnp.sum(wts)
    la = jnp.mean((pi(pol, aobs) - aact) ** 2)
    return lt + a.anchor_w * la


def refit(pol, buf):
    obs = jnp.asarray(np.concatenate([b['obs'] for b in buf]))
    tgt = jnp.asarray(np.concatenate([b['tgt'] for b in buf]))
    wts = jnp.asarray(np.concatenate([np.full(len(b['obs']), a.age_decay ** b['age']) for b in buf]), jnp.float32)
    opt = optax.adam(a.lr)
    st = opt.init(pol)
    gfn = jax.jit(jax.value_and_grad(fit_loss))
    key = np.random.default_rng(a.seed)
    for i in range(a.fit_steps):
        ia = key.integers(0, len(anc_obs), 4096)
        l, gr = gfn(pol, obs, tgt, wts, jnp.asarray(anc_obs[ia]), jnp.asarray(anc_act[ia]))
        up, st = opt.update(gr, st, pol)
        pol = optax.apply_updates(pol, up)
    return pol, float(l)


def gn_targets(walks, cap):
    targets, Js, box_stats, notes = [], [], [], []
    for w in walks:
        if 'out' not in w:
            notes.append(dict(file=os.path.basename(w['path']), status=w['status'])); continue
        g, out, kf, n_use = w['g'], w['out'], w['kf'], w['n_use']
        cut = {k: v[:n_use] for k, v in out.items()}
        e = S.measured_rows(cut, g, W=W, row_fn=GS.row_fn_for(a.rows, g, ref_for(g)), nr=NR)
        Js.append(objective(np.asarray(e), kf, GS.walk_steps(g, W)))     # as the sim: the fall term over the PLANNED walk length
        rows, G = S.make_G(nom, cut, g, W=W, cmd_fn=GS.cmd_fn_for(g), row_fn=GS.row_fn_for(a.rows, g, ref_for(g)), nr=NR)
        G = np.array(G)
        if a.max_lag > 0:
            nr = G.shape[0] // NR
            Gr = G.reshape(nr, NR, n_use, 12)
            for j in range(nr):
                Gr[j, :, :max(0, (j + 1) * W - a.max_lag)] = 0.0
            G = Gr.reshape(G.shape)
        N = G.T @ G
        lam = a.delta * np.trace(N) / N.shape[0]
        if a.box > 0:
            dstar, binfo = BG.box_gn(G.astype(np.float64), np.asarray(rows, np.float64), lam, cut['a'], b=a.box, N=N.astype(np.float64))
            du = a.beta * dstar; box_stats.append((binfo['kkt'], binfo['at_bound']))
        else:
            du = -a.beta * np.linalg.solve(N + lam * np.eye(N.shape[0]), G.T @ rows)
        r = float(np.sqrt(np.mean(du ** 2)))
        if r > cap:
            du *= cap / r
        du = du.reshape(n_use, 12)
        targets.append(dict(obs=cut['obs_state'], tgt=np.clip(cut['a'] + du, -1, 1)))
        notes.append(dict(file=os.path.basename(w['path']), status=w['status'], n_use=n_use, fell=kf is not None,
                          rms_rows=round(float(np.sqrt(np.mean(np.asarray(rows) ** 2))), 3), step_rms=round(min(r, cap), 4),
                          G_max=float(np.abs(G).max())))
    return targets, Js, box_stats, notes


# ---------------------------------------------------------------- backends
def rsync(src, dst):
    r = subprocess.run(['rsync', '-a', '-e', 'ssh -o BatchMode=yes -o ConnectTimeout=10', src, dst], capture_output=True, text=True)
    if r.returncode:
        print(f'!!! rsync {src} -> {dst}: {r.stderr.strip()[:200]}', flush=True)
    return r.returncode == 0


def aborted():
    if os.path.exists(os.path.join(a.out, 'ABORT')):
        return True
    if a.remote:
        host, d = a.remote.split(':', 1)
        return subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', host, f'test -e {d}/ABORT'],
                              capture_output=True).returncode == 0
    return False


def make_course(k):
    lo_x, hi_x, lo_y, hi_y = a.bounds
    rng = np.random.default_rng(1000 * a.seed + k)
    p = np.array([(lo_x + hi_x) / 2, (lo_y + hi_y) / 2]); goals = []
    for _ in range(a.practice):
        for _ in range(10000):
            th = rng.uniform(-math.pi, math.pi); gw = p + a.dist * np.array([math.cos(th), math.sin(th)])
            if lo_x + a.margin <= gw[0] <= hi_x - a.margin and lo_y + a.margin <= gw[1] <= hi_y - a.margin:
                break
        goals.append([round(float(gw[0]), 3), round(float(gw[1]), 3)]); p = gw
    return dict(name=f'practice_it{k}', bounds=a.bounds, margin=a.margin, hop=[a.dist], seed=1000 * a.seed + k,
                start=[round(float((lo_x + hi_x) / 2), 3), round(float((lo_y + hi_y) / 2), 3), 0.0], goals=goals)


def fly_files(k, pol):
    it = os.path.join(a.out, f'it{k}'); wd = os.path.join(it, 'walks'); os.makedirs(wd, exist_ok=True)
    to_npz(norm_p, pol, os.path.join(it, 'policy.npz'))
    err = check(norm_p, pol, os.path.join(it, 'policy.npz'), net)
    if err > 1e-4:
        raise SystemExit(f'!!! exported policy differs from JAX by {err:.1e}')
    json.dump(make_course(k), open(os.path.join(it, 'course.json'), 'w'), indent=1)
    if a.remote:
        host, d = a.remote.split(':', 1)
        subprocess.run(['ssh', '-o', 'BatchMode=yes', host, f'mkdir -p {d}/it{k}/walks'], check=False)
        rsync(it + '/', f'{a.remote}/it{k}/')
        rd = f'{d}/it{k}'
    else:
        rd = it
    print(f'\n>>> iteration {k}: policy + course written (export check {err:.1e}). On the workstation:\n'
          f'    python3 walker_node_course.py course {rd} --policy {rd}/policy.npz --course {rd}/course.json --mocap-body-yaw-deg <fit>\n'
          f'    (s, then c). Waiting for {rd}/course_summary.json', flush=True)
    summ = os.path.join(it, 'course_summary.json')
    while not os.path.exists(summ):
        if aborted():
            emit(dict(aborted=True, iter=k)); sys.exit(1)
        time.sleep(a.poll)
        if a.remote:
            rsync(f'{a.remote}/it{k}/', it + '/')
    time.sleep(1.0)
    if a.remote:
        rsync(f'{a.remote}/it{k}/', it + '/')
    return [walk_data(f) for f in sorted(glob.glob(os.path.join(wd, 'walk_*.npz')))], json.load(open(summ))['summary']


# ---------------------------------------------------------------- the stage
pol, cap, buf = pol0, a.cap, []
best = dict(J=np.inf, pol=pol0)
iters = 1 if a.backend == 'replay' else a.iters
for k in range(iters):
    if a.backend == 'replay':
        walks = [walk_data(f) for f in sorted(glob.glob(os.path.join(a.replay_dir, '**', '*.npz'), recursive=True)) if 'VOID' not in f]
        csum = None
    else:
        walks, csum = fly_files(k, pol)
    targets, Js, box_stats, notes = gn_targets(walks, cap)
    J = float(np.mean(Js)) if Js else float('nan')
    rolled = False
    if np.isfinite(best['J']) and J > a.rollback * best['J']:
        pol, cap, rolled = best['pol'], cap * 0.7, True
        buf = [b for b in buf if b['age'] > 0]
    else:
        if J < best['J']:
            best = dict(J=J, pol=pol)
        for b in buf:
            b['age'] += 1
        buf += [dict(b, age=0) for b in targets]
        pol, loss = refit(pol, buf) if buf else (pol, None)
    pickle.dump(dict(norm=norm_p, pol=pol), open(os.path.join(a.out, f'policy_it{k}.pkl'), 'wb'))
    emit(dict(it=k, course=csum, practice_J=J, n_walks=len(walks), n_used=len(targets), rolled_back=rolled, cap=cap,
              box=dict(kkt_max=max(x for x, _ in box_stats), at_bound=float(np.mean([f for _, f in box_stats]))) if box_stats else None,
              walks=notes))
fin = os.path.join(a.out, 'policy_final.npz')
to_npz(norm_p, pol, fin)
err = check(norm_p, pol, fin, net)
if a.remote and a.backend == 'files':
    rsync(fin, f'{a.remote}/policy_final.npz')
emit(dict(done=True, final=fin, export_check=err, remote=(a.remote + '/policy_final.npz') if a.remote else None))
print(f'\n>>> DONE. Final course on the workstation: walker_node_course.py course <DIR>_final --policy <REMOTE DIR>/policy_final.npz '
      f'--course <the zero-shot course file>', flush=True)
