"""(2026-12-13) CONTINUOUS DistILC stage for the goal walker on HARDWARE (user 12-13: "just about continuous walking-to-goal behavior
... just like as in drone soccer"). Copy of hw/stage_goalwalk_hw.py with the practice flown CONTINUOUSLY (walker_node_cont.py cont: the
goals back to back, next goal on reach, fall -> reset -> same goal), as the sim stage stages/stage_continuous.py:
  every goal SEGMENT of a walk log (from the step its goal was given to the step it was reached / missed / the fall) is one trial:
  task rows vs THAT goal, nominal-SRB G from the measured segment, constrained GN step (--box 1), cap, refit of the one network.
  --backend files   iteration k: OUT/it<k>/policy.npz + course.json (--practice goals, each --hop m from the last, inside --bounds);
                    mirrored to --remote; the operator runs
                        python3 walker_node_cont.py cont DIR/it<k> --policy DIR/it<k>/policy.npz --course DIR/it<k>/course.json
                    and presses c; the driver waits for it<k>/course_summary.json, pulls it<k>/walks/, steps, refits, writes it<k+1>/.
  --backend replay  one step + refit from continuous walk logs (--replay-dir): the pipeline check.
(2026-12-18) One file from stage_goalwalk_cont_hw.py and stage_goalwalk_fb_hw.py .. fb4_hw.py (options off by default). The old cont_hw =
--model srb, but it never gave the model the policy that flew (set_policy, fixed 12-15): its second and later iterations differ.
"""
import argparse, glob, json, math, os, pickle, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, HERE)
from ilc_go1lla import srb as S, goalstage as GS, boxgn as BG   # noqa: E402
from ilc_go1lla import fullbody as FB   # noqa: E402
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
ap.add_argument('--rows', default='task', choices=['task'])   # 12-13 user: task = the training reward's goal/stability terms
ap.add_argument('--iters', type=int, default=5, help='5 x 8 = 40 practice walks (the hardware budget, user 12-06)')
ap.add_argument('--practice', type=int, default=8, help='course goals per iteration (retries after falls add walks)')
ap.add_argument('--hop', type=float, nargs=2, default=[1.0, 1.5])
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
ap.add_argument('--init-pol', default='', help='(12-14) start from this policy pickle (dict norm, pol) instead of --params')
ap.add_argument('--kernel', type=int, default=0, help='(12-14) 1: tracking rows weighted by the training exp kernel (IRLS)')
ap.add_argument('--fall-rows', type=int, default=0, help='(12-14) 1: as stages/stage_continuous.py --fall-rows (fall trials keep all '
                'data, windows end at the fall, actions up to --max-lag before the switch, fall window x the discount horizon)')
ap.add_argument('--model', default='fb', choices=['fb', 'srb'], help='(12-15) fb: G from the NOMINAL full-body MuJoCo model linearized '
                'along the measured walk (ilc_go1lla/fullbody.py), trunk height fixed to the model floor (fullbody.height_fix)')
ap.add_argument('--soft', type=float, nargs=2, default=None, help='(12-15) fb G only: contact solref time constant (s), margin (m)')
ap.add_argument('--fall-stab', type=int, default=0, help='(12-15, user: model falls through tilt / roll) 1: the fall weight '
                'multiplies only the STABILITY rows (orientation, vz, roll/pitch rate = rows 3-7) of the fall window, not the tracking rows')
ap.add_argument('--fixed-course', default='', help='(12-15) practise this course every iteration (classic ILC repetition; sim test 3)')
ap.add_argument('--hinge', type=float, default=0.0, help='(12-15) as stages/stage_continuous.py --hinge: termination-as-cost row on EVERY walk')
ap.add_argument('--cross', type=int, default=0, help='(12-15b) as stages/stage_continuous.py --cross')
ap.add_argument('--full-reward', type=int, default=0, help='(12-15e) as stages/stage_continuous.py --full-reward')
ap.add_argument('--tilt-stop', type=float, default=0.0, help='(12-15) with --fall-rows: a fall trial ends where the body tilt first passes '
                'this many degrees after the goal switch (as stages/stage_continuous.py); 0 = at the fall')
ap.add_argument('--out', required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
log = open(os.path.join(a.out, 'progress.jsonl'), 'a')
json.dump(vars(a), open(os.path.join(a.out, 'args.json'), 'w'), indent=1)
T0 = time.time()


def emit(d):
    d = dict(d, wall_s=round(time.time() - T0, 1))
    log.write(json.dumps(d) + '\n'); log.flush(); print(json.dumps(d), flush=True)


GS.TASK_KERNEL = bool(a.kernel); GS.TASK_SLOW_D = GS.GW.default_config(a.variant).get('slow_d', GS.GW.SLOW_D); GS.TASK_VMAX = GS.GW.default_config(a.variant).get('vmax', GS.GW.VMAX)   # (12-13) task rows follow the trained variant
nom = GS.GoalSimWalker(a.params, a.variant)             # NOMINAL model: G, references, anchors
KIN = S.LegKin(nom.env.mj_model)
W, NR = a.window, GS.NRS[a.rows] + (1 if a.hinge > 0 else 0)
_W_H = float(np.sqrt(5.0) * np.sqrt((1.0 / (1.0 - 0.97)) / W)); _S_H = float(np.sin(np.radians(a.hinge))) if a.hinge > 0 else 0.0


def hinge_row_fn(goal):
    f0 = GS.task_row_fn(goal)

    def f(p, R, v, w, t):
        tv = jnp.sqrt(R[0, 2] ** 2 + R[1, 2] ** 2 + 1e-12)          # sin(tilt)
        return jnp.concatenate([f0(p, R, v, w, t), jnp.array([_W_H * jnp.maximum(0.0, tv - _S_H)])])
    f.needs_vel = True
    return f


ROW_FN_FOR = hinge_row_fn if a.hinge > 0 else GS.task_row_fn
if a.full_reward:
    NR += FB.N_EXTRA
norm_p, pol0 = nom.params[0], nom.params[1]
if a.init_pol:
    pol0 = pickle.load(open(a.init_pol, 'rb'))['pol']
net = nom.net
_REF = {}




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
    """A continuous walk log -> its goal segments [dict(path, g, out, n_use, status, fell)] (or one note if unusable)."""
    z = np.load(path, allow_pickle=True)
    out, meta = log_to_out(z)
    ab = meta.get('abort')
    if ab and ab['reason'].startswith('mocap stale'):
        return [dict(path=path, status='dropped (mocap stale)')]
    goals = [np.asarray(g, np.float32) for g in meta['goals']]                    # walk frame
    kf = S.fall_index_feet(out, KIN)
    if ab:
        kf = ab['step'] if kf is None else min(kf, ab['step'])
    segs, s0 = [], 0
    for e in meta.get('events', []):
        e1 = e['step'] + 1
        if kf is not None and e1 > kf:
            break
        segs.append((s0, e1, goals[e['gi']], e['result'], False)); s0 = e1
    if kf is not None:
        gi = len(segs)
        if gi < len(goals):
            segs.append((s0, kf, goals[gi], 'abort: ' + ab['reason'] if ab else 'fell', True))
    res = []
    for i_s, (s_, e_, g, st, fell) in enumerate(segs):
        if a.fall_rows and fell:
            if a.tilt_stop > 0:                                    # (12-15) end the trial at the last predictable window
                q_ = out['quat'][s_:e_ + 1]
                tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q_[:, 1] ** 2 + q_[:, 2] ** 2), -1, 1)))
                over = np.where(tilt > a.tilt_stop)[0]
                if len(over):
                    e_ = min(e_, s_ + max(int(over[0]), W))
            s_ext = max(0, s_ - a.max_lag)                         # (fall rows) actions before the switch can cause the fall
            nW = (e_ - s_ext - 1) // W
            if nW < 1:
                res.append(dict(path=path, status=st + ' (too short to use)')); continue
            s2 = e_ - nW * W - 1                                   # windows end at the fall step
            mb = sum(1 for j in range(nW) if s2 + (j + 1) * W < s_)
            res.append(dict(path=path, g=g, out={k: v[s2:] for k, v in out.items()}, n_use=nW * W + 1, status=st, fell=fell, seg=(s2, e_),
                            a_prev=out['a'][s2 - 1] if s2 > 0 else None,
                            mask_before=mb, fall_w=float(np.sqrt(1.0 + (1.0 / (1.0 - 0.97)) / W))))
            continue
        n_keep, g_next, e_sw = None, None, e_
        if a.cross > 0 and not fell and i_s + 1 < len(segs) and segs[i_s + 1][0] == e_:   # (cross) continue into the next goal
            g_next = segs[i_s + 1][2]; e_ = min(e_ + a.cross, segs[i_s + 1][1], len(out['p']) - 1)
        n_use = ((e_ - s_ - 1) // W) * W + 1
        if n_use < 2 * W + 1:
            res.append(dict(path=path, status=st + ' (too short to use)')); continue
        if g_next is not None:
            n_keep = min(n_use, e_sw - s_)
        res.append(dict(path=path, g=g, out={k: v[s_:] for k, v in out.items()}, n_use=n_use, status=st, fell=fell, seg=(s_, e_),
                        a_prev=out['a'][s_ - 1] if s_ > 0 else None, n_keep=n_keep, g_next=g_next))
    return res


def objective(e, kf, n):
    J = float(np.mean(e ** 2))
    if kf is not None:
        J += 100.0 * (1.0 - kf / n)
    return J


# ---------------------------------------------------------------- refit (stage_goalwalk.py, unchanged)
rng_a = np.random.default_rng(1)
anc_obs, anc_act = [], []
for b in rng_a.uniform(-180, 180, 6):
    g = np.array([np.cos(np.radians(b)), np.sin(np.radians(b))], np.float32)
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


BUCKET = 100


def fk_contact(qpos, th=0.025):
    import mujoco
    m = nom.env.mj_model; d = mujoco.MjData(m); fs = np.asarray(nom.env._feet_site_id); c = np.zeros((len(qpos), 4), np.float32)
    for k in range(len(qpos)):
        d.qpos[:] = qpos[k]; mujoco.mj_kinematics(m, d); c[k] = d.site_xpos[fs, 2] < th
    return c


def gn_targets(walks, cap):
    """walks: segments. Each padded to a BUCKET-step length (one make_G compile per bucket); padded rows / G zeroed (sim: same)."""
    targets, Js, box_stats, notes = [], [], [], []
    for w in walks:
        if 'out' not in w:
            notes.append(dict(file=os.path.basename(w['path']), status=w['status'])); continue
        g, out, n_use = w['g'], w['out'], w['n_use']
        Lb = int(np.ceil((n_use - 1) / BUCKET) * BUCKET) + 1
        idx = np.minimum(np.arange(Lb), len(out['p']) - 1)
        cut = {k: v[idx] for k, v in out.items()}
        if a.model == 'fb':
            meas = dict(qpos=np.concatenate([cut['p'], cut['quat'], cut['qj']], 1), qvel=np.concatenate([cut['v'], cut['qd']], 1),
                        a=cut['a'], obs_state=cut['obs_state'], contact=np.asarray(cut['contact'], np.float32))
            meas, dz = FB.height_fix(meas, nom.env.mj_model, nom.env._feet_site_id)
            if a.full_reward:                                      # hw contact flags read ~always 1 -> contact = foot site < 25 mm
                meas['contact'] = fk_contact(meas['qpos'])         # after height_fix (89 % agreement with nominal-sim contact flags)
            g_arg = g
            if w.get('n_keep') is not None:
                g_arg = np.repeat(np.asarray(g, np.float32)[None], Lb, 0); g_arg[w['n_keep']:] = np.asarray(w['g_next'], np.float32)
            rows, G = FB.make_G_fb(nom, meas, g_arg, W=W, row_fn_for=ROW_FN_FOR, nr=NR, full=bool(a.full_reward), last_a0=w.get('a_prev'),
                                   soft=tuple(a.soft) if a.soft else None)
            if not np.all(np.isfinite(G)):
                G = np.nan_to_num(G, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            rows, G = S.make_G(nom, cut, g, W=W, cmd_fn=GS.cmd_fn_for(g), row_fn=GS.row_fn_for(a.rows, g), nr=NR)
        G = np.array(G); rows = np.array(rows)
        if w.get('n_keep') is not None:                            # (cross) actions after the switch stay as flown
            G = G.reshape(G.shape[0], Lb, 12); G[:, w['n_keep']:, :] = 0.0; G = G.reshape(G.shape[0], Lb * 12)
        nw = (n_use - 1) // W
        rows[nw * NR:] = 0.0; G[nw * NR:] = 0.0
        if w.get('mask_before'):                                   # (fall rows) windows before the goal switch: no rows
            rows[:w['mask_before'] * NR] = 0.0; G[:w['mask_before'] * NR] = 0.0
        if w.get('fall_w', 1.0) != 1.0:                            # (fall rows) the fall window counts for the discount horizon
            sl = slice((nw - 1) * NR + (3 if a.fall_stab else 0), nw * NR)
            rows[sl] *= w['fall_w']; G[sl] *= w['fall_w']
        Js.append(float(np.mean(rows[:nw * NR] ** 2)))
        if a.max_lag > 0:
            nr = G.shape[0] // NR
            Gr = G.reshape(nr, NR, Lb, 12)
            for j in range(nr):
                Gr[j, :, :max(0, (j + 1) * W - a.max_lag)] = 0.0
            G = Gr.reshape(G.shape)
        N = G.T @ G
        lam = a.delta * np.trace(N) / (n_use * 12)
        if a.box > 0:
            dstar, binfo = BG.box_gn(G.astype(np.float64), rows.astype(np.float64), lam, cut['a'], b=a.box, N=N.astype(np.float64))
            du = a.beta * dstar; box_stats.append((binfo['kkt'], binfo['at_bound']))
        else:
            du = -a.beta * np.linalg.solve(N + lam * np.eye(N.shape[0]), G.T @ rows)
        du = du.reshape(Lb, 12)[:n_use]
        r = float(np.sqrt(np.mean(du ** 2)))
        if r > cap:
            du *= cap / r
        nk = w['n_keep'] if w.get('n_keep') is not None else n_use
        targets.append(dict(obs=cut['obs_state'][:nk], tgt=np.clip(cut['a'][:nk] + du[:nk], -1, 1)))
        notes.append(dict(file=os.path.basename(w['path']), seg=list(w['seg']), status=w['status'], n_use=n_use, fell=w['fell'],
                          rms_rows=round(float(np.sqrt(np.mean(rows[:nw * NR] ** 2))), 3), step_rms=round(min(r, cap), 4)))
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
            th = rng.uniform(-math.pi, math.pi); gw = p + rng.uniform(*a.hop) * np.array([math.cos(th), math.sin(th)])
            if lo_x + a.margin <= gw[0] <= hi_x - a.margin and lo_y + a.margin <= gw[1] <= hi_y - a.margin:
                break
        goals.append([round(float(gw[0]), 3), round(float(gw[1]), 3)]); p = gw
    return dict(name=f'practice_it{k}', bounds=a.bounds, margin=a.margin, hop=list(a.hop), seed=1000 * a.seed + k,
                start=[round(float((lo_x + hi_x) / 2), 3), round(float((lo_y + hi_y) / 2), 3), 0.0], goals=goals)


def fly_files(k, pol):
    it = os.path.join(a.out, f'it{k}'); wd = os.path.join(it, 'walks'); os.makedirs(wd, exist_ok=True)
    to_npz(norm_p, pol, os.path.join(it, 'policy.npz'))
    err = check(norm_p, pol, os.path.join(it, 'policy.npz'), net)
    if err > 1e-4:
        raise SystemExit(f'!!! exported policy differs from JAX by {err:.1e}')
    json.dump(json.load(open(a.fixed_course)) if a.fixed_course else make_course(k), open(os.path.join(it, 'course.json'), 'w'), indent=1)
    if a.remote:
        host, d = a.remote.split(':', 1)
        subprocess.run(['ssh', '-o', 'BatchMode=yes', host, f'mkdir -p {d}/it{k}/walks'], check=False)
        rsync(it + '/', f'{a.remote}/it{k}/')
        rd = f'{d}/it{k}'
    else:
        rd = it
    print(f'\n>>> iteration {k}: policy + course written (export check {err:.1e}). On the workstation:\n'
          f'    python3 walker_node_cont.py cont {rd} --policy {rd}/policy.npz --course {rd}/course.json --mocap-body-yaw-deg <fit>\n'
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
    return [sg for f in sorted(glob.glob(os.path.join(wd, 'walk_*.npz'))) for sg in walk_data(f)], json.load(open(summ))['summary']


# ---------------------------------------------------------------- the stage
pol, cap, buf = pol0, a.cap, []
best = dict(J=np.inf, pol=pol0)
iters = 1 if a.backend == 'replay' else a.iters
for k in range(iters):
    if a.backend == 'replay':
        walks = [sg for f in sorted(glob.glob(os.path.join(a.replay_dir, '**', '*.npz'), recursive=True)) if 'VOID' not in f for sg in walk_data(f)]
        csum = None
    else:
        walks, csum = fly_files(k, pol)
    set_policy(pol)                                                # (12-15 fix) the model's policy = the policy that flew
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
print(f'\n>>> DONE. Final continuous course on the workstation: walker_node_cont.py cont <DIR>_final --policy <REMOTE DIR>/policy_final.npz '
      f'--course <the zero-shot course file>', flush=True)
