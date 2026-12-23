"""(12-18, test 3) COPY of stages/stage_continuous.py (as of 12-18 18:31) + a RETENTION check after every refit: how much of the
GN step does the refit network keep?  (a) action level, on the iteration's own target states: kept = <pi_new - a, du> / |du|^2;
(b) outcome level, the iteration's FIRST continuous rollout replayed in the true sim: old network + du (what the step asked for,
policy in the loop) vs the new network vs the walk as flown. Everything else is unchanged."""
"""stage_continuous.py (2026-12-13): the DistILC stage on CONTINUOUS goal-to-goal walking (user 12-13: "just about continuous
walking-to-goal behavior ... just like as in drone soccer"). Same stage as stages/stage_goalwalk.py (rows, nominal-SRB G, damped
GN step inside the action box, cap, refit), but the practice is one continuous walk per iteration:
  - --practice random goals, each --hop m from the previous one, inside the room (margin); the next goal is given the step the
    trunk is within ARRIVE (switch on reach, --hold 0) or when the goal's budget runs out (missed);
  - fall / leaving the room: stood up where it stopped (reset inset), the walk goes on to the SAME goal (as the course);
  - every goal SEGMENT (from the step its goal was given to the step it was reached, or the fall / timeout) is one trial: its rows
    (--rows task = the training reward's goal / stability terms vs THAT goal) and G from the measured segment;
  - the robot's pose carries over from iteration to iteration (as on the robot).
    python stages/stage_continuous.py --params P --case C --room XLO XHI YLO YHI --seed 0 --out runs/cont/X
(2026-12-18) One file from stage_goalwalk_cont.py and stage_goalwalk_fb.py .. fb10.py; every option is off by default, as in those files.
  old cont            --model srb
  old fb, fb2 .. fb9  the same options (hardware pick XA = fb3: --cross 25)
  old fb10            --model srb --cp 1 --cross K (SRB model with the next goal's rows after the switch)
"""
import argparse, json, os, pickle, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ilc_go1lla import srb as S, goalstage as GS, goalwalk as GW, boxgn as BG, fullbody as FB   # noqa: E402
import jax                                                                      # noqa: E402
import jax.numpy as jnp                                                         # noqa: E402
import optax                                                                    # noqa: E402
from ilc_go1lla.zeroshot_cases import parse_case                                          # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--params', required=True)
ap.add_argument('--case', required=True)
ap.add_argument('--variant', default='vel2')
ap.add_argument('--rows', default='task', choices=['task', 'progress'])
ap.add_argument('--kernel', type=int, default=0, help='(12-14) 1: tracking rows weighted by the training exp kernel (IRLS)')
ap.add_argument('--fall-rows', type=int, default=0, help='(12-14) 1: a fall trial keeps all its data (windows end AT the fall, '
                'no minimum length, actions up to --max-lag steps before the goal switch included) and its final window counts '
                'for the training discount horizon 1/(1-0.97) = 33 steps (a fall ends the training episode: that reward is lost)')
ap.add_argument('--model', default='fb', choices=['fb', 'srb'], help='(12-15) fb: G from the NOMINAL full-body MuJoCo model '
                'linearized along the measured trial (ilc_go1lla/fullbody.py); srb: the single-rigid-body G (srb.make_G)')
ap.add_argument('--soft', type=float, nargs=2, default=None, help='(12-15) fb G only: contact solref time constant (s), margin (m)')
ap.add_argument('--fall-stab', type=int, default=0, help='(12-15, user: model falls through tilt / roll) 1: the fall weight '
                'multiplies only the STABILITY rows (orientation, vz, roll/pitch rate = rows 3-7) of the fall window, not the tracking rows')
ap.add_argument('--oracle-G', type=int, default=0, help='(12-15) DIAGNOSTIC: fb G from the TRUE case model')
ap.add_argument('--fixed-course', default='', help='(12-15) DIAGNOSTIC: practise every iteration on this course (classic ILC repetition)')
ap.add_argument('--hw-noise', type=int, default=0, help='(12-15) CHECK: G (and rows) from hw-like corrupted poses (per segment 3 deg roll/pitch, 0.05 rad joint offsets, +30 mm z) + fullbody.height_fix, as the hw pipeline')
ap.add_argument('--hinge', type=float, default=0.0, help='(12-15 user: process fix) >0: a 9th row on EVERY walk: the training termination (tilt) as a hinge, w_ori*sqrt((1/(1-0.97))/W)*max(0, sin(tilt) - sin(HINGE deg)) = the fall weight on the tilt beyond HINGE deg')
ap.add_argument('--cross', type=int, default=0, help='(12-15b) the objective continues K steps past each goal switch (next goal\'s rows; the actions after the switch fixed, du = 0): arrival state is charged for what the next goal needs. 0 = cut at the switch')
ap.add_argument('--cp', type=int, default=0, help='(12-15g, user approved) balance row merged into stability: sqrt5 * (capture point outside the feet rectangle) / 0.28 m on every step (fullbody.cp_out; same term as the cp training reward)')
ap.add_argument('--arrive', type=float, nargs=2, default=None, help='(12-15c) TH W8: a row on EVERY reached segment, last max_lag steps before the switch: W8*max(0, |body vy| - TH) (sideways momentum at arrival -> fall at the next switch; measured P(fall) ~0 below 0.3 m/s, ~90 %% above 0.6)')
ap.add_argument('--no-track', type=int, default=0, help='(12-15c) DIAGNOSTIC: zero the tracking rows (0-2) -> stability (+ arrival) only')
ap.add_argument('--catch', type=int, default=0, help='(12-15d, user: catch itself then walk) K>0: on EVERY segment that starts at a goal switch, the stability rows (3-7) of the windows covering the first K steps get the fall weight sqrt(1+33.3/W) (termination risk sits there)')
ap.add_argument('--full-reward', type=int, default=0, help='(12-15e, user: stability important at every point) 1: the stage objective = the FULL training reward at its training scales: + foot slip, foot clearance, pose, action rate rows on every step')
ap.add_argument('--no-vz', type=int, default=0, help='(12-15h, user: drop it) zero the vertical-velocity row (5) everywhere; training counterpart: GOALWALK_NOVZ=1 (lin_vel_z scale 0)')
ap.add_argument('--tilt-stop', type=float, default=0.0, help='(12-15) with --fall-rows: a fall trial ends where the body tilt first '
                'passes this many degrees after the goal switch (the last window any model predicts); 0 = at the fall')
ap.add_argument('--iters', type=int, default=5)
ap.add_argument('--practice', type=int, default=8, help='goals per iteration (one continuous walk)')
ap.add_argument('--hop', type=float, nargs=2, default=[1.0, 1.5])
ap.add_argument('--room', type=float, nargs=4, required=True)
ap.add_argument('--room-margin', type=float, default=0.4)
ap.add_argument('--reset-inset', type=float, default=0.15)
ap.add_argument('--hold', type=float, default=0.0)
ap.add_argument('--extra', type=float, default=3.0)
ap.add_argument('--max-falls', type=int, default=3)
ap.add_argument('--beta', type=float, default=0.5)
ap.add_argument('--delta', type=float, default=0.05)
ap.add_argument('--cap', type=float, default=0.03)
ap.add_argument('--max-lag', type=int, default=25)
ap.add_argument('--window', type=int, default=10)
ap.add_argument('--anchor-w', type=float, default=0.0)
ap.add_argument('--age-decay', type=float, default=0.5)
ap.add_argument('--fit-steps', type=int, default=800)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--box', type=float, default=1.0)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--gyro-delay', type=int, default=0, help='(12-13) the REAL robot stand-in sees the gyro 1 step late (hw IMU path)')
ap.add_argument('--out', required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
log = open(os.path.join(a.out, 'progress.jsonl'), 'a')
T0 = time.time()
DT, W = 0.02, a.window
NR = GS.NRS[a.rows] + (1 if a.hinge > 0 else 0)
_W_H = float(np.sqrt(5.0) * np.sqrt((1.0 / (1.0 - 0.97)) / W)); _S_H = float(np.sin(np.radians(a.hinge))) if a.hinge > 0 else 0.0


def hinge_row_fn(goal):
    f0 = GS.task_row_fn(goal)

    def f(p, R, v, w, t):
        tv = jnp.sqrt(R[0, 2] ** 2 + R[1, 2] ** 2 + 1e-12)          # sin(tilt)
        return jnp.concatenate([f0(p, R, v, w, t), jnp.array([_W_H * jnp.maximum(0.0, tv - _S_H)])])
    f.needs_vel = True
    return f


ROW_FN_FOR = hinge_row_fn if a.hinge > 0 else GS.task_row_fn
if a.arrive is not None:
    NR += 1
    _base_fn_for = ROW_FN_FOR

    def arrive_row_fn(goal):
        f0 = _base_fn_for(goal); flag = jnp.asarray(goal)[2]

        def f(p, R, v, w, t):
            vy = (R.T @ v)[1]
            return jnp.concatenate([f0(p, R, v, w, t), jnp.array([flag * a.arrive[1] * jnp.maximum(0.0, jnp.sqrt(vy ** 2 + 1e-9) - a.arrive[0])])])
        f.needs_vel = True
        return f
    ROW_FN_FOR = arrive_row_fn
if a.cp:
    NR += 1
if a.full_reward:
    NR += FB.N_EXTRA
assert a.model != 'fb' or a.rows == 'task', '--model fb implements the task rows only'
assert a.model == 'fb' or not (a.hinge or a.arrive or a.full_reward), '--hinge / --arrive / --full-reward need --model fb'
HOLD_N = int(round(a.hold / DT))
lo_x, hi_x, lo_y, hi_y = a.room


def emit(d):
    d = dict(d, wall_s=round(time.time() - T0, 1))
    log.write(json.dumps(d) + '\n'); log.flush(); print(json.dumps(d), flush=True)


GS.TASK_KERNEL = bool(a.kernel); GS.TASK_SLOW_D = GS.GW.default_config(a.variant).get('slow_d', GS.GW.SLOW_D); GS.TASK_VMAX = GS.GW.default_config(a.variant).get('vmax', GS.GW.VMAX)   # (12-13) task rows follow the trained variant
real = GS.ChainSimWalker(a.params, a.variant, gyro_delay=a.gyro_delay, **parse_case(a.case))
nom = GS.ChainSimWalker(a.params, a.variant)
KIN = S.LegKin(real.env.mj_model)
norm_p, pol0 = real.params[0], real.params[1]
net = real.net
rng = np.random.default_rng(500 + a.seed)


rng_n = np.random.default_rng(900 + a.seed)


def _qmul(a_, b_):
    w1, x1, y1, z1 = a_; w2, x2, y2, z2 = b_
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])


def set_policy(walker, pol):
    walker.params = (norm_p, pol) + tuple(walker.params[2:])
    walker._chain = jax.jit(walker._rollout_chain, static_argnames=('n', 'hold_n'))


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
    """Walk the goals back to back (fall -> reset in place -> same goal). Returns segments [(out, s, e, goal, outcome)], end pose."""
    segs, gi0, nf = [], 0, np.zeros(len(goals), int)
    G = np.asarray(goals, np.float32)
    while gi0 < len(G):
        rem = G[gi0:]
        prev = np.concatenate([[pose[:2]], rem[:-1]])
        budget = np.array([GS.goal_budget_steps(np.linalg.norm(g - p), a.extra) for g, p in zip(rem, prev)])
        n = int(np.ceil((budget.sum() + 10) / 500) * 500)
        out = walker.rollout_chain(rem, budget, pose, n, hold_n=HOLD_N)
        done = np.where(out['gi'] >= len(rem))[0]
        end = int(done[0]) if len(done) else n
        kf = S.fall_index_feet({k: v[:end] for k, v in out.items()}, KIN)
        P = out['p'][:end, :2]
        outside = np.where((P[:, 0] < lo_x) | (P[:, 0] > hi_x) | (P[:, 1] < lo_y) | (P[:, 1] > hi_y))[0]
        left = len(outside) > 0 and (kf is None or outside[0] < kf)
        stop = int(outside[0]) if left else (int(kf) if kf is not None else end)
        s = 0
        for k in range(stop):
            if out['reach'][k] or out['tmo'][k]:
                segs.append((out, s, k + 1, G[gi0 + int(out['gi'][k])], 'reached' if out['reach'][k] else 'missed')); s = k + 1
        if stop >= end:
            pose = np.array([*out['p'][end - 1, :2], yaw_of(out['quat'][end - 1])], np.float32)
            break
        j = gi0 + int(out['gi'][stop])
        segs.append((out, s, stop, G[j], 'left' if left else 'fell'))
        nf[j] += 1
        pose = np.array([*np.clip(out['p'][stop, :2], [lo_x + a.reset_inset, lo_y + a.reset_inset], [hi_x - a.reset_inset, hi_y - a.reset_inset]),
                         yaw_of(out['quat'][stop])], np.float32)
        gi0 = j + 1 if nf[j] >= a.max_falls else j
    return segs, pose


BUCKET = 100
KEYS = ('p', 'quat', 'qj', 'v', 'qd', 'cmd', 'a', 'contact', 'obs_state', 'tau', 'q_after')


def seg_rows(out, s, e, g):
    cut = {k: out[k][s:e] for k in KEYS}
    return cut, S.measured_rows(cut, g, W=W, row_fn=GS.row_fn_for(a.rows, g), nr=NR)


# anchors: the base network on the NOMINAL sim robot, one continuous walk of 8 goals
set_policy(nom, pol0)
_segs, _ = flight(nom, next_goals(np.array([(lo_x + hi_x) / 2, (lo_y + hi_y) / 2]), 8), np.array([(lo_x + hi_x) / 2, (lo_y + hi_y) / 2, 0.0], np.float32))
anc_obs = np.concatenate([o['obs_state'][s:e] for o, s, e, _, _ in _segs]); anc_act = np.concatenate([o['a'][s:e] for o, s, e, _, _ in _segs])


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
    opt = optax.adam(a.lr); st = opt.init(pol)
    gfn = jax.jit(jax.value_and_grad(fit_loss))
    key = np.random.default_rng(a.seed)
    for i in range(a.fit_steps):
        ia = key.integers(0, len(anc_obs), 4096)
        l, gr = gfn(pol, obs, tgt, wts, jnp.asarray(anc_obs[ia]), jnp.asarray(anc_act[ia]))
        up, st = opt.update(gr, st, pol)
        pol = optax.apply_updates(pol, up)
    return pol, float(l)


pol, buf = pol0, []
pose = np.array([(lo_x + hi_x) / 2, (lo_y + hi_y) / 2, 0.0], np.float32)
for it in range(a.iters):
    set_policy(real, pol); set_policy(nom, pol)
    if a.fixed_course:
        _C = json.load(open(a.fixed_course)); goals = [np.asarray(g_, np.float32) for g_ in _C['goals']]
        pose = np.array([_C['start'][0], _C['start'][1], np.radians(_C['start'][2])], np.float32)
    else:
        goals = next_goals(pose[:2], a.practice)
    pose_in = np.array(pose, np.float32).copy(); goals_in = [np.asarray(g_, np.float32) for g_ in goals]; RET = []
    segs, pose = flight(real, goals, pose)
    targets, Js, box_stats = [], [], []
    for i_seg, (out, s, e, g, outcome) in enumerate(segs):
        mask_before, fall_w, n_keep, g_next = None, 1.0, None, None
        if a.cross > 0 and outcome in ('reached', 'missed') and i_seg + 1 < len(segs) and segs[i_seg + 1][0] is out and segs[i_seg + 1][1] == e:
            g_next, e_sw = segs[i_seg + 1][3], e                   # the walk continues to the next goal in the same rollout
            e = min(e + a.cross, segs[i_seg + 1][2], len(out['p']) - 1)
        if a.fall_rows and outcome == 'fell':
            s_sw = s
            if a.tilt_stop > 0:                                    # (12-15) end the trial at the last predictable window
                q_ = out['quat'][s_sw:e + 1]
                tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q_[:, 1] ** 2 + q_[:, 2] ** 2), -1, 1)))
                over = np.where(tilt > a.tilt_stop)[0]
                if len(over):
                    e = min(e, s_sw + max(int(over[0]), W))
            s_ext = max(0, s - a.max_lag)                          # actions before the switch can cause the fall: include them
            nW = (e - s_ext - 1) // W
            if nW < 1:
                continue
            s = e - nW * W - 1                                     # windows end at the fall step
            mask_before = sum(1 for j in range(nW) if s + (j + 1) * W < s_sw)   # windows ending before the goal switch: no rows
            fall_w = float(np.sqrt(1.0 + (1.0 / (1.0 - 0.97)) / W))
            n_use = nW * W + 1
        else:
            n_use = ((e - s - 1) // W) * W + 1
            if n_use < 2 * W + 1:
                continue
            if g_next is not None:
                n_keep = min(n_use, e_sw - s)                      # steps before the switch: the only ones the step changes
        # pad to a 100-step bucket (one make_G compile per bucket, not per segment); the padded windows' rows and G are zeroed,
        # so they carry no objective and their steps get du = 0 (G is causal: padded steps only move padded rows)
        Lb = int(np.ceil((n_use - 1) / BUCKET) * BUCKET) + 1
        idx = np.minimum(np.arange(s, s + Lb), len(out['p']) - 1)
        cut = {k: out[k][idx] for k in KEYS}
        if a.model == 'fb':
            meas = dict(qpos=np.concatenate([cut['p'], cut['quat'], cut['qj']], 1), qvel=np.concatenate([cut['v'], cut['qd']], 1),
                        a=cut['a'], obs_state=cut['obs_state'], contact=np.asarray(cut['contact'], np.float32))
            if a.hw_noise:
                _rp = np.radians(rng_n.normal(0, 3.0, 2)); _jo = rng_n.normal(0, 0.05, 12)
                _dq = _qmul(np.array([np.cos(_rp[0]/2), np.sin(_rp[0]/2), 0, 0]), np.array([np.cos(_rp[1]/2), 0, np.sin(_rp[1]/2), 0]))
                meas['qpos'] = np.concatenate([meas['qpos'][:, :2], meas['qpos'][:, 2:3] + 0.03, np.array([_qmul(q_, _dq) for q_ in meas['qpos'][:, 3:7]]),
                                               meas['qpos'][:, 7:] + _jo], 1).astype(np.float32)
                meas, _ = FB.height_fix(meas, nom.env.mj_model, nom.env._feet_site_id)
            g_arg = g
            if g_next is not None:
                g_arg = np.repeat(np.asarray(g, np.float32)[None], Lb, 0); g_arg[n_keep:] = np.asarray(g_next, np.float32)
            if a.arrive is not None:                               # 3rd column = 1 in the last max_lag steps before the switch (cost only)
                g2 = np.repeat(np.asarray(g, np.float32)[None, :2], Lb, 0) if np.ndim(g_arg) == 1 else np.asarray(g_arg, np.float32)[:, :2]
                fl = np.zeros((Lb, 1), np.float32)
                if outcome == 'reached':
                    e_s = n_keep if n_keep is not None else (e - s)
                    fl[max(0, e_s - a.max_lag):e_s] = 1.0
                g_arg = np.concatenate([g2, fl], 1)
            rows, G = FB.make_G_fb(nom, meas, g_arg, W=W, row_fn_for=ROW_FN_FOR, nr=NR, cp=bool(a.cp), full=bool(a.full_reward),
                                   last_a0=out['a'][s - 1] if s > 0 else None, soft=tuple(a.soft) if a.soft else None,
                                   oracle=tuple(sorted((k, tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in parse_case(a.case).items() if k != 'cone')) if a.oracle_G else None)   # elliptic cone: NaN under jacfwd
            if not np.all(np.isfinite(G)):
                G = np.nan_to_num(G, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            if g_next is not None:                               # (12-15j) cross objective in SRBD: the goal ACTIVE at each step
                _gs = np.repeat(np.asarray(g, np.float32)[None, :2], Lb, 0); _gs[n_keep:] = np.asarray(g_next, np.float32)[:2]
                _GS = jnp.asarray(_gs)

                def _cmd(p, yaw, k, _GS=_GS):
                    return GS.cmd_fn_for(_GS[jnp.clip(k, 0, Lb - 1)])(p, yaw, k)

                def _row(p, R, v, w, t, _GS=_GS):
                    k1 = jnp.clip(jnp.round(t / 0.02).astype(jnp.int32), 0, Lb - 1)
                    return GS.task_row_fn(_GS[k1])(p, R, v, w, t)
                _row.needs_vel = True
                rows, G = S.make_G(real, cut, g, W=W, cmd_fn=_cmd, row_fn=_row, nr=NR, cp=bool(a.cp))
            else:
                rows, G = S.make_G(real, cut, g, W=W, cmd_fn=GS.cmd_fn_for(g), row_fn=GS.row_fn_for(a.rows, g), nr=NR, cp=bool(a.cp))
        G = np.array(G); rows = np.array(rows)
        if n_keep is not None:                                     # (cross) actions after the switch stay as flown: du = 0 there
            G = G.reshape(G.shape[0], Lb, 12); G[:, n_keep:, :] = 0.0; G = G.reshape(G.shape[0], Lb * 12)
        nw_use = (n_use - 1) // W
        rows[nw_use * NR:] = 0.0; G[nw_use * NR:] = 0.0
        if a.no_track:
            _ix = np.concatenate([np.arange(j * NR, j * NR + 3) for j in range(len(rows) // NR)])
            rows[_ix] = 0.0; G[_ix] = 0.0
        if a.no_vz:
            _ix = np.arange(5, len(rows), NR); rows[_ix] = 0.0; G[_ix] = 0.0
        if mask_before:                                            # (fall rows) windows before the goal switch: no rows, actions free
            rows[:mask_before * NR] = 0.0; G[:mask_before * NR] = 0.0
        if a.catch > 0 and i_seg > 0 and segs[i_seg - 1][0] is out and segs[i_seg - 1][2] == s and not mask_before:
            _cw = float(np.sqrt(1.0 + (1.0 / (1.0 - 0.97)) / W))
            for j in range(min(nw_use, int(np.ceil(a.catch / W)))):   # windows covering the first K steps after the switch
                rows[j * NR + 3:j * NR + 8] *= _cw; G[j * NR + 3:j * NR + 8] *= _cw
        if fall_w != 1.0:                                          # (fall rows) the fall window counts for the discount horizon
            sl = slice((nw_use - 1) * NR + (3 if a.fall_stab else 0), nw_use * NR)
            rows[sl] *= fall_w; G[sl] *= fall_w
        Js.append(float(np.mean(rows[:nw_use * NR] ** 2)))
        if a.max_lag > 0:
            nr = G.shape[0] // NR
            Gr = G.reshape(nr, NR, Lb, 12)
            for j in range(nr):
                Gr[j, :, :max(0, (j + 1) * W - a.max_lag)] = 0.0
            G = Gr.reshape(G.shape)
        N = G.T @ G
        lam = a.delta * np.trace(N) / (n_use * 12)                  # as the unpadded segment's
        if a.box > 0:
            dstar, binfo = BG.box_gn(G.astype(np.float64), rows.astype(np.float64), lam, cut['a'], b=a.box, N=N.astype(np.float64))
            du = a.beta * dstar; box_stats.append((binfo['kkt'], binfo['at_bound']))
        else:
            du = -a.beta * np.linalg.solve(N + lam * np.eye(N.shape[0]), G.T @ rows)
        du = du.reshape(Lb, 12)[:n_use]
        r = np.sqrt(np.mean(du ** 2))
        if r > a.cap:
            du *= a.cap / r
        nk = n_keep if n_keep is not None else n_use
        if a.full_reward:
            _R0 = rows[:nw_use * NR].reshape(-1, NR)
            _sh = dict(track=float(np.sum(_R0[:, :3] ** 2)), stab=float(np.sum(_R0[:, 3:8] ** 2)), extra=float(np.sum(_R0[:, 8:] ** 2)))
            print('JSHARE ' + json.dumps(dict(it=it, outcome=outcome, **_sh)), flush=True)
        targets.append(dict(obs=cut['obs_state'][:nk], tgt=np.clip(cut['a'][:nk] + du[:nk], -1, 1)))
        RET.append((out, s, np.clip(cut['a'][:nk] + du[:nk], -1, 1) - cut['a'][:nk], cut['obs_state'][:nk], cut['a'][:nk]))
    for b in buf:
        b['age'] += 1
    buf += [dict(b, age=0) for b in targets]
    pol_old = pol
    pol, loss = refit(pol, buf) if buf else (pol, None)
    if RET:                                                        # ---- (12-18) retention check ----
        num = den = res = 0.0
        for (_o, _s, _du, _ob, _a) in RET:
            _an = np.asarray(pi(pol, jnp.asarray(_ob))); num += float(np.sum((_an - _a) * _du)); den += float(np.sum(_du ** 2))
            res += float(np.sum((_an - (_a + _du)) ** 2))
        out0 = segs[0][0]
        Gq = np.asarray(goals_in, np.float32); prev = np.concatenate([[pose_in[:2]], Gq[:-1]])
        bud = np.array([GS.goal_budget_steps(np.linalg.norm(g_ - p_), a.extra) for g_, p_ in zip(Gq, prev)])
        nn_ = int(np.ceil((bud.sum() + 10) / 500) * 500)
        dU = np.zeros((nn_, 12), np.float32)
        for (_o, _s, _du, _ob, _a) in RET:
            if _o is out0: dU[_s:_s + len(_du)] = _du
        def _summ(o):
            dn = np.where(o['gi'] >= len(Gq))[0]; en = int(dn[0]) if len(dn) else nn_
            kf_ = S.fall_index_feet({k: v[:en] for k, v in o.items()}, KIN); stp = en if kf_ is None else kf_
            q_ = o['quat'][:stp]; tl = np.degrees(np.arccos(np.clip(1 - 2 * (q_[:, 1] ** 2 + q_[:, 2] ** 2), -1, 1)))
            return dict(fall=None if kf_ is None else int(kf_), goals_reached=int(np.sum(o['reach'][:stp])), steps=int(stp),
                        tilt_mean=round(float(tl.mean()), 2), tilt_p95=round(float(np.percentile(tl, 95)), 2))
        set_policy(real, pol_old); rA = _summ(real.rollout_chain(Gq, bud, pose_in, nn_, du=dU, hold_n=HOLD_N))
        rF = _summ(real.rollout_chain(Gq, bud, pose_in, nn_, hold_n=HOLD_N))
        set_policy(real, pol); rB = _summ(real.rollout_chain(Gq, bud, pose_in, nn_, hold_n=HOLD_N))
        emit(dict(RETENTION=dict(it=it, kept_frac=round(num / max(den, 1e-12), 3), resid_over_step=round(float(np.sqrt(res / max(den, 1e-12))), 3),
                                 du_rms=round(float(np.sqrt(den / sum(len(r[2]) * 12 for r in RET))), 4),
                                 flown=rF, old_plus_du=rA, new_network=rB)))
    oc = [x[4] for x in segs]
    tr = [(x[2] - x[1]) * DT for x in segs if x[4] == 'reached']
    emit(dict(it=it, goals=len(goals), reached=oc.count('reached'), missed=oc.count('missed'), falls=oc.count('fell'), left=oc.count('left'),
              t_reach_med=float(np.median(tr)) if tr else None, walk_s=round(sum((x[2] - x[1]) * DT for x in segs), 1),
              practice_J=float(np.mean(Js)) if Js else None, n_seg_used=len(targets), loss=loss,
              box=dict(kkt_max=max(k for k, _ in box_stats), at_bound=float(np.mean([f for _, f in box_stats]))) if box_stats else None))
    pickle.dump(dict(norm=norm_p, pol=pol), open(os.path.join(a.out, f'policy_it{it}.pkl'), 'wb'))
emit(dict(done=True, practice_goals=a.iters * a.practice))
