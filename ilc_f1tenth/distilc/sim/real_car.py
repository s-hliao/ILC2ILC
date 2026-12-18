"""
Flying the policy (or the plan's LQR, or a per-track ILC feedforward) on a "real" car (mb_car.py): numpy ports of
sim_jax's projection / observation / error / expert (checked equal to the JAX ones by check_real_vs_sim), sensing
noise on the measured planar state, the car's command delays and steering offset, and the MB plant.

run(car, plan, policy, laps, x0=None, s0=0, ...) -> dict with the measured planar states, true planar states,
observations, actions (normalized, mean and applied), errors, indices, progress, failure. Runs in a worker pool via
run_many (one process per run, numba compiled once per worker).
"""
import math
import os

import numpy as np

import car_model as cm
import mb_car as mc
import sim_jax_np as sn

DT = 0.025


def mlp_np(ps, o):
    h = o
    for W, b in ps[:-1]:
        h = np.tanh(h @ W + b)
    W, b = ps[-1]
    return h @ W + b


NO_CRASH = os.environ.get('F1T_NO_CRASH') == '1'
# No walls on the simulated car (the default since 2026-12-18, user: fine with the car going far out of bounds; before, only with
# F1T_DEV_TIME=1): leaving the safety envelope does not end the run; the time spent outside it is returned as dev_time (s).
# Spin-outs and stalls still end it. F1T_DEV_TIME=0 brings the wall stop back (results before 12-18 without F1T_DEV_TIME had it;
# car_session_sim.py, the stand-in for the real car, sets it). The real car keeps its own stop (net_runner.py safety_ey).
DEV_TIME = os.environ.get('F1T_DEV_TIME', '1') != '0'
SPIN_RHO = float(os.environ.get('F1T_SPIN_RHO') or 0.0)   # (2026-11-06, user: "an analytical yaw rate where if it's spinning out then
SPIN_STEPS = int(os.environ.get('F1T_SPIN_STEPS') or 4)   # its above, everything else is fine"): > 0 replaces the wall / heading / stall ends
# (2026-12-08, user: "walls only exist when testing for real-life deployment") F1T_SIM_NOEND=1 is the master switch for the
# simulated cars: NO run end (no wall / spin / stall stop) whatever the caller's F1T_SPIN_RHO / F1T_NO_CRASH say; set with
# F1T_MB_SLIDEFIX=1 (mb_fiala slide fix). The real car keeps its stops (net_runner.py).
if os.environ.get('F1T_SIM_NOEND') == '1':
    NO_CRASH, SPIN_RHO = True, 0.0
# F1T_MU_PATCH="LO,HI,F" (2026-11-05, user: "half of the orca track has lower friction, so the ilc can correct the policy on a repeatable
# surface"): the tire-road friction is scaled by F wherever the car's arc length along the plan is within [LO, HI) of the lap (fractions);
# a fixed place on the track, the same every lap. Only the "real" car: the sim and the plans never see it. Unset: no patch.
_mp = os.environ.get('F1T_MU_PATCH')
MU_PATCH = tuple(float(v) for v in _mp.split(',')) if _mp else None


def run(car_name, plan, policy=None, laps=1.0, s0=0.0, pert=None, seed=0, noise=True, T_max=None, ff=None,
        x_start=None, idx_start=None, action_noise=None, launch=None):
    """policy: list of (W, b) numpy (the network) or None (the plan's LQR). ff: (M, 2) normalized feedforward
    offsets on the plan's s-grid added to the action (per-track ILC baseline). x_start: a planar start state
    (continuing a run); else the plan's state at s0 plus pert (5 numbers, as sim_jax.start_states).
    launch: a SLOW ROLLING start -- dict(v0, v_hand, current): the car starts at v0 (0.6 m/s: the multi-body car is
    kinematic below 0.5 m/s, without the driveline, so it cannot launch from standstill) with zero current and steering;
    a launch controller (the plan's steering plus path feedback, a fixed current, as LLA-MPC's low-speed mode) drives
    until |V| >= v_hand (v_hand <= v0: the policy from the start), then the policy (the stall check is off until then). The car's sensing perturbation (car_config 'sense') applies
    to the measured state."""
    rng = np.random.default_rng(seed)
    # the room's safety envelope (F1T_SAFETY_EY, m; unset: the old departure limit): the time the TRUE lateral offset from the
    # path exceeds it is counted (dev_time); with F1T_DEV_TIME=0 the run is stopped there -- a crash
    max_ey = float(os.environ.get('F1T_SAFETY_EY') or sn.FAIL_EY)
    c = mc.car_config(car_name)
    N0 = cm.NOMINAL
    pl = sn.PlanNP(plan)
    if x_start is None:
        i0 = int(np.round(np.mod(s0, pl.L) / pl.ds)) % pl.M
        xs0 = plan['x'][i0].copy()
        if pert is not None:
            r = np.asarray(pert)
            xs0[0] += -math.sin(xs0[2]) * 0.1 * r[0]
            xs0[1] += math.cos(xs0[2]) * 0.1 * r[0]
            xs0[2] += 0.1 * r[1]
            xs0[3] += 0.3 * r[2]
            xs0[4] += 0.3 * r[3]
            xs0[5] += 0.5 * r[4]
            xs0[6] = max(xs0[6] + 0.3 * r[2] / N0['rw'], 0.0)
        idx = i0
    else:
        xs0 = np.asarray(x_start, float)
        idx = int(idx_start)
    if launch:                                        # a slow rolling start: the multi-body car is kinematic below
        xs0 = np.asarray(xs0, float).copy()           # 0.5 m/s (mb_fiala KIN_THRESH: no driveline force), so a true
        xs0[3:9] = 0.0                                # standstill cannot launch; v0 0.6 m/s, wheels rolling without
        xs0[3] = launch.get('v0', 0.6)                # slip, zero current and steering
        xs0[6] = xs0[3] / N0['rw']
    xm = mc.mb_from_planar(xs0, c['p'])
    T = T_max or int(math.ceil(laps * plan['lap_time'] / DT))
    cmd_hist = [np.zeros(2)] * 4                     # commands, newest last (the steering / current delays)
    S = c.get('sense') or {}
    meas_hist, m_last, vel_f = [], None, None
    launched, handover = not launch, (0 if not launch else -1)
    X, Xm, OBS, MU, A, ERR, ERRT, IDX, APP, OBST = [], [], [], [], [], [], [], [], [], []
    pname = plan.get('name', '')
    prog, failed, crash, peak_ey, dev_steps, spin_n = 0.0, False, '', 0.0, 0, 0
    hist, last_a = [], np.zeros(2)
    fp = None
    if isinstance(policy, dict) and 'fada_tf' in policy:    # (2026-11-07) FADA full fidelity: a stateful planner-IDM per run
        import fada_tf
        fp = fada_tf.FadaPolicy(policy['P'], policy['I'], 2)
    for t in range(T):
        xt = mc.planar(xm)
        meas_hist.append(xt)                          # sensing: latency, refresh rate, noise, velocity lag
        if m_last is None or t % int(S.get('hold', 1)) == 0:
            m_last = meas_hist[max(0, len(meas_hist) - 1 - int(S.get('delay', 0)))].copy()
            if noise:
                m_last[:8] += rng.normal(size=8) * mc.NOISE * S.get('noise', 1.0)
        xmeas = m_last.copy()
        if S.get('vel_tau', 0) > 0:
            vel_f = xmeas[3:6].copy() if vel_f is None else vel_f + DT / (S['vel_tau'] + DT) * (xmeas[3:6] - vel_f)
            xmeas[3:6] = vel_f
        if len(meas_hist) > 8:
            meas_hist.pop(0)
        i_new = pl.project(idx, xmeas[:2])
        dprog = ((i_new - idx) + pl.M // 2) % pl.M - pl.M // 2
        prog += dprog * pl.ds
        idx = i_new
        obs, err = pl.features(idx, xmeas)
        obs_true, err_true = pl.features(idx, xt)
        if policy is None:
            mu = (pl.expert(idx, xmeas) - cm.A_OFF) / cm.A_SCALE
        elif fp is not None:                           # o_t = [dev, raw] + the previous executed action; c_t = the plan preview
            mu = np.asarray(fp.act(obs[:13] if fp.d_o == 13 else np.r_[obs[:13], last_a], obs[13:]), float)   # d_o 13: leak-fixed model
        elif isinstance(policy, dict) and 'mlp_prev' in policy:     # (2026-11-07) an MLP reading [obs, a_{t-1}] (dagger_car.py --prev-a 1)
            mu = mlp_np(policy['actor'], np.r_[obs, last_a])
        elif isinstance(policy, dict) and 'rma_oracle' in policy:   # (2026-11-07) the RMA teacher's actor fed the car's TRUE latent
            mu = mlp_np(policy['actor'], np.r_[obs, policy['z']])
        elif isinstance(policy, dict) and 'tvlg' in policy:    # (2026-11-07) GPS's local controller p_i: time-varying linear-Gaussian
            tv = policy['tvlg']                         # in the measured state, time from the handover (the recorded rows' index)
            j = (t - handover) if launched else 0
            if j < len(tv['K']):
                mu = tv['um'][j] + tv['K'][j] @ (xmeas - tv['xm'][j]) + tv['k'][j] + tv['L'][j] @ tv['eps'][j]
            else:                                       # beyond the fitted horizon: the global network (declared)
                mu = mlp_np(policy['net'], obs)
        elif isinstance(policy, dict) and 'fada' in policy:    # FADA: IDM(o, lam d) with d the plan deviation
            orc = policy.get('oracle') or {}
            dims = policy.get('dims')
            # the oracle's deviation where the IDM's target applies: H control periods ahead at the measured speed (the
            # IDM is trained on (o_t, d_{t+H})); the plan grid is ~5 mm, a period ~7 grid points. (Was idx + 1: one grid
            # point, i.e. the current deviation -- every FADA-oracle car run before 2026-10-12 04:30 flew that.)
            ahead = max(1, int(round(int(policy.get('horizon', 1)) * math.hypot(xmeas[3], xmeas[4]) * DT / pl.ds)))
            if pname in orc:
                d_next = orc[pname][(idx + ahead) % len(orc[pname])]
            elif policy.get('planner') is not None:      # (2026-11-07, FADA audit) FADA's learned planner (fada_car_planner.py)
                d_next = mlp_np(policy['planner'], obs)
            else:
                d_next = policy['lam'] * (obs[:8] if dims is None else obs[np.asarray(dims)])
            mu = mlp_np(policy['fada'], np.r_[obs, d_next])          # oracle planner: the deviation a policy
            #                                                          that works on this car reaches there
        elif isinstance(policy, dict):                 # RMA: pi(o, phi(history of obs deviations, actions))
            hist.append(np.r_[obs[:8], last_a])
            Hn = policy['hist']
            hv = np.concatenate(([np.zeros(10)] * max(0, Hn - len(hist))) + hist[-Hn:])
            zhat = mlp_np(policy['adapt'], hv)
            mu = mlp_np(policy['actor'], np.r_[obs, zhat])
        else:
            mu = mlp_np(policy, obs)
        if ff is not None:
            mu = mu + pl.ref_at(idx, pl.path_coords(idx, xmeas)[0], ff)
        if not launched:                              # the launch controller until v_hand
            if math.hypot(xt[3], xt[4]) >= launch['v_hand']:
                launched, handover = True, t
            else:
                s_off, e_y, e_psi = pl.path_coords(idx, xmeas)
                d_ref = pl.ref_at(idx, s_off, pl.u)[0]
                d_l = float(np.clip(d_ref - 1.0 * e_y - 0.8 * e_psi, -N0['s_max'], N0['s_max']))
                mu = (np.array([d_l, launch['current']]) - cm.A_OFF) / cm.A_SCALE
        a = mu + (action_noise[t] if action_noise is not None else 0.0)
        last_a = a
        if fp is not None:
            fp.observe_action(a)
        ap = a * cm.A_SCALE + cm.A_OFF
        cmd_hist.append(ap)
        if len(cmd_hist) > 8:
            cmd_hist.pop(0)
        d_cmd = cmd_hist[-1 - int(c['d_delay'])][0] + c['d_off']
        i_cmd = cmd_hist[-1 - int(c['i_delay'])][1]
        X.append(xmeas); Xm.append(xt); OBS.append(obs); OBST.append(obs_true); MU.append(mu); A.append(a); ERR.append(err); ERRT.append(err_true)
        IDX.append(idx); APP.append([d_cmd, i_cmd])
        peak_ey = max(peak_ey, abs(float(err_true[0])))
        # F1T_NO_CRASH=1 (2026-10-31; user, for the long-stage test only: "not involve crashes at all in simulation"): no
        # wall / spin / stall stop -- every run drives its full laps
        if abs(err_true[0]) > max_ey:
            dev_steps += 1
        if SPIN_RHO > 0:                              # (2026-11-06, user) the ONLY end: a spin-out, the yaw rate above SPIN_RHO x the
            # friction-limited yaw rate mu g / |v| for SPIN_STEPS control periods in a row (drifting, sliding, off the track,
            # heading off the path, slow: all fine)
            rho_t = abs(xt[5]) * math.hypot(xt[3], xt[4]) / (c['fiala'][2] * 9.81)
            spin_n = spin_n + 1 if rho_t > SPIN_RHO else 0
            if spin_n >= SPIN_STEPS:
                failed, crash = True, 'spin'
                break
        elif not NO_CRASH and ((abs(err_true[0]) > max_ey and not DEV_TIME) or abs(err_true[1]) > sn.FAIL_EPSI
                             or (launched and xt[3] < 0.3)):
            failed = True
            crash = 'wall' if abs(err_true[0]) > max_ey and not DEV_TIME else ('spin' if abs(err_true[1]) > sn.FAIL_EPSI else 'stall')
            break
        if MU_PATCH is not None:                      # the patch below is applied to this step's unpatched friction
            if '_fiala_base' not in c:
                c['_fiala_base'] = c['fiala'].copy()
            c['fiala'] = c['_fiala_base'].copy()
        if c.get('degrade'):                          # tire wear over the run's own laps (the harsh_drift car)
            dg = c['degrade']
            f = 1.0 - (1.0 - dg['to']) * min(1.0, max(prog, 0.0) / pl.L / dg['laps'])
            if '_fiala0' not in c:
                c['_fiala0'] = c['fiala'].copy()
            c['fiala'] = c['_fiala0'] * np.array([f, f, f] + [1.0] * (len(c['_fiala0']) - 3))
        if MU_PATCH is not None and MU_PATCH[0] <= (idx * pl.ds % pl.L) / pl.L < MU_PATCH[1]:
            c['fiala'] = c['fiala'].copy()            # the low-friction patch: friction (fiala[2]) scaled inside [LO, HI) of the lap
            c['fiala'][2] *= MU_PATCH[2]
        try:
            xm = mc.step(xm, d_cmd, i_cmd, c, DT)
        except (ZeroDivisionError, FloatingPointError):
            failed, crash = True, 'numerics'
            break
        if not np.all(np.isfinite(xm)):
            failed, crash = True, 'numerics'
            break
    xt = mc.planar(xm)
    return dict(x=np.array(X), x_true=np.array(Xm), x_end=xt, idx_end=idx, obs=np.array(OBS), obs_true=np.array(OBST),
                mu=np.array(MU),
                a=np.array(A), err=np.array(ERR), err_true=np.array(ERRT), idx=np.array(IDX), applied=np.array(APP), progress=prog,
                laps=prog / pl.L, failed=failed, crash=crash, peak_ey=peak_ey, max_ey=max_ey, steps=len(X), car=car_name,
                dev_time=dev_steps * DT,
                handover=handover,
                plan=plan.get('name', ''))


def _worker(args):
    return run(**args)


_POOL = None


def run_many(jobs, procs=None):
    """Runs in a persistent pool of SPAWNED workers (the parent has JAX threads; forking it can deadlock)."""
    global _POOL
    import multiprocessing as mp
    procs = procs or int(os.environ.get('F1T_PROCS', '16'))
    if procs <= 1:
        return [run(**j) for j in jobs]
    if _POOL is None:
        _POOL = mp.get_context('spawn').Pool(procs)
    return _POOL.map(_worker, jobs, chunksize=1)


def lap_metrics(r, plan, ey_ok=0.10, pace_ok=0.9):
    """Metrics of a run against the plan at the car's own arc length: completed laps, RMS lateral error (m), RMS
    sideslip error (deg), mean |beta| (deg), RMS speed error, failure, and per-lap RMS lateral error (multi-lap
    stability). success: no failure (spin-out / departure), rms e_y <= ey_ok and the pace (mean speed over the plan's
    at the same arc lengths) >= pace_ok -- grip or drift alike (the sideslip is descriptive: mean |beta|)."""
    e = r['err_true']
    if len(e) < 2:
        return dict(laps=0.0, failed=True, success=False)
    x = r['x_true']
    z = np.asarray(plan['z'])[r['idx']]
    beta = np.degrees(np.arctan2(x[:, 4], x[:, 3]))
    beta_ref = np.degrees(np.arctan2(z[:, 3], z[:, 2]))
    v, v_ref = np.hypot(x[:, 3], x[:, 4]), np.hypot(z[:, 2], z[:, 3])
    rms = lambda q: float(np.sqrt(np.mean(np.square(q))))
    steps_per_lap = max(1, int(round(float(plan['lap_time']) / DT)))
    per_lap = [rms(e[k:k + steps_per_lap, 0]) for k in range(0, len(e) - steps_per_lap // 2, steps_per_lap)]
    m = dict(laps=float(r['laps']), failed=bool(r['failed']), rms_ey=rms(e[:, 0]), rms_dbeta=rms(beta - beta_ref),
             mean_abs_beta=float(np.mean(np.abs(beta))), mean_abs_beta_ref=float(np.mean(np.abs(beta_ref))),
             rms_dv=rms(v - v_ref), pace=float(np.mean(v) / np.mean(v_ref)), per_lap_ey=per_lap,
             crash=r.get('crash', ''), peak_ey=float(r.get('peak_ey', np.max(np.abs(e[:, 0])))),
             dev_time=float(r.get('dev_time', 0.0)), dev_frac=float(r.get('dev_time', 0.0)) / max(len(e) * DT, DT))
    m['success'] = bool(not m['failed'] and m['rms_ey'] <= ey_ok and m['pace'] >= pace_ok)
    return m


def exact_check(cars, out=None):
    """The exact-dynamics oracles (log/dilc/plane/match/EXACT_ORACLES_RUNBOOK.md, C0): their episodes run through run() /
    run_many() on the multi-body cars by name -- the function and cars every evaluation uses -- under the tight-track setup
    (env_tight.sh). Asserts that setup and records each car's full configuration (OUT, json)."""
    import json
    env = {k: os.environ.get(k) for k in ('F1T_MU', 'F1T_PLANS', 'F1T_TRACKS', 'F1T_SAFETY_EY')}
    nowall = os.environ.get('F1T_TRAIN_NO_WALLS') == '1'   # idealized TRAINING without the room's walls (evaluation keeps them)
    pl = (env['F1T_PLANS'] or '').rstrip('/')
    tight = pl.endswith(('plans_mu02_tight', 'plans_mu02_tight_m374')) and env['F1T_MU'] == '0.2'
    nom06 = pl.endswith('plans_nom06') and env['F1T_MU'] == '0.6'   # 2026-11-06: the current protocol (every main table, sb_stage.sh)
    assert (tight or nom06) and (env['F1T_SAFETY_EY'] in ('0.5', '1.0') or nowall), \
        f'not the tight-track / nom06 setup (source env_tight.sh; nom06: F1T_MU=0.6 F1T_PLANS=plans_nom06): {env}'
    rec = dict(env=env, train_no_walls=nowall, cars={c: mc.car_config(c) for c in cars})
    if out:
        json.dump(rec, open(out, 'w'), indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
    return rec
