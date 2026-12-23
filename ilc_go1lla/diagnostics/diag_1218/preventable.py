"""(12-18, test 1) Is a payload fall PREVENTABLE by a bounded action change, and how late can the change start?
Payload sim (fricE:0.6,1.8,0.4,0.10), the base network; the 8 falls of linearity.py (room_c0 / room_rev_c0, jittered reps 0-4).
For each fall at step kf, lead time L in {1.2, 0.6, 0.3} s and bound B in {0.03 (the stage cap), 0.1} (rms over the window):
model-free search (CEM, 4 x 64 rollouts in the TRUE sim) over du piecewise-constant in 0.2 s blocks on [kf - L, kf).
PREVENTED = no fall until kf + 1.0 s. Policy in the loop (du added to the network output), as the stage applies it."""
import os, sys, json, math, functools, numpy as np, jax, jax.numpy as jnp
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'); sys.path.insert(0, ROOT); os.chdir(ROOT)
from ilc_go1lla import srb as S, goalstage as GS
from ilc_go1lla.zeroshot_cases import parse_case
P = 'runs/goalwalk/run_full_lambda/lightF_s0.pkl'; DT = 0.02
COURSES = sys.argv[1].split(',') if len(sys.argv) > 1 else ['room_c0', 'room_rev_c0']
wk = GS.ChainSimWalker(P, 'run', **parse_case('fricE:0.6,1.8,0.4,0.10')); KIN = S.LegKin(wk.env.mj_model)
_cache = {}
def batch_roll(n):
    if n not in _cache:
        _cache[n] = jax.jit(jax.vmap(functools.partial(wk._rollout_chain, n=n, hold_n=0), in_axes=(None, None, None, 0, None)))
    return _cache[n]
def falls_of(o, nb):
    res = []
    for b in range(nb):
        kf = S.fall_index_feet({k: np.asarray(o[k][b]) for k in ('p', 'quat', 'qj')}, KIN)
        res.append(kf)
    return res
NS, NE, IT = 64, 8, 4
for cname in COURSES:
    C = json.load(open(f'courses/{cname}.json')); G = np.asarray(C['goals'], np.float32)
    for rep in range(5):
        st = np.array(C['start'][:3], np.float32); st[2] = math.radians(C['start'][2])
        jr = np.random.default_rng(10_000 + rep); st[:2] += jr.uniform(-0.03, 0.03, 2); st[2] += math.radians(jr.uniform(-3, 3))
        prev = np.concatenate([[st[:2]], G[:-1]]); bud = np.array([GS.goal_budget_steps(np.linalg.norm(g - p), 3.0) for g, p in zip(G, prev)])
        nfull = int(np.ceil((bud.sum() + 10) / 500) * 500)
        o = wk.rollout_chain(G, bud, st, nfull, hold_n=0, seed=rep)
        done = np.where(o['gi'] >= len(G))[0]; end = int(done[0]) if len(done) else nfull
        kf = S.fall_index_feet({k: v[:end] for k, v in o.items()}, S.LegKin(wk.env.mj_model))
        if kf is None or kf < 90: continue
        n = int(np.ceil((kf + 50) / 50) * 50)
        f = batch_roll(n); args = (jnp.asarray(G), jnp.asarray(bud, jnp.int32), jnp.asarray(st), )
        z = np.zeros((2, n, 12), np.float32)
        kb = falls_of(jax.tree.map(np.asarray, f(*args, jnp.asarray(z), jax.random.PRNGKey(rep))), 2)
        print(f'== {cname} rep{rep}: fall at {kf} (batched baseline {kb[0]}), horizon {n} steps', flush=True)
        kf0 = kb[0] if kb[0] is not None else kf
        for lead in (1.2, 0.6, 0.3):
            k0 = kf0 - int(round(lead / DT)); nblk = int(np.ceil((kf0 - k0) / 10))
            for B in (0.03, 0.1):
                rng = np.random.default_rng(rep * 100 + int(lead * 10) + int(B * 1000))
                mu = np.zeros((nblk, 12)); sg = np.full((nblk, 12), B); best = (-1, None)
                for it in range(IT):
                    th = mu[None] + sg[None] * rng.standard_normal((NS, nblk, 12)); th[0] = mu
                    r = np.sqrt(np.mean(th ** 2, axis=(1, 2))); th *= np.minimum(1.0, B / np.maximum(r, 1e-12))[:, None, None]
                    du = np.zeros((NS, n, 12), np.float32)
                    for j in range(nblk):
                        du[:, k0 + 10 * j:min(kf0, k0 + 10 * j + 10)] = th[:, j][:, None]
                    ob = jax.tree.map(np.asarray, f(*args, jnp.asarray(du), jax.random.PRNGKey(rep)))
                    kk = falls_of(ob, NS); sc = np.array([n if x is None else x for x in kk], float)
                    up = ob['quat'][:, -1]; sc += 0.01 * (1 - 2 * (up[:, 1] ** 2 + up[:, 2] ** 2))   # tie-break: more upright at the end
                    el = np.argsort(-sc)[:NE]; mu = th[el].mean(0); sg = th[el].std(0) + 0.1 * B
                    if sc[el[0]] > best[0]: best = (sc[el[0]], kk[el[0]])
                    if best[1] is None: break
                prevented = best[1] is None
                print(f'   lead {lead:.1f} s, bound {B:.2f}: {"PREVENTED" if prevented else "not prevented, latest fall %d (+%.2f s)" % (best[1], (best[1] - kf0) * DT)}', flush=True)
                print('RESULT ' + json.dumps(dict(course=cname, rep=rep, kf=int(kf0), lead=lead, bound=B, prevented=prevented,
                                                  delay_s=None if prevented else round((best[1] - kf0) * DT, 2))), flush=True)
