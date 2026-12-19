"""(2026-12-07) PPO_deploy baseline for the goal walker (paper H1: "fewer trials than other interaction-based baselines"; the car / pogo
PPO_deploy arms): PPO fine-tuning of a pretrained walker ON THE DEPLOYMENT ROBOT only -- one fixed --case (zeroshot_cases.parse_case, e.g. a
realistic foam grade foamE:tc,width,damp,d0 or payload2RE), elliptic cones, no randomization, warm start --restore, Brax PPO with the
Playground Go1 config except a SMALL batch so the budget can be read near the hardware budget (default 128 envs x unroll 20 = 2560 env steps
per update ~ 12 one-metre walks; the default config uses 163840 steps ~ 800 walks per update).
Checkpoints ck/params_<envsteps>.pkl at every eval (--evals), scored afterwards by reeval_goalwalk.py --params ck/... on the same case.
Walks = env steps / walk_steps(1 m goal) (goalstage.walk_steps, the stage's walk length).
    python baselines/ppo_deploy_walker.py --case foamE:0.1,0.05,2.0 --restore runs/goalwalk/L_vel2_s0/params.pkl --out runs/ppodep/nom_fitted
"""
import argparse, functools, json, os, sys, time

ap = argparse.ArgumentParser()
ap.add_argument('--case', required=True)
ap.add_argument('--restore', required=True)
ap.add_argument('--variant', default='vel2')
ap.add_argument('--steps', type=int, default=10_240_000)
ap.add_argument('--evals', type=int, default=41)
ap.add_argument('--num-envs', type=int, default=128)
ap.add_argument('--batch-size', type=int, default=32)
ap.add_argument('--minibatches', type=int, default=4)
ap.add_argument('--lr', type=float, default=3e-4)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', required=True)
a = ap.parse_args()

import jax                                                      # noqa: E402
import jax.numpy as jnp                                          # noqa: E402
if not hasattr(jax, 'device_put_replicated'):
    def _put_replicated(x, devices):
        assert len(devices) == 1, 'shim supports one device'
        return jax.tree.map(lambda v: jax.device_put(jnp.expand_dims(jnp.asarray(v), 0), devices[0]), x)
    jax.device_put_replicated = _put_replicated
import mujoco                                                   # noqa: E402
from brax.io import model                                       # noqa: E402
from brax.training.agents.ppo import networks as ppo_networks   # noqa: E402
from brax.training.agents.ppo import train as ppo               # noqa: E402
from mujoco_playground import wrapper                           # noqa: E402
from mujoco_playground.config import locomotion_params          # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ilc_go1lla import goalwalk, walkenv as WE, goalstage as GS   # noqa: E402
from ilc_go1lla.zeroshot_cases import parse_case                           # noqa: E402

case = parse_case(a.case)
case.pop('cone', None)


def mk():
    env = goalwalk.GoalWalker(config=goalwalk.default_config(a.variant))
    mm = WE.perturb_model(env._mjx_model, **case)               # the deployment robot, the same for every env
    env._mjx_model = mm.replace(opt=mm.opt.replace(cone=int(mujoco.mjtCone.mjCONE_ELLIPTIC)))
    env._mj_model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    return env


env, eval_env = mk(), mk()
os.makedirs(os.path.join(a.out, 'ck'), exist_ok=True)
pp = locomotion_params.brax_ppo_config('Go1JoystickFlatTerrain')
pp.num_timesteps, pp.num_evals = a.steps, a.evals
pp.num_envs, pp.batch_size, pp.num_minibatches, pp.learning_rate = a.num_envs, a.batch_size, a.minibatches, a.lr
pp.num_resets_per_eval = 1
nf = pp.network_factory
del pp['network_factory']
WALK = GS.walk_steps([1.0, 0.0])
t0 = time.time()
log = open(os.path.join(a.out, 'progress.jsonl'), 'w')


def progress(step, metrics):
    row = dict(step=int(step), walks=round(int(step) / WALK, 1), wall_s=time.time() - t0,
               reward=float(metrics.get('eval/episode_reward', float('nan'))))
    log.write(json.dumps(row) + '\n'); log.flush(); print(json.dumps(row), flush=True)


def save_ck(step, make_policy, params):
    model.save_params(os.path.join(a.out, 'ck', f'params_{int(step):011d}.pkl'), params)


json.dump(dict(args=vars(a), walk_steps=WALK, steps_per_update=a.batch_size * a.minibatches * 20),
          open(os.path.join(a.out, 'meta_start.json'), 'w'), indent=1)
train_fn = functools.partial(ppo.train, **dict(pp), network_factory=functools.partial(ppo_networks.make_ppo_networks, **nf),
                             progress_fn=progress, policy_params_fn=save_ck, seed=a.seed,
                             restore_params=model.load_params(a.restore))
_, params, _ = train_fn(environment=env, eval_env=eval_env, wrap_env_fn=wrapper.wrap_for_brax_training)
model.save_params(os.path.join(a.out, 'params.pkl'), params)
print('DONE', time.time() - t0, flush=True)
