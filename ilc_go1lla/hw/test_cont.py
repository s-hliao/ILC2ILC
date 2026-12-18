# stub test of walker_node_cont.py's continuous course logic (no robot): walk_chain() is replaced by scripted outcomes
import sys, os, json, threading, time, shutil, types
out = '/tmp/cont_test'; shutil.rmtree(out, ignore_errors=True)
sys.argv = ['walker_node_cont.py', 'cont', out, '--policy', 'policies/goal_A3_ax_A3_motors.npz', '--course', 'courses/foam_c0.json',
            '--max-tries', '3', '--course-pause', '0']
sys.path.insert(0, os.path.expanduser('~/go1_walk/hw')); os.chdir(os.path.expanduser('~/go1_walk/hw'))
import numpy as np
M = __import__('walker_node_cont')
n = object.__new__(M.WalkerNode)
n.lock = threading.Lock(); n.mode = 'stand'; n.course_on = False; n.need_reset = None; n.skip_goal = False; n.reset_ev = threading.Event()
n.pose = (np.array([-0.75, -0.25, 0.3]), np.eye(3), None)
# walk 1: goals 1-3 reached, falls on goal 4 | walk 2: 4 reached, 5 missed (timeout), falls on 6 | walk 3: falls on 6 again
# walk 4: falls on 6 a 3rd time -> 6 MISSED | walk 5: 7 reached, falls on 8 -> operator skips 8 | walk 6: 9..12 reached
script = [([('reached',)] * 3, 3), ([('reached',), ('missed',)], 2), ([], 0), ([], 0), ([('reached',)], 1), ([('reached',)] * 4, None)]
calls = []
def walk_chain(goals_r, goals_w, path, label):
    ev, fall_at = script[len(calls)]; calls.append((label, len(goals_r)))
    open(path, 'w').write('x')
    meta = dict(events=[dict(gi=i, result=e[0], step=10 * i, t=0.2 * i, t_goal=1.5) for i, e in enumerate(ev)])
    if fall_at is not None:
        meta['abort'] = dict(step=99, reason='tilt 50 deg', gi=fall_at)
    n.ctl = types.SimpleNamespace(log=types.SimpleNamespace(meta=meta))
    n.mode = 'walk'
    def end():
        time.sleep(0.05); n.mode = 'damp' if fall_at is not None else 'stand'
    threading.Thread(target=end).start()
n.walk_chain = walk_chain
n.standup = lambda *x, **k: setattr(n, 'mode', 'stand')
th = threading.Thread(target=n.course_cont); th.start()
answers = ['', '', '', '', 'k']
while th.is_alive():
    if n.need_reset is not None and not n.reset_ev.is_set():
        k = answers.pop(0); n.skip_goal = (k == 'k'); n.standup(); n.reset_ev.set()
    time.sleep(0.02)
for c in calls: print(c)
s = json.load(open(out + '/course_summary.json')); print(s['summary']); print(s['status']); print(s['falls'])
