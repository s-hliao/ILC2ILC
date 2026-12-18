"""Test 11 hardware pick (rule in PASS_RULE.md, registered 20:22): lowest c0+rev mean falls/run over all seeds measured per arm."""
import json, os, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'multi')
def get(f, keys):
    p = os.path.join(R, f)
    if not os.path.exists(p): return {}
    d = json.load(open(p))['policies']; return {k: d[k] for k in keys if k in d}
arms = {
  'A':  [('SW_A_room_c0.json', 'SW_A_room_rev_c0.json', [f'A_s{s}' for s in range(3)])],
  'XA': [('SW_XA_room_c0.json', 'SW_XA_room_rev_c0.json', [f'XA_s{s}' for s in range(3)])],
  'T1': [('A_room_c0.json', 'REF_room_rev_c0.json', [f'FB_s{s}' for s in range(3)]), ('CONF_room_c0.json', 'CONF_room_rev_c0.json', [f'FB_s{s}' for s in (3, 4, 5)])],
  'XF': [('SW_XF_room_c0.json', 'SW_XF_room_rev_c0.json', [f'XF_s{s}' for s in range(3)]), ('SW_XFb_room_c0.json', 'SW_XFb_room_rev_c0.json', [f'XF_s{s}' for s in (3, 4, 5)])],
}
res = {}
for arm, srcs in arms.items():
    c0, rv, g0, gr = [], [], [], []
    for fc, fr, ks in srcs:
        a, b = get(fc, ks), get(fr, ks)
        for k in ks:
            if k in a and k in b:
                c0.append(a[k]['falls_mean']); rv.append(b[k]['falls_mean']); g0.append(a[k]['gpm_mean']); gr.append(b[k]['gpm_mean'])
    if c0:
        res[arm] = np.mean(c0) + np.mean(rv)
        print(f'{arm:3s} seeds {len(c0)} | c0 {np.mean(c0):.2f} ({np.mean(c0)/1.92-1:+.0%}) per-seed {np.round(c0,1).tolist()} | rev {np.mean(rv):.2f} ({np.mean(rv)/2.95-1:+.0%}) '
              f'| gpm c0 {np.mean(g0)/26.67-1:+.0%} rev {np.mean(gr)/24.92-1:+.0%} | c0+rev {res[arm]:.2f}')
    else:
        print(f'{arm:3s} pending')
if res:
    best = min(res, key=res.get); print('lowest c0+rev:', best, f'{res[best]:.2f}', '| within 0.3:', [k for k, v in res.items() if v - res[best] < 0.3])
