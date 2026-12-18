"""Test 6 scorer (rule in PASS_RULE.md, registered 16:50 before results). Zero-shot reference: c0 1.92, rev 2.95 falls/run;
gpm: c0 26.67, rev 24.92 (means of the earlier zero-shot measurements)."""
import json, os, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'multi')
ZS = dict(room_c0=(1.92, 26.67), room_rev_c0=(2.95, 24.92))
rows = []
for arm in ['A', 'B', 'BF', 'C', 'D', 'E', 'H', 'G', 'XD', 'XA', 'XV', 'AV', 'AV2', 'AL', 'S', 'CW', 'CA', 'FR', 'FRF', 'FRX', 'ST', 'STX', 'CPA', 'SA', 'SCP', 'SXA', 'SXCP']:
    res = {}
    for c in ZS:
        f = os.path.join(R, f'SW_{arm}_{c}.json')
        if os.path.exists(f):
            res[c] = json.load(open(f))['policies']
    if len(res) < 2:
        print(f'{arm:3s} pending ({list(res)})'); continue
    c0 = [res['room_c0'][f'{arm}_s{s}'] for s in range(3)]; rv = [res['room_rev_c0'][f'{arm}_s{s}'] for s in range(3)]
    m0 = np.mean([x['falls_mean'] for x in c0]); mr = np.mean([x['falls_mean'] for x in rv])
    ga = all(x['falls_mean'] + x['falls_ci95'] < ZS['room_c0'][0] for x in c0)
    g0 = np.mean([x['gpm_mean'] for x in c0]) / ZS['room_c0'][1] - 1; gr = np.mean([x['gpm_mean'] for x in rv]) / ZS['room_rev_c0'][1] - 1
    a_ok = m0 <= 0.5 * ZS['room_c0'][0] and ga; b_ok = mr <= ZS['room_rev_c0'][0]; c_ok = g0 >= -0.10 and gr >= -0.10
    print(f"{arm:3s} c0 {' / '.join(f'{x['falls_mean']:.1f}+-{x['falls_ci95']:.2f}' for x in c0)} mean {m0:.2f} ({m0/1.92-1:+.0%}) | "
          f"rev {' / '.join(f'{x['falls_mean']:.1f}' for x in rv)} mean {mr:.2f} ({mr/2.95-1:+.0%}) | gpm c0 {g0:+.0%} rev {gr:+.0%} | "
          f"(a){'Y' if a_ok else 'n'} (b){'Y' if b_ok else 'n'} (c){'Y' if c_ok else 'n'} -> {'PASS' if a_ok and b_ok and c_ok else 'fail'} | c0+rev {m0+mr:.2f}")
