#!/usr/bin/env python3
"""
tables.py COMMAND [options]: the pogo stick's result tables.

  hw [ARM ...]          runs/hw/*/summary.json (the first round, one seed): success / falls / RMS apex error (cm) / |speed error| (m/s) over
                        all robots; success inside the DR family (real_nom, real_mass, real_spring) and outside it (real_act, real_offset,
                        real_prog); per-robot success; real trials per robot; positivity (fraction of trial pairs with cos > 0, median cos)
  seeds [GROUP ...]     [--root runs/v3] [--file summary.json]: arms <root>/<name>_s<k><rest>/ grouped by <name><rest>, seeds pooled: success
                        mean over seeds +- seed std; 95 % cluster-bootstrap CI over (robot, goal) clusters (ci.py); inside / outside the DR
                        family; apex and speed errors; real trials. --file summary_test<seed>.json reads a frozen test pass (reeval.py)
  unmodelled            [--suite base | harsh] [--file summary.json | summary_it2.json | summary_it4.json]: the robots with unmodelled dynamics
                        (scheduler_unmod.py; runs/v5, harsh runs/v6): success per robot, CI over the suite, the same arm on real_nom, and
                        paired differences vs ours nominal + 36 trials
  trust ARM ...         the trust-region arms (scheduler_tr.py; runs/v4) after 12 / 24 / 36 trials, per starting network
  compare               paired cluster-bootstrap differences (percentage points, 95 % CI) of the headline arms on the first frozen test pass

(2026-12-18: one file from table.py = hw, table_v3.py = seeds, table_unmod.py = unmodelled, tr_table.py = trust, compare_test.py = compare.)
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import pogo_paths                               # noqa: E402
import ci                                       # noqa: E402

HERE = pogo_paths.ROOT
IN_FAM, OUT_FAM = ('real_nom', 'real_mass', 'real_spring'), ('real_act', 'real_offset', 'real_prog')
ROB = IN_FAM + OUT_FAM


# ---- hw ---------------------------------------------------------------------------------------------------------------
def load(arm):
    f = os.path.join(HERE, 'runs/hw', arm, 'summary.json')
    if not os.path.exists(f):
        return None
    s = json.load(open(f))
    if not isinstance(s.get('runs'), dict) and isinstance(s.get('per_run'), dict):   # ppo_real.py's layout
        s['runs'] = s['per_run']
    return s


def hw_row(arm, s):
    ev = s['eval']
    rs = [r for r in ROB if r in ev]
    allm = [m for r in rs for m in s['runs'][r]]
    ok = [m for m in allm if not m['failed']]
    sr = lambda group: np.mean([ev[r]['success'] for r in group if r in ev]) * 100 if any(r in ev for r in group) else np.nan
    pos = [q['cos'] for r in rs for q in s.get('positivity', {}).get(r, [])]
    tr = s.get('real_trials', {})
    return dict(arm=arm, success=100 * np.mean([m['success'] for m in allm]), fail=100 * np.mean([m['failed'] for m in allm]),
                apex=100 * np.mean([m['rms_apex'] for m in ok if m['rms_apex'] is not None]) if ok else np.nan,
                verr=np.mean([abs(m['v_err']) for m in ok if m['v_err'] is not None]) if ok else np.nan,
                infam=sr(IN_FAM), outfam=sr(OUT_FAM), per={r: 100 * ev[r]['success'] for r in rs},
                trials=int(np.mean([tr.get(r, 0) for r in rs])) if rs else 0,
                pos=(100 * np.mean(np.array(pos) > 0), np.median(pos)) if pos else None, n=len(allm))


def hw(a):
    arms = a.arms or sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(os.path.join(HERE, 'runs/hw/*/summary.json')))
    hdr = f'{"arm":<26}| succ% | fall% | apex cm | |dv| m/s | in-DR% | out-DR% | ' + ' | '.join(r[5:9] for r in ROB) + ' | trials | pos% cos'
    print(hdr)
    print('-' * len(hdr))
    for arm in arms:
        s = load(arm)
        if s is None or 'eval' not in s:
            continue
        q = hw_row(arm, s)
        per = ' | '.join(f'{q["per"].get(r, np.nan):4.0f}' for r in ROB)
        pos = f'{q["pos"][0]:4.0f} {q["pos"][1]:+.2f}' if q['pos'] else '   -'
        print(f'{arm:<26}| {q["success"]:5.1f} | {q["fail"]:5.1f} | {q["apex"]:7.2f} | {q["verr"]:8.3f} | {q["infam"]:6.1f} | '
              f'{q["outfam"]:7.1f} | {per} | {q["trials"]:6d} | {pos}')


# ---- seeds ------------------------------------------------------------------------------------------------------------
def groups(root, fname):
    out = {}
    for f in sorted(glob.glob(os.path.join(HERE, root, '*', fname)) + glob.glob(os.path.join(HERE, root, '*', 'it*', fname))):
        dd = os.path.dirname(f)
        arm = os.path.basename(dd)
        if arm.startswith('it') and arm[2:].isdigit():                  # a saved checkpoint of a curve run
            arm = f'{os.path.basename(os.path.dirname(dd))}_{arm}'
        g = re.sub(r'_s\d+', '', arm, count=1)
        s = json.load(open(f))
        if 'eval' not in s:
            continue
        if not isinstance(s.get('runs'), dict) and isinstance(s.get('per_run'), dict):
            s['runs'] = s['per_run']
        out.setdefault(g, []).append((arm, s))
    return out


def seeds_row(ss):
    succ = [np.mean([m['success'] for r in s['runs'] for m in s['runs'][r]]) for _, s in ss]
    m, lo, hi = ci.cluster_ci([s for _, s in ss])
    allm = [m_ for _, s in ss for r in s['runs'] for m_ in s['runs'][r]]
    ok = [q for q in allm if not q['failed']]
    fam = lambda grp: 100 * np.mean([q['success'] for _, s in ss for r in grp if r in s['runs'] for q in s['runs'][r]])
    tr = [np.mean(list(s.get('real_trials', {}).values()) or [0]) for _, s in ss]
    return dict(n=len(ss), mean=100 * np.mean(succ), sd=100 * np.std(succ), lo=100 * lo, hi=100 * hi, infam=fam(IN_FAM),
                outfam=fam(OUT_FAM), apex=100 * np.mean([q['rms_apex'] for q in ok if q['rms_apex'] is not None]) if ok else np.nan,
                verr=np.mean([abs(q['v_err']) for q in ok if q['v_err'] is not None]) if ok else np.nan,
                trials=int(np.mean(tr)), seeds=[round(100 * x) for x in succ])


def seeds(a):
    root, fname, want = a.root, a.file, a.arms
    gs = groups(root, fname)
    print(f'{root} / {fname}')
    hdr = f'{"arm":<28}| seeds | succ% mean+-sd | 95% CI       | in-DR% | out-DR% | apex cm | |dv| m/s | trials | per seed'
    print(hdr)
    print('-' * len(hdr))
    for g in (want or sorted(gs)):
        if g not in gs:
            continue
        q = seeds_row(gs[g])
        print(f'{g:<28}| {q["n"]:5d} | {q["mean"]:5.1f} +- {q["sd"]:4.1f} | [{q["lo"]:4.1f}, {q["hi"]:5.1f}] | {q["infam"]:6.1f} | '
              f'{q["outfam"]:7.1f} | {q["apex"]:7.2f} | {q["verr"]:8.3f} | {q["trials"]:6d} | {q["seeds"]}')


# ---- unmodelled -------------------------------------------------------------------------------------------------------
def unmodelled_arms(V, TAG):
    return [  # label, suite run (per seed), real_nom reference run (per seed)
        ('ours nominal, zero-shot', f'{V}/nomzs_s{{s}}', 'v3/nom_s{s}_zs'),
        ('ours nominal + 36 trials', f'{V}/nomhw36_s{{s}}', 'v4/fix10_nom_s{s}'),
        ('PPO+DR, zero-shot', f'{V}/ppo_{TAG}_s{{s}}_ep0', 'v3/ppo_dr_s{s}_zs'),
        ('PPO+DR + ours 36 trials', f'{V}/ppodrhw36_s{{s}}', 'v4/fix10_ppo_dr_s{s}'),
        ('RMA (fixed, rmaR1)', f'{V}/rmaR1_s{{s}}_zs', 'v3/rmaR1_s{s}_zs'),
        ('FADA (fixed, F2), zero-shot', f'{V}/fadaF2_s{{s}}_zs', 'v3/fadaF2_s{s}_zs'),
        ('FADA (fixed, F2) + 24 trials', f'{V}/fadaF2_s{{s}}_hw24', 'v3/fadaF2_s{s}_hw24'),
        ('PPO on the robots, 48 trials', f'{V}/ppo_{TAG}_s{{s}}_ep48', 'v3/ppo_s{s}_ep48'),
    ]


def load_pat(pat, robots, fname):
    out = []
    for s in (0, 1, 2):
        d = os.path.join(HERE, 'runs', pat.format(s=s))
        f = os.path.join(d, fname if os.path.basename(pat.format(s=s)).startswith(('nomhw', 'ppodrhw', 'fix10')) else 'summary.json')
        if not os.path.exists(f):
            continue
        j = json.load(open(f))
        runs = j['runs'] if isinstance(j.get('runs'), dict) else j['per_run']
        out.append({'runs': {r: runs[r] for r in robots if r in runs}})
    return out


def succ(ss, r):
    v = [m['success'] for s in ss for m in s['runs'].get(r, [])]
    return 100 * np.mean(v) if v else np.nan


def unmodelled(a):
    import real_pogo as rp
    fname = a.file
    UNM, V, TAG = (rp.HARSH_ROBOTS, 'v6', 'harsh') if a.suite == 'harsh' else (rp.UNMODELLED_ROBOTS, 'v5', 'unm')
    hdr = f'{"arm":<30}| ' + ' | '.join(f'{r[5:]:>7}' for r in UNM) + f' | {len(UNM)} unmodelled [95% CI]  | real_nom [95% CI]      | seeds'
    print(f'success % (validation goals, 8 goals x 4 drops per robot, 3 seeds pooled); hw arms read {fname}')
    print(hdr)
    print('-' * len(hdr))
    data = {}
    for lab, pat, ref in unmodelled_arms(V, TAG):
        ss = load_pat(pat, UNM, fname)
        rs = load_pat(ref, ['real_nom'], 'summary.json')
        data[lab] = ss
        if not ss:
            print(f'{lab:<30}| (missing)')
            continue
        m, lo, hi = ci.cluster_ci(ss)
        mr, lor, hir = ci.cluster_ci(rs) if rs else (np.nan,) * 3
        print(f'{lab:<30}| ' + ' | '.join(f'{succ(ss, r):7.1f}' for r in UNM) +
              f' | {100 * m:5.1f} [{100 * lo:5.1f}, {100 * hi:5.1f}] | {100 * mr:5.1f} [{100 * lor:5.1f}, {100 * hir:5.1f}] | {len(ss)}')
    print(f'\npaired difference (row - ours nominal + 36), (robot, goal) clusters over the {len(UNM)} unmodelled robots:')
    base = data.get('ours nominal + 36 trials')
    for lab, ss in data.items():
        if ss and base and lab != 'ours nominal + 36 trials':
            d, lo, hi = ci.paired_ci(ss, base)
            per = ' '.join(f'{r[5:]} {succ(ss, r) - succ(base, r):+.0f}' for r in UNM)
            print(f'  {lab:<30} {100 * d:+6.1f} [{100 * lo:+6.1f}, {100 * hi:+6.1f}]   per robot: {per}')


# ---- trust ------------------------------------------------------------------------------------------------------------
def trust(a):
    def get(arm, net, f):
        ps = [os.path.join(HERE, 'runs/v4', f'{arm}_{net}_s{s}', f) for s in (0, 1, 2)]
        return [json.load(open(p)) for p in ps if os.path.exists(p)]

    for net in ('nom', 'drLK20', 'ppo_dr'):
        print(f'== {net}')
        for arm in a.arms:
            row = []
            for f in ('summary_it2.json', 'summary_it4.json', 'summary.json'):
                ss = get(arm, net, f)
                if not ss:
                    row.append('   -    ')
                    continue
                m, lo, hi = ci.cluster_ci(ss)
                row.append(f'{100*m:5.1f} [{100*lo:4.0f},{100*hi:4.0f}]')
            full = get(arm, net, 'summary.json')
            per_seed = [round(100*np.mean([v['success'] for v in d['eval'].values()])) for d in full]
            rhos = [q['rho'] for d in full for r in d.get('tr', {}) for q in d['tr'][r]]
            rb = np.mean([sum(len(v) for v in d['rollbacks'].values()) for d in full]) if full else np.nan
            re_ = [q['realized'] for d in full for r in d['realize'] for q in d['realize'][r]]
            print(f'  {arm:10s} @12 {row[0]}  @24 {row[1]}  @36 {row[2]}  seeds {per_seed}  rho med '
                  f'{np.median(rhos) if rhos else float("nan"):.2f}  rollbacks/run {rb:.1f}  realized {np.median(re_) if re_ else float("nan"):.2f}')


# ---- compare ----------------------------------------------------------------------------------------------------------
COMPARE = {
    'ours nominal @36': 'nom_s{s}_curve/it6', 'ours nominal @24': 'nom_s{s}_curve/it4',
    'ours+DR @24': 'drLK20_s{s}_curve/it4', 'ours+DR @36': 'drLK20_s{s}_curve/it6',
    'PPO+DR + stage @36': 'ppo_dr_s{s}_curve/it6', 'PPO+DR zs': 'ppo_dr_s{s}_zs',
    'RMA (fixed) zs': 'rmaR1_s{s}_zs', 'FADA @24': 'fadaF2_s{s}_hw24',
    'PPO on robots @48': 'ppo_s{s}_ep48', 'PPO on robots @384': 'ppo_s{s}_ep384',
}
PAIRS = [('ours nominal @36', 'PPO+DR zs'), ('ours nominal @36', 'RMA (fixed) zs'), ('ours nominal @24', 'FADA @24'),
         ('ours nominal @36', 'PPO on robots @48'), ('ours nominal @36', 'PPO on robots @384'),
         ('ours+DR @24', 'PPO+DR zs'), ('ours+DR @36', 'ours nominal @36'), ('PPO+DR + stage @36', 'RMA (fixed) zs'),
         ('PPO+DR + stage @36', 'ours nominal @36'), ('FADA @24', 'PPO+DR zs')]


def compare(a):
    ss = {n: [json.load(open(os.path.join(HERE, 'runs/v3', pat.format(s=s), 'summary_test.json'))) for s in (0, 1, 2)]
          for n, pat in COMPARE.items()}
    for x, y in PAIRS:
        d, lo, hi = ci.paired_ci(ss[x], ss[y])
        print(f'{x:>20s} - {y:<20s} {100 * d:+6.1f} pts [{100 * lo:+6.1f}, {100 * hi:+6.1f}]' + ('' if lo <= 0 <= hi else '  *'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True, metavar='COMMAND')
    p = sub.add_parser('hw')
    p.add_argument('arms', nargs='*')
    p = sub.add_parser('seeds')
    p.add_argument('arms', nargs='*')
    p.add_argument('--root', default='runs/v3')
    p.add_argument('--file', default='summary.json')
    p = sub.add_parser('unmodelled')
    p.add_argument('--suite', choices=('base', 'harsh'), default='base')
    p.add_argument('--file', default='summary.json')
    p = sub.add_parser('trust')
    p.add_argument('arms', nargs='+')
    sub.add_parser('compare')
    old = {'table.py': ['hw'], 'table_v3.py': ['seeds'], 'table_unmod.py': ['unmodelled'], 'tr_table.py': ['trust'],
           'compare_test.py': ['compare']}.get(os.path.basename(sys.argv[0]), [])       # started through a link with the old name
    a = ap.parse_args(old + sys.argv[1:])
    dict(hw=hw, seeds=seeds, unmodelled=unmodelled, trust=trust, compare=compare)[a.command](a)


if __name__ == '__main__':
    main()
