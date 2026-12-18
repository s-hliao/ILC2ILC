# Anchor test decision rule (CAR_CAMPAIGN_1206.md "Anchor test", written before the runs)
import json, numpy as np
from scipy.stats import binomtest
A = "/tmp/claude-1009/-home-henry-ilc-ws/7d0b8e2b-7de4-4a0e-8e5f-5066c296f188/scratchpad/"
def load(d, f="sb_practised_runs.json", track=None):
    e = json.load(open(A + d + "/" + f))
    out = {}
    for t, v in e.items():
        if track and t != track: continue
        for k, cars in v.items():
            out.setdefault(int(k), {}).update({(t, c): r for c, r in cars.items()})
    return out
def arm(dirs, f="sb_practised_runs.json", maxit=8):
    E = [load(d, f) for d in dirs]
    its = sorted(k for k in set.intersection(*[set(e) for e in E]) if k <= maxit)
    P = {k: np.mean([v["score_comb"] for e in E for v in e[k].values()]) for k in its}
    sp = {k: sum(r["fail"] > 0 for e in E for v in e[k].values() for r in v["runs"]) for k in its}
    return dict(E=E, P=P, its=its, best=min(its, key=lambda k: P[k]), sp=sp)
def pct(a, k): return (a["P"][k] / a["P"][0] - 1) * 100
def sign(a, ka, b, kb):
    w = l = 0
    for ea, eb in zip(a["E"], b["E"]):
        for c in ea[0]:
            ra = ea[ka][c]["score_comb"] / ea[0][c]["score_comb"]; rb = eb[kb][c]["score_comb"] / eb[0][c]["score_comb"]
            w += ra < rb; l += ra > rb
    return w, l, binomtest(w, w + l).pvalue
seeds = range(3)
P = {"PPO+DR": {"square2fast": ([f"anc/anc16_freePPON_s{s}" for s in seeds], [f"anc/noanc16_freePPON_s{s}" for s in seeds]),
                "ethzmobil43": ([f"trk/trk_ethzmobil43_freePPON_s{s}" for s in seeds], [f"anc/noanctrk_ethz_freePPON_s{s}" for s in seeds]),
                "fig8R165": ([f"trk/trk_mocap_fig8R165_freePPON_s{s}" for s in seeds], [f"anc/noanctrk_fig8_freePPON_s{s}" for s in seeds])},
     "RMA": {"square2fast": ([f"anc/mainhold_rmaN_s{s}" for s in seeds], [f"anc/noanc_rmaN_s{s}" for s in seeds]),
             "ethzmobil43": ([f"trk/trk_ethzmobil43_rmaN_s{s}" for s in seeds], [f"anc/noanctrk_ethz_rmaN_s{s}" for s in seeds]),
             "fig8R165": ([f"trk/trk_mocap_fig8R165_rmaN_s{s}" for s in seeds], [f"anc/noanctrk_fig8_rmaN_s{s}" for s in seeds])}}
verdict = {}
for net, tracks in P.items():
    print(f"=== {net}  (a) practised, best iteration within 0-8; diff = no-anchor minus anchor, points of own zero-shot")
    wins = worse = 0; pick = {}
    for tr, (da, dn) in tracks.items():
        a, n = arm(da), arm(dn)
        d = pct(n, n["best"]) - pct(a, a["best"])
        w, l, p = sign(n, n["best"], a, a["best"])
        win = d < -5 and p < 0.05 and w > l; bad = d > 5 and l > w
        wins += win; worse += bad; pick[tr] = (a["best"], n["best"])
        print(f"  {tr:12s} anchor {pct(a,a['best']):+6.1f}% (it {a['best']}, spin {a['sp'][a['best']]}) | no anchor {pct(n,n['best']):+6.1f}% (it {n['best']}, spin {n['sp'][n['best']]})"
              f" | diff {d:+5.1f} pts, no-anchor better on {w} / worse {l}, p={p:.2g} {'WIN' if win else ''}{'WORSE' if bad else ''}")
    ok_a = wins >= 2 and worse == 0
    print(f"  (a) {'HOLDS' if ok_a else 'FAILS'}: no-anchor wins {wins}/3, worse on {worse}")
    da, dn = tracks["square2fast"]
    a, n = arm(da, "sb_heldout_runs.json", 8), arm(dn, "sb_heldout_runs.json", 8)
    ka, kn = pick["square2fast"]
    nearest = lambda k, its: max(i for i in its if i <= k)
    ka2, kn2 = nearest(ka, a["its"]), nearest(kn, n["its"])
    d = (n["P"][kn2] - a["P"][ka2]) / a["P"][0] * 100
    print(f"  (b) held-out (4 tracks, 2 laps): anchor zs {a['P'][0]:.3f}; anchor it{ka2} {pct(a,ka2):+.1f}% spin {a['sp'][ka2]} | no anchor it{kn2} {pct(n,kn2):+.1f}% spin {n['sp'][kn2]}"
          f" | no-anchor minus anchor {d:+.1f} pts of anchor zs")
    print("      held-out per iteration  anchor:", {k: round(pct(a, k), 1) for k in a["its"]}, " no anchor:", {k: round(pct(n, k), 1) for k in n["its"]})
    print("      spin-outs per iteration anchor:", a["sp"], " no anchor:", n["sp"])
    ok_b = d <= 5 and n["sp"][kn2] <= a["sp"][ka2]
    print(f"  (b) {'HOLDS' if ok_b else 'FAILS'}")
    ok_c = True
    if net == "PPO+DR":
        a16, n16 = arm(da, maxit=16), arm(dn, maxit=16)
        best = min(n16["P"].values())
        r = (n16["P"][16] / best - 1) * 100
        ok_c = r <= 10 and n16["sp"][16] <= a16["sp"][16]
        print(f"  (c) 16 its practised: anchor it16 {pct(a16,16):+.1f}% (best {pct(a16,a16['best']):+.1f}% it {a16['best']}), spin {a16['sp'][16]} |"
              f" no anchor it16 {pct(n16,16):+.1f}% (best {pct(n16,n16['best']):+.1f}% it {n16['best']}), it16 is {r:.1f}% above its best, spin {n16['sp'][16]}")
        print("      practised per it anchor:", {k: round(pct(a16, k), 1) for k in a16["its"]}); print("      practised per it no anc:", {k: round(pct(n16, k), 1) for k in n16["its"]})
        ah, nh = arm(da, "sb_heldout_runs.json", 16), arm(dn, "sb_heldout_runs.json", 16)
        print("      held-out per it anchor:", {k: round(pct(ah, k), 1) for k in ah["its"]}, "spin", ah["sp"]); print("      held-out per it no anc:", {k: round(pct(nh, k), 1) for k in nh["its"]}, "spin", nh["sp"])
        print(f"  (c) {'HOLDS' if ok_c else 'FAILS'}")
    verdict[net] = (ok_a, ok_b, ok_c)
print("VERDICT", verdict, "-> DROP the anchor" if all(all(v) for v in verdict.values()) else "-> KEEP the anchor")
# reproducibility: anc16 its 0-8 vs mainhold_freePPON (same config, 8 its)
a, m = arm(P["PPO+DR"]["square2fast"][0]), arm([f"ubehold/mainhold_freePPON_s{s}" for s in seeds])
print(f"repro: anc16 its0-8 best {pct(a,a['best']):+.1f}% it{a['best']} vs mainhold_freePPON {pct(m,m['best']):+.1f}% it{m['best']}")
