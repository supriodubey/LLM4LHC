# Applies the check-only rule to every variant that parton/standard_versions.json lists as a training variant: a
# variant trains only if at least 1% of the rows it shares with its standard have |ln(M_variant/M_standard)| > 0.05;
# otherwise it is check-only. Writes $COMPLETE_LO_ROOT/w4/w4_rule.json (per variant: the fraction, quantiles, sigma
# ratio and role) and prints counts and consistency checks; changes no dataset file. Run as a script, without
# arguments, by the stage w4 (repro/run_stage.sh) after w4_stats.py; scripts/apply_w4.py then writes the roles into
# parton/standard_versions.json. "W4" names the check-only rule (stage w4, folder w4/).
# The docstring below is written into w4_rule.json (a frozen file: its sha256 is in
# parton/standard_versions.FROZEN.txt) as its "description".
"""Check-only rule (read-only; writes only $COMPLETE_LO_ROOT/w4/w4_rule.json): a variant is trained only if at least
1% of its shared rows have |ln(M_variant/M_standard)| > 0.05; otherwise it is check-only. Every variant is compared
with its own standard on the shared rows (extra/cross_targets/<parent>.npy, running alpha_s column layout per
catalog_variants): family a photon/zboson/honly vs the parent (stored, all diagrams); family b parent (default class)
and __ew vs __all. Data only; no target or file of the dataset is changed."""
import json, os
import numpy as np
NW = os.environ["COMPLETE_LO_ROOT"]
THR, FRAC = 0.05, 0.01
cat = json.load(open(f"{NW}/extra/catalog_variants.json"))
sv = json.load(open(f"{NW}/parton/standard_versions.json"))["processes"]
res, bad = {}, []
for p, e in sv.items():
    tv = e.get("training_variants", [])
    if not tv:
        continue
    std = e["standard"]
    cols = cat[p]["cross_target_columns"]
    ct = np.load(f"{NW}/extra/cross_targets/{p}.npy", mmap_mode="r")
    S = np.array(ct[:, cols.index(std)])
    for v in tv:
        if v not in cols:
            bad.append((p, v, "no column")); continue
        V = np.array(ct[:, cols.index(v)])
        ok = np.isfinite(V) & np.isfinite(S) & (V > 0) & (S > 0)
        if not ok.all():
            bad.append((p, v, f"{int((~ok).sum())} non-positive/non-finite rows"))
        lr = np.abs(np.log(V[ok] / S[ok]))
        f = float(np.mean(lr > THR))
        res[v] = dict(process=p, standard=std, family=cat[v]["family"], version=cat[v]["version"], rows=int(ok.sum()),
                      frac_abslog_gt_0p05=f, median_abslog=float(np.median(lr)), p99_abslog=float(np.quantile(lr, 0.99)),
                      sigma_variant_over_standard=float(np.mean(V[ok] / S[ok])), role="training" if f >= FRAC else "check_only")
os.makedirs(f"{NW}/w4", exist_ok=True)
json.dump(dict(description=__doc__, threshold_abslog=THR, min_fraction=FRAC, variants=res, problems=bad),
          open(f"{NW}/w4/w4_rule.json", "w"), indent=1)
from collections import Counter
c = Counter((r["family"], r["version"], r["role"]) for r in res.values())
for k in sorted(c): print(k, c[k])
print("problems:", len(bad), bad[:10])
w4 = set(json.load(open(f"{NW}/w4/w4_stats.json"))["weak_all_versions"])
co_par = {r["process"] for r in res.values() if r["version"] == "parent" and r["role"] == "check_only"}
print("family-b parent check_only == earlier 197 weak:", co_par == w4, len(co_par))
near = sorted(((r["frac_abslog_gt_0p05"], v) for v, r in res.items() if 0.005 <= r["frac_abslog_gt_0p05"] < 0.02))
print("near threshold (0.5%-2%):", len(near), near[:20])
for (fa, ve) in sorted({(r["family"], r["version"]) for r in res.values()}):
    fr = np.array([r["frac_abslog_gt_0p05"] for r in res.values() if (r["family"], r["version"]) == (fa, ve)])
    print(fa, ve, "frac quantiles 0/10/50/90/100%:", np.round(np.quantile(fr, [0, .1, .5, .9, 1]), 4))
co_ew = sorted(v for v, r in res.items() if r["version"] == "ew" and r["role"] == "check_only")
print("ew check_only:", len(co_ew), co_ew[:30])
co_a = sorted(v for v, r in res.items() if r["family"] == "a" and r["role"] == "check_only")
print("family a check_only:", len(co_a), co_a[:30])
