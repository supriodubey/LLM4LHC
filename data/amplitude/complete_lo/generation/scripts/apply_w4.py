#!/usr/bin/env python3
"""Applies the check-only rule to parton/standard_versions.json (data/amplitude/complete_lo/README.md): a variant
trains only if at least 1% of the rows it shares with its standard have |ln(M_variant/M_standard)| > 0.05. Otherwise
it is check-only: never trained, used after training to test that both prompts give the same prediction.

Per process it splits training_variants into training_variants and check_only_variants and adds variant_stats; the
file gets a w4_rule record (rule, thresholds, counts). The statistics come from w4/w4_rule.json (diag/w4_rule.py).
Keeps a backup, parton/standard_versions.pre_w4.json, and refuses to run twice or on a statistics file with another
variant set.

Usage: COMPLETE_LO_ROOT=ROOT apply_w4.py, with ROOT the dataset root. Stage w4, after diag/w4_rule.py and before
check_standard_versions.py (data/amplitude/complete_lo/generation/README.md).
"""
import json, os, shutil
NW = os.environ["COMPLETE_LO_ROOT"]
sp = f"{NW}/parton/standard_versions.json"
bk = f"{NW}/parton/standard_versions.pre_w4.json"
w = json.load(open(f"{NW}/w4/w4_rule.json"))
sv = json.load(open(sp))
if "w4_rule" in sv:
    raise SystemExit("already applied")
st = w["variants"]
listed = {v for e in sv["processes"].values() for v in e.get("training_variants", [])}
if listed != set(st):
    raise SystemExit(f"variant sets differ: {len(listed ^ set(st))}")
if not os.path.exists(bk):
    shutil.copy2(sp, bk)
n = {"training": 0, "check_only": 0}
for p, e in sv["processes"].items():
    tv = e.get("training_variants")
    if tv is None:
        continue
    e["training_variants"] = sorted(v for v in tv if st[v]["role"] == "training")
    e["check_only_variants"] = sorted(v for v in tv if st[v]["role"] == "check_only")
    e["variant_stats"] = {v: {k: st[v][k] for k in ("frac_abslog_gt_0p05", "median_abslog", "p99_abslog",
                                                     "sigma_variant_over_standard", "rows", "role")} for v in sorted(tv)}
    n["training"] += len(e["training_variants"]); n["check_only"] += len(e["check_only_variants"])
sv["w4_rule"] = dict(
    rule="a variant is trained only if frac(|ln(M_variant/M_standard)| > threshold_abslog) >= min_fraction over its "
         "shared rows (running alpha_s cross targets); otherwise it is check only (never trained; used to test that "
         "both prompts give the same prediction)",
    threshold_abslog=w["threshold_abslog"], min_fraction=w["min_fraction"], decided="before training, from data only",
    statistics_file="w4/w4_rule.json", backup="parton/standard_versions.pre_w4.json", counts=n)
tmp = sp + ".tmp"
json.dump(sv, open(tmp, "w"), indent=1)
os.replace(tmp, sp)
print("applied", n)
