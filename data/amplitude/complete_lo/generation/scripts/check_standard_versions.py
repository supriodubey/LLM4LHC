#!/usr/bin/env python3
"""Checks parton/standard_versions.json after apply_w4.py, independently of w4/w4_rule.json (not read): recomputes
from extra/cross_targets every variant's fraction of rows with |ln(M_variant/M_standard)| above the threshold, and the
role it gives (training or check-only). Also checks that each process's training and check-only variants partition
its list in the backup (parton/standard_versions.pre_w4.json) with all other fields unchanged, that no held-out
process or variant is listed, that every variant has a registry id and a folder, and the counts. Exits 1 on any error.

Usage: COMPLETE_LO_ROOT=ROOT check_standard_versions.py, with ROOT the dataset root. Stage w4, after apply_w4.py
(data/amplitude/complete_lo/generation/README.md).
"""
import json, os
import numpy as np
NW = os.environ["COMPLETE_LO_ROOT"]
sv = json.load(open(f"{NW}/parton/standard_versions.json"))
bk = json.load(open(f"{NW}/parton/standard_versions.pre_w4.json"))
cat = json.load(open(f"{NW}/extra/catalog_variants.json"))
reg = {e["folder"] for e in json.load(open(f"{NW}/parton/metadata/processes.json"))["processes"]}
sp = json.load(open(f"{NW}/parton/test_split.json"))
held = {f for g in sp["interpolation"] + sp["extrapolation"] for f in g["folders"]}
ev = json.load(open(f"{NW}/parton/test_split_eval.json"))
held_eval = {f for k, gs in ev.items() if isinstance(gs, list) for g in gs if isinstance(g, dict) for f in g.get("folders", [])}
thr, mf = sv["w4_rule"]["threshold_abslog"], sv["w4_rule"]["min_fraction"]
err = []
if set(bk["processes"]) != set(sv["processes"]):
    err.append("process set changed")
nt = nc = 0
for p, e in sv["processes"].items():
    b = bk["processes"][p]
    for k in b:
        if k != "training_variants" and b[k] != e[k]:
            err.append(f"{p}: field {k} changed")
    if not b.get("training_variants"):
        if e.get("training_variants") or e.get("check_only_variants"):
            err.append(f"{p}: variants added")
        continue
    tv, co = e["training_variants"], e["check_only_variants"]
    if set(tv) & set(co) or set(tv) | set(co) != set(b["training_variants"]):
        err.append(f"{p}: split is not a partition of the old list")
    std = e["standard"]
    cols = cat[p]["cross_target_columns"]
    ct = np.load(f"{NW}/extra/cross_targets/{p}.npy", mmap_mode="r")
    S = np.array(ct[:, cols.index(std)])
    for v in tv + co:
        if v in held or v in held_eval or p in held:
            err.append(f"{v}: held out but listed")
        if v not in reg or not os.path.isdir(f"{NW}/processes/{v}"):
            err.append(f"{v}: no registry id or folder")
        V = np.array(ct[:, cols.index(v)])
        fr = float(np.mean(np.abs(np.log(V / S)) > thr))
        want = "training" if fr >= mf else "check_only"
        got = "training" if v in tv else "check_only"
        if want != got or abs(fr - e["variant_stats"][v]["frac_abslog_gt_0p05"]) > 1e-12:
            err.append(f"{v}: recomputed {fr} -> {want}, file says {got}")
    nt += len(tv); nc += len(co)
if {"training": nt, "check_only": nc} != sv["w4_rule"]["counts"]:
    err.append("counts differ")
print(f"training {nt}, check_only {nc}, errors {len(err)}")
for x in err[:30]:
    print("ERROR", x)
raise SystemExit(1 if err else 0)
