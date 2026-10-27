# Compares each family-b parent (the default coupling-order class) with its standard <f>__all on the shared pool rows
# (extra/cross_targets/<f>.npy): the fraction of rows with |ln(M_parent/M_all)| > 0.05, quantiles of that |ln|, and
# sigma_parent/sigma_all by importance weighting. Processes with a fraction below 1% are listed as weak_all_versions.
# Writes $COMPLETE_LO_ROOT/w4/w4_stats.json and prints summaries; changes no dataset file. Run as a script, without
# arguments, by the stage w4 (repro/run_stage.sh) before w4_rule.py, which compares its check-only parents with this
# list. "W4" names the check-only rule (stage w4, folder w4/).
# The docstring below is written into w4_stats.json as its "description".
"""Family-b parent vs __all on the shared pool (read-only; writes only $COMPLETE_LO_ROOT/w4/).
Events: the pool is generated with the `all` line, so rows follow PDF x |M|^2_all (within cuts); parent, ew and all are
evaluated on the same rows (extra/cross_targets/<parent>.npy, columns per catalog_variants). sigma_parent/sigma_all is
estimated by importance weighting: mean over pool rows of M_parent/M_all (same cuts, same PDFs, running alpha_s)."""
import json, os
import numpy as np
NW = os.environ["COMPLETE_LO_ROOT"]
cat = json.load(open(f"{NW}/extra/catalog_variants.json"))
fam = json.load(open(f"{NW}/design/families_stepA.json"))
out = {}
for f in fam["family_b"]:
    cols = cat[f]["cross_target_columns"]
    ct = np.load(f"{NW}/extra/cross_targets/{f}.npy", mmap_mode="r")
    P = np.array(ct[:, cols.index(f)]); A = np.array(ct[:, cols.index(f + "__all")])
    lr = np.abs(np.log(A / P))
    r = P / A
    ck = json.load(open(f"{NW}/extra/checks/{f}.json"))["checks"]
    out[f] = dict(rows=int(len(P)), frac_abslog_gt_0p05=float(np.mean(lr > 0.05)), median_abslog=float(np.median(lr)),
                  p99_abslog=float(np.quantile(lr, 0.99)), max_abslog=float(lr.max()),
                  sigma_parent_over_all=float(r.mean()), sigma_ratio_stat_err=float(r.std() / np.sqrt(len(r))),
                  interference_class=ck.get("interference", {}).get("cls"),
                  checks_frac=ck["rule7_differs_from_parent"]["all"]["frac_abslog_gt_0p05"])
weak = sorted(f for f, d in out.items() if d["frac_abslog_gt_0p05"] < 0.01)
os.makedirs(f"{NW}/w4", exist_ok=True)
json.dump(dict(description=__doc__, per_process=out, weak_all_versions=weak), open(f"{NW}/w4/w4_stats.json", "w"), indent=1)
def summ(sel):
    a = lambda k: np.array([out[f][k] for f in sel])
    return dict(n=len(sel), frac_gt_0p05_median=float(np.median(a("frac_abslog_gt_0p05"))), frac_max=float(a("frac_abslog_gt_0p05").max()),
                median_abslog_median=float(np.median(a("median_abslog"))), p99_median=float(np.median(a("p99_abslog"))),
                p99_max=float(a("p99_abslog").max()), sigma_ratio_min=float(a("sigma_parent_over_all").min()),
                sigma_ratio_max=float(a("sigma_parent_over_all").max()), sigma_ratio_median=float(np.median(a("sigma_parent_over_all"))),
                classes={c: int(sum(out[f]["interference_class"] == c for f in sel)) for c in ("zero", "both", "single", None)})
print("weak (<1% rows):", json.dumps(summ(weak)))
print("all 503:", json.dumps(summ(list(out))))
print("consistency with checks file:", max(abs(out[f]["frac_abslog_gt_0p05"] - out[f]["checks_frac"]) for f in out))
import subprocess
du = subprocess.run(["du", "-sc"] + [f"{NW}/processes/{f}__all" for f in weak], capture_output=True, text=True).stdout.splitlines()[-1]
du2 = subprocess.run(["du", "-sc"] + [f"{NW}/extra/helicity/{f}__all.npz" for f in weak], capture_output=True, text=True).stdout.splitlines()[-1]
print("disk weak __all folders:", du, "| helicity extras:", du2)
held = {x for g in json.load(open(f"{NW}/parton/test_split.json"))["interpolation"] + json.load(open(f"{NW}/parton/test_split.json"))["extrapolation"] for x in g["folders"]}
print("weak __all held out:", sum((f + "__all") in held or f in held for f in weak))
