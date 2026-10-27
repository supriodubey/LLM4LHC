#!/usr/bin/env python3
"""Write parton/twin_flags.json: the held-out processes of data/parton/test_split.json whose stored data files are
byte-identical to those of a training process (twins: same momenta and |M|^2, only the particle labels differ).

    python twin_flags.py          (stage twins of repro/run_stage.sh, after twins_scan.py)

It reads the IDENTICAL groups of $COMPLETE_LO_ROOT/twins/cross_twins.txt (written by twins_scan.py), the store
(CV_STORED), the held-out list (CV_PARTON; both from repro/site_env.sh) and the variants (extra/catalog_variants.json).
Every folder of a group must have the same md5 sums of both data files. Per held-out process it records its group, its
twins and, per twin, whether the Complete-LO dataset keeps the stored rows (a symlink into the store) or has new events
(a family-b parent), with the variants that share the stored momenta but have another target. With the flags a study can
report held-out scores with and without these processes; test_split.json stays unchanged."""
import os, json, hashlib, re, time
NW = os.environ["COMPLETE_LO_ROOT"]; ST = os.environ["CV_STORED"]
sp = json.load(open(os.path.join(os.environ["CV_PARTON"], "test_split.json")))
held = {f for g in sp["interpolation"] + sp["extrapolation"] for f in g["folders"]}
grp_of = {f: g["group"] for g in sp["interpolation"] + sp["extrapolation"] for f in g["folders"]}
cat = json.load(open(f"{NW}/extra/catalog_variants.json"))
def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
groups = []
for line in open(f"{NW}/twins/cross_twins.txt"):
    if line.startswith("IDENTICAL"):
        groups.append([re.sub(r"\[[HT]\]$", "", t) for t in line.split()[1:] if t.endswith(("[H]", "[T]"))])
out = {"description": ("Held-out processes of test_split.json whose stored data files are byte-identical to a training "
                       "process (same momenta, same |M|^2, only particle labels differ). Found by full-file md5 of "
                       "data_const_alpha.npy and data_running_alpha.npy over all stored processes (prefix scan + full "
                       "hash of candidates). test_split.json is unchanged; use this list to report held-out scores "
                       "with and without these processes."),
       "data_versions": {
           "stored": ST + " (original dataset, 1501 processes)",
           "complex_train": NW + "/processes (new dataset: family-b parents on new events, family-a versions on stored rows)"},
       "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "heldout": {}}
for g in groups:
    sig = {f: {"md5_running": md5(f"{ST}/{f}/data_running_alpha.npy"), "md5_const": md5(f"{ST}/{f}/data_const_alpha.npy")} for f in g}
    assert len({(s["md5_running"], s["md5_const"]) for s in sig.values()}) == 1, g
    for h in [f for f in g if f in held]:
        tw = [f for f in g if f not in held]
        new = {}
        for t in tw:
            rp = os.path.realpath(f"{NW}/processes/{t}/data_running_alpha.npy")
            same = rp.startswith(ST + "/")
            vers = sorted(v for v, r in cat.items() if r.get("parent") == t and v != t)
            new[t] = {"identical_in_complex_train": same,
                      "complex_train_data": "stored rows (symlink)" if same else "new events (family-b parent)",
                      "versions_on_same_momenta_different_target": vers if same else []}
        out["heldout"][h] = {"group": grp_of[h], "twins": tw, "md5": sig[h],
                             "identical_in_stored": True,
                             "identical_in_complex_train": any(v["identical_in_complex_train"] for v in new.values()),
                             "twins_in_complex_train": new}
out["summary"] = {"heldout_with_identical_twin_stored": len(out["heldout"]),
                  "heldout_with_identical_twin_complex_train": sum(v["identical_in_complex_train"] for v in out["heldout"].values())}
tmp = f"{NW}/parton/twin_flags.json.tmp"
json.dump(out, open(tmp, "w"), indent=1); os.replace(tmp, f"{NW}/parton/twin_flags.json")
print(json.dumps(out["summary"]))
for h, v in out["heldout"].items():
    print(h, v["identical_in_complex_train"], v["twins"], [x for t in v["twins_in_complex_train"].values() for x in t["versions_on_same_momenta_different_target"]])
