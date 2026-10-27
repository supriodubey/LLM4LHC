#!/usr/bin/env python3
"""Find the twins in the MadGraph-default store: stored processes whose data files are byte-identical across the
held-out / training boundary of data/parton/test_split.json.

    python twins_scan.py > $COMPLETE_LO_ROOT/twins/cross_twins.txt          (stage twins of repro/run_stage.sh)

Groups the stored folders by the size and the md5 sum of the first MiB of data_running_alpha.npy. For each group with
held-out and training members it hashes both data files in full and prints one line per set of identical files:
"IDENTICAL" (two or more folders) or "single", the folders tagged [H] (held out) or [T] (training), and the first 12
hex digits of both md5 sums. twin_flags.py reads the output. Reads CV_STORED and CV_PARTON (repro/site_env.sh)."""
import os, json, hashlib, collections
P = os.environ["CV_STORED"]                                   # the stored dataset (site_env.sh)
sp = json.load(open(os.path.join(os.environ["CV_PARTON"], "test_split.json")))
held = {f for g in sp["interpolation"] + sp["extrapolation"] for f in g["folders"]}
pre = collections.defaultdict(list)
for f in sorted(os.listdir(P)):
    p = os.path.join(P, f, "data_running_alpha.npy")
    if os.path.isfile(p):
        with open(p, "rb") as fh:
            pre[(os.path.getsize(p), hashlib.md5(fh.read(1 << 20)).hexdigest())].append(f)
def full(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()
for v in pre.values():
    if len(v) > 1 and len({f in held for f in v}) > 1:
        sig = {f: (full(os.path.join(P, f, "data_running_alpha.npy")), full(os.path.join(P, f, "data_const_alpha.npy"))) for f in v}
        grp = collections.defaultdict(list)
        for f, s in sig.items():
            grp[s].append(f)
        for s, fs in grp.items():
            print(("IDENTICAL " if len(fs) > 1 else "single    ") + " ".join(f + ("[H]" if f in held else "[T]") for f in fs), s[0][:12], s[1][:12])
