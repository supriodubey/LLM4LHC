#!/usr/bin/env python3
"""Registry entries, standards file and held-out images after the stages rr (re-render of the stored folders) and hs
(all-diagram standards of the 45 held-out processes whose target changed). Stage post_std of
data/amplitude/complete_lo/generation/README.md runs it (repro/run_stage.sh), followed by make_eval_split.py.

Steps of main:
1. Registry: append fixed ids for the 45 evaluation-only `<f>__qcd` folders of heldout_std (after the existing ids;
   existing ids unchanged). The standard folders of heldout_std carry the stored names and ids.
2. parton/standard_versions.json: for every stored process, the folder that holds its all-diagram standard and the
   tree it lives in, plus its variants (training) and evaluation-only variants (held-out). Stage w4 (apply_w4.py)
   later splits the training variants into training and check-only ones.
3. heldout_fresh: replace the 22 stored-renderer diagram copies by the re-rendered folders' diagrams (edge lists must
   be identical file by file), so every image of every tree comes from one renderer.
Idempotent; refuses to run before every re-render and heldout_std task finished.

Usage: post_std.py --root ROOT
"""
import argparse
import glob
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cv_common as cv  # noqa: E402


def edgelists(d):
    return {os.path.basename(p): open(p).read().strip() for p in glob.glob(os.path.join(d, "diagrams", "edgelists", "*.txt"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    fam = cv.load_families()
    split = json.load(open(os.path.join(cv.PARTON, "test_split.json")))
    held = {f for g in split["interpolation"] + split["extrapolation"] for f in g["folders"]}
    mismatch = set(fam["mismatch"])
    h45 = sorted(mismatch & held)
    stored = sorted(e["folder"] for e in json.load(open(os.path.join(cv.PARTON, "process_catalog_sm.json"))))
    proc = os.path.join(root, "processes")
    # preconditions
    left = [f for f in stored if os.path.islink(os.path.join(proc, f))]
    if left:
        raise SystemExit(f"{len(left)} folders are still stored symlinks, e.g. {left[:5]}")
    hs = os.path.join(root, "heldout_std")
    for f in h45:
        pv = json.load(open(os.path.join(hs, "extra", "provenance", f"{f}.json")))
        if pv.get("failures") or "finished" not in pv:
            raise SystemExit(f"heldout_std {f} not finished: {pv.get('failures')}")
    # 1 registry
    rp = os.path.join(root, "parton", "metadata", "processes.json")
    reg = json.load(open(rp))
    have = {e["folder"] for e in reg["processes"]}
    add = [f"{f}__qcd" for f in h45 if f"{f}__qcd" not in have]
    for vf in add:
        reg["processes"].append({"id": len(reg["processes"]), "folder": vf})
    reg["num_processes"] = len(reg["processes"])
    tmp = rp + ".tmp"
    json.dump(reg, open(tmp, "w"), indent=2)
    os.replace(tmp, rp)
    # 2 standard designation
    cat = json.load(open(os.path.join(root, "extra", "catalog_variants.json")))
    variants = {}
    for vf, r in cat.items():
        if vf != r["parent"]:
            variants.setdefault(r["parent"], []).append(vf)
    std = {}
    for f in stored:
        if f in held and f in mismatch:
            std[f] = dict(standard=f, tree="heldout_std/processes", held_out=True, eval_only_variants=[f"{f}__qcd"],
                          note="all-diagram standard on fresh all-line events; the stored folder keeps the default-class target")
        elif f in held:
            std[f] = dict(standard=f, tree="processes", held_out=True, eval_only_variants=[],
                          note="stored default = all diagrams")
        elif f in set(fam["family_b"]):
            std[f] = dict(standard=f"{f}__all", tree="processes", held_out=False,
                          training_variants=sorted([f] + [v for v in variants.get(f, []) if v != f"{f}__all"]),
                          note="the parent folder (same name as the stored process) holds the default (max-QCD) class")
        else:
            std[f] = dict(standard=f, tree="processes", held_out=False, training_variants=sorted(variants.get(f, [])),
                          note="stored default = all diagrams")
    out = dict(description=("Standard = full tree-level |M|^2 (all coupling-order classes with interference) with the "
                            "prompt listing all its diagrams. Variants are restricted diagram "
                            "sets on the same events: training-only for training processes, evaluation-only for held-out."),
               processes=std)
    json.dump(out, open(os.path.join(root, "parton", "standard_versions.json"), "w"), indent=1)
    # 3 heldout_fresh images
    hf = os.path.join(root, "heldout_fresh", "processes")
    n = 0
    for f in sorted(os.listdir(hf)):
        if f in mismatch:
            continue
        src, dst = os.path.join(proc, f), os.path.join(hf, f)
        if edgelists(src) != edgelists(dst):
            raise SystemExit(f"heldout_fresh {f}: edge lists differ from the re-rendered folder")
        tmpd = os.path.join(dst, "diagrams.new")
        if os.path.exists(tmpd):
            shutil.rmtree(tmpd)
        shutil.copytree(os.path.join(src, "diagrams"), tmpd)
        shutil.rmtree(os.path.join(dst, "diagrams"))
        os.rename(tmpd, os.path.join(dst, "diagrams"))
        n += 1
    print(f"registry +{len(add)} ids (now {reg['num_processes']}); standard_versions.json for {len(std)} processes; "
          f"heldout_fresh diagrams refreshed: {n}")


if __name__ == "__main__":
    main()
