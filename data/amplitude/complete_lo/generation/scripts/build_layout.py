#!/usr/bin/env python3
"""Builds the process folders and the registry of a new Complete-LO dataset folder. The stages layout (--links) and
finalize (--finalize) of data/amplitude/complete_lo/generation/README.md run it.

--links     <root>/processes/: a symlink to the stored (MadGraph-default) folder for every process whose stored
            prompt is right; a real folder for each of the 548 processes whose stored prompt shows diagrams that the
            stored target drops (503 training = family-b parents, 45 held out): data symlinked to the stored files,
            diagrams regenerated from the stored line via `generate` (its default orders = the stored target's
            diagrams), metadata.json = the stored file with proc_str, intermediates and virtuals corrected.
            (generate_variants.py later replaces a family-b parent's data and metadata with those of its new event
            pool.) The 69 family-a parents also get a real folder (data symlinked, stored metadata unchanged) with
            diagrams re-rendered by the renderer of their variants (render_version.py). With --only, only the listed
            folders can become real folders; all others are symlinked.
--finalize  <root>/parton/: metadata/processes.json (stored ids 0-1500 unchanged; new folders from 1501, family a
            before family b, per parent in the order photon, zboson, honly, ew, all), particles.json and
            test_split.json copied unchanged; <root>/extra/catalog_variants.json from extra/catalog/*.json.

Main functions: links (--links) and finalize (--finalize).
Usage: build_layout.py --root ROOT --links [--only FOLDER ...]   or   build_layout.py --root ROOT --finalize
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cv_common as cv  # noqa: E402


def links(root, only=None, touch_others=True, rebuild=False):
    work = os.environ.get("MG5_WORK_BASE") or os.path.join(os.environ.get("TMPDIR", "/tmp"), "cv_layout")
    os.makedirs(work, exist_ok=True)
    gp, ga, pam = cv.load_pipeline(work, os.path.join(root, "processes"))
    os.chdir(work)
    import render_version as rv
    from tools.downsize_diagrams import collect_tasks, process_task
    fam = cv.load_families()
    mismatch = set(fam["mismatch"])
    rerender = set(fam["family_a"])            # family-a parents get images from the same renderer as their
                                               # versions (stored PNGs came from an older gs/ImageMagick)
    catalog = {e["folder"]: e for e in json.load(open(os.path.join(cv.PARTON, "process_catalog_sm.json")))}
    proc_dir = os.path.join(root, "processes")
    os.makedirs(proc_dir, exist_ok=True)
    va = None
    for folder in sorted(catalog):
        dst = os.path.join(proc_dir, folder)
        src = os.path.join(cv.STORED, folder)
        if only is not None and folder not in only and not touch_others:
            continue                           # restore of single folders (finalize): leave the rest alone
        if (folder not in mismatch and folder not in rerender) or (only is not None and folder not in only):
            if os.path.isdir(dst) and not os.path.islink(dst) and folder in (mismatch | rerender):
                continue                       # already built by an earlier full layout run
            if os.path.islink(dst) and os.readlink(dst) == src:
                continue
            if os.path.lexists(dst):
                raise RuntimeError(f"{dst} exists and is not the expected symlink")
            os.symlink(src, dst)
            continue
        # corrected prompt: real folder, data symlinked. An already built folder (metadata.json is written last) is
        # kept unless rebuild=True (the restore in finalize): a layout rerun must never wipe a finished parent's
        # pool data.
        if not rebuild and os.path.isdir(dst) and not os.path.islink(dst) and os.path.isfile(os.path.join(dst, "metadata.json")):
            continue
        if os.path.islink(dst):
            os.unlink(dst)
        if os.path.isdir(dst):
            shutil.rmtree(dst)
        os.makedirs(dst)
        for name in ("data_const_alpha.npy", "data_running_alpha.npy"):
            os.symlink(os.path.join(src, name), os.path.join(dst, name))
        if va is None:
            va = rv.VersionAmplitudes(cv.model_copy(work))   # scratch copy, never the shared install
        entry = catalog[folder]
        n2p = ga._load_name_to_pdg()
        amp = va.amplitude(entry["madgraph_process"],
                           expected_pdgs=[n2p[x] for x in entry["incoming"]] + list(entry["pdg_ids_outgoing"]))
        ddir = os.path.join(dst, "diagrams")
        process = dict(entry)
        strings = rv.render_edgelists(gp, process, va.model, amp, ddir)
        n_png, virtuals = rv.render_diagrams(gp, process, va.model, amp, ddir)
        for task in collect_tasks(parton_dir=Path(root), subdirs=["without_couplings", "with_couplings"],
                                  output_suffix="adaptive", processes=[folder]):
            process_task(task, crop_margin=16, fixed_budget=None)
        meta = json.load(open(os.path.join(src, "metadata.json")))
        if folder in mismatch:                 # corrected prompt; a re-render-only folder keeps the stored metadata
            meta["proc_str"] = cv.version_proc_str(meta["proc_str"], cv.internals_of_edgelists(strings))
            meta["intermediates"] = gp.parse_intermediates(meta["proc_str"])
            meta["virtuals"] = virtuals
        n_diag = len(amp.get("diagrams"))
        if len(strings) != n_diag or n_png != 2 * n_diag:  # checked BEFORE metadata.json (its presence = built)
            raise RuntimeError(f"{folder}: {len(strings)} edge lists, {n_png} PNGs, {n_diag} diagrams")
        tmp = os.path.join(dst, "metadata.json.tmp")
        with open(tmp, "w") as f:
            json.dump(meta, f, indent=2)
            f.write("\n")
        os.replace(tmp, os.path.join(dst, "metadata.json"))
        print(f"{'corrected' if folder in mismatch else 're-rendered'} {folder}: {n_diag} diagrams, "
              f"proc_str {meta['proc_str']}", flush=True)


def finalize(root):
    """IDs are fixed for every planned version (cv_common.version_lines; family a, then b; per parent: parent, photon,
    zboson, honly, ew, all), whether or not it was built, so a failed task and its rerun never shift other IDs; the
    training loader skips a listed folder without data. Catalog rows only from tasks whose checks file says finished
    without failures; family-b parents of unfinished or failed tasks are restored to the stored state (data
    symlinked, corrected prompt) and their partial version folders removed."""
    fam = cv.load_families()
    good, bad = set(), []
    for parent in fam["family_a"] + fam["family_b"]:
        cp = Path(root, "extra", "checks", f"{parent}.json")
        if cp.is_file():
            try:
                d = json.load(open(cp))
            except json.JSONDecodeError:                   # torn file of a killed task = unfinished
                d = {}
            (good.add(parent) if ("finished" in d and not d.get("failures")) else bad.append(parent))
    rows = {}
    for p in sorted(Path(root, "extra", "catalog").glob("*.json")):
        if p.stem in good:
            rows.update(json.load(open(p)))
    for parent in bad:                                     # undo partial work of killed or failed tasks
        for v in cv.version_lines(parent, fam):
            vf = cv.version_folder(parent, v)
            d = os.path.join(root, "processes", vf)
            if v != "parent" and os.path.isdir(d) and not os.path.islink(d):
                shutil.rmtree(d)
            for x in (Path(root, "extra", "cross_targets", f"{vf}.npy"), Path(root, "extra", "helicity", f"{vf}.npz")):
                if x.is_file():
                    x.unlink()
        cat = Path(root, "extra", "catalog", f"{parent}.json")
        if cat.is_file():
            cat.unlink()
        if parent in fam["family_b"]:
            links(root, only=[parent], touch_others=False, rebuild=True)
    stored = json.load(open(os.path.join(cv.PARTON, "metadata", "processes.json")))
    ids = list(stored["processes"])
    known = {e["folder"] for e in ids}
    order = [f for f in fam["family_a"]] + [f for f in fam["family_b"]]
    vorder = ["parent", "photon", "zboson", "honly", "ew", "all"]
    new = []
    for parent in order:
        planned = cv.version_lines(parent, fam)
        for v in vorder:
            vf = cv.version_folder(parent, v)
            if v in planned and vf not in known:
                new.append(vf)
    for i, f in enumerate(new):
        ids.append({"id": len(stored["processes"]) + i, "folder": f})
    out = os.path.join(root, "parton", "metadata")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "processes.json"), "w") as f:
        json.dump({"num_processes": len(ids), "processes": ids}, f, indent=2)
        f.write("\n")
    shutil.copy2(os.path.join(cv.PARTON, "metadata", "particles.json"), os.path.join(out, "particles.json"))
    shutil.copy2(os.path.join(cv.PARTON, "test_split.json"), os.path.join(root, "parton", "test_split.json"))
    for vf, r in rows.items():
        r["id"] = next((e["id"] for e in ids if e["folder"] == vf), None)
    with open(os.path.join(root, "extra", "catalog_variants.json"), "w") as f:
        json.dump(rows, f, indent=1)
        f.write("\n")
    print(f"registry: {len(ids)} processes ({len(new)} new ids, fixed); catalog rows {len(rows)}; "
          f"unfinished/failed tasks restored: {bad}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--links", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    if os.path.realpath(root).startswith(os.path.realpath(cv.STORED)):
        raise SystemExit("root inside the stored tree")
    if a.links:
        links(root, a.only)
    if a.finalize:
        finalize(root)


if __name__ == "__main__":
    main()
