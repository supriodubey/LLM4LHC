#!/usr/bin/env python3
"""Validates a built Complete-LO dataset folder: the stage validate of data/amplitude/complete_lo/generation/README.md.
Main function: main. Writes <root>/extra/VALIDATION.md (errors, warnings, info) and exits 1 on any error. CPU only.
Reads the families, the coupling-order survey and the stored (MadGraph-default) folders through cv_common.py.

The checks, numbered as in the code:
  1       structure of processes/: links into the store, or real folders with the stored items and metadata keys
  2       registry and particles.json: stored ids 0-1500 unchanged, ids contiguous, all folders listed, <f>__qcd present
  3       test_split.json unchanged, no variant of a held-out process
  4-8     every folder the stage camp wrote (or K sampled): metadata, prompt, images, data, cross targets, helicity
  6b      the corrected prompts: the 548 processes whose stored prompt shows dropped diagrams, the family-a parents
  6c, 6d  with --one-renderer: re-rendered stored folders equal the stored ones; every image from this pipeline
  9       the store, the copy of data/parton and MadGraph's models unchanged since --since
Unnumbered: the evaluation trees of --extra-trees (heldout_fresh, heldout_std), identical sibling cross-target files,
orphaned extras and a summary of the task checks files.

Usage: validate_dataset.py --root ROOT --since ISO_TIME [--expect-rows N] [--sample K] [--one-renderer]
                           [--extra-trees TREE ...]
"""
import argparse
import filecmp
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cv_common as cv  # noqa: E402

ERR, WARN, INFO = [], [], []
DIFFER = []
SUBS = ["edgelists", "with_couplings", "with_couplings_adaptive", "without_couplings", "without_couplings_adaptive"]
ITEMS = {"data_const_alpha.npy", "data_running_alpha.npy", "metadata.json", "diagrams"}


def names_by_ext(d, sub, ext):
    return sorted(q.stem for q in Path(d, "diagrams", sub).glob(f"*{ext}"))


def edgelists_by_name(d):
    return {q.name: q.read_text().strip() for q in Path(d, "diagrams", "edgelists").glob("*.txt")}


def check_images_match_edgelists(d):
    """Every image subfolder holds exactly one PNG per edge list, with the same stem."""
    want = names_by_ext(d, "edgelists", ".txt")
    return [f"{sub}: image names {names_by_ext(d, sub, '.png')[:3]}... != edge lists" for sub in SUBS[1:]
            if names_by_ext(d, sub, ".png") != want]


def check_not_stored_images(d, stored_dir):
    """No PNG may be byte-identical to the stored PNG of the same folder/subfolder/name (a copied stored image)."""
    bad = []
    for sub in SUBS[1:]:
        for q in Path(d, "diagrams", sub).glob("*.png"):
            s = Path(stored_dir, "diagrams", sub, q.name)
            if s.is_file() and filecmp.cmp(q, s, shallow=False):
                bad.append(f"{sub}/{q.name}")
    return bad


def check_heldout_std_pair(std_dir, qcd_dir, stored_dir, corrected_dir, nrows, prov_ratio=None):
    """A held-out standard and its evaluation-only <f>__qcd variant: the same events, new ones (not the stored rows);
    the standard's edge lists equal the stored prompt, the __qcd ones the corrected default-class prompt; with
    prov_ratio, the mean target ratio matches the provenance record."""
    errs = []
    a = np.load(os.path.join(std_dir, "data_running_alpha.npy"), mmap_mode="r")
    b = np.load(os.path.join(qcd_dir, "data_running_alpha.npy"), mmap_mode="r")
    if a.shape != b.shape or a.shape[0] != nrows:
        return [f"shapes {a.shape} {b.shape}, expected {nrows} rows"]
    if not np.array_equal(np.asarray(a[:, :-1]), np.asarray(b[:, :-1])):
        errs.append("standard and __qcd do not share momenta and alpha_s")
    st = np.load(os.path.join(stored_dir, "data_running_alpha.npy"), mmap_mode="r")
    stored_rows = {np.ascontiguousarray(r[:-2]).tobytes() for r in st[:20000]}
    if any(np.ascontiguousarray(r[:-2]).tobytes() in stored_rows for r in a[:20000]):
        errs.append("rows coincide with stored rows")
    if edgelists_by_name(std_dir) != edgelists_by_name(stored_dir):
        errs.append("standard edge lists != stored prompt (name by name)")
    if edgelists_by_name(qcd_dir) != edgelists_by_name(corrected_dir):
        errs.append("__qcd edge lists != corrected default-class prompt (name by name)")
    if prov_ratio is not None:                       # ties the files to the run record (catches swapped data)
        r = float(np.mean(np.asarray(b[:, -1]) / np.asarray(a[:, -1])))
        if abs(r / prov_ratio - 1) > 1e-9:
            errs.append(f"mean(M_qcd/M_standard) {r:.10f} != provenance {prov_ratio:.10f}")
    if np.array_equal(np.asarray(a[:1000, -1]), np.asarray(b[:1000, -1])) and len(edgelists_by_name(std_dir)) != len(edgelists_by_name(qcd_dir)):
        errs.append("standard and __qcd targets identical although the diagram sets differ (swapped or copied data?)")
    return errs


def err(m): ERR.append(m)
def warn(m): WARN.append(m)
def info(m): INFO.append(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--since", required=True, help="start of the generation run, YYYY-MM-DDTHH:MM:SS")
    ap.add_argument("--expect-rows", type=int, default=210000)
    ap.add_argument("--sample", type=int, default=0, help="check data of K random new folders only (0 = all)")
    ap.add_argument("--one-renderer", action="store_true",
                    help="the one-renderer rule: every image (processes/, heldout_fresh/, heldout_std/) from this "
                         "pipeline's renderer")
    ap.add_argument("--extra-trees", nargs="*", default=[], help="evaluation trees to validate, e.g. heldout_fresh heldout_std")
    a = ap.parse_args()
    import datetime
    since_ts = datetime.datetime.fromisoformat(a.since).timestamp()   # invalid -> error; compared in Python below
    root = os.path.abspath(a.root)
    fam = cv.load_families()
    catalog = json.load(open(os.path.join(root, "extra", "catalog_variants.json")))
    stored_cat = {e["folder"]: e for e in json.load(open(os.path.join(cv.PARTON, "process_catalog_sm.json")))}
    split = json.load(open(os.path.join(cv.PARTON, "test_split.json")))
    held = {f for g in split["interpolation"] + split["extrapolation"] for f in g["folders"]}
    survey = json.load(open(cv.SURVEY))
    stored_keys = list(json.load(open(os.path.join(cv.STORED, "uux_emep", "metadata.json"))).keys())
    proc = os.path.join(root, "processes")
    folders = sorted(os.listdir(proc))

    # 1 structure
    for f in folders:
        p = os.path.join(proc, f)
        if os.path.islink(p):
            if not os.path.exists(p) or not os.path.realpath(p).startswith(os.path.realpath(cv.STORED)):
                err(f"{f}: symlink does not resolve into the stored tree")
            if a.one_renderer:                     # every folder is a real folder with newly rendered images
                err(f"{f}: still a symlink to the stored folder (stored-renderer images)")
            continue
        items = set(os.listdir(p))
        if items != ITEMS:
            err(f"{f}: items {sorted(items)}")
            continue
        if sorted(os.listdir(os.path.join(p, "diagrams"))) != SUBS:
            err(f"{f}: diagrams/ has {sorted(os.listdir(os.path.join(p, 'diagrams')))}")
        meta = json.load(open(os.path.join(p, "metadata.json")))
        if list(meta.keys()) != stored_keys:
            err(f"{f}: metadata keys {list(meta.keys())}")

    # 2 registry
    reg = json.load(open(os.path.join(root, "parton", "metadata", "processes.json")))
    sreg = json.load(open(os.path.join(cv.PARTON, "metadata", "processes.json")))
    if reg["processes"][:len(sreg["processes"])] != sreg["processes"]:
        err("registry: stored ids 0-1500 changed")
    ids = [e["id"] for e in reg["processes"]]
    if ids != list(range(len(ids))) or reg["num_processes"] != len(ids):
        err("registry: ids not contiguous or num_processes wrong")
    regf = {e["folder"] for e in reg["processes"]}
    if set(folders) - regf:
        err(f"folders not in the registry: {sorted(set(folders) - regf)[:10]}")
    extra_folders = set()
    for x in a.extra_trees:
        extra_folders |= set(os.listdir(os.path.join(root, x, "processes")))
    qcd_planned = {e["folder"] for e in reg["processes"] if e["folder"].endswith("__qcd")}
    if qcd_planned - extra_folders:
        err(f"registry lists eval-only variants that are missing: {sorted(qcd_planned - extra_folders)[:10]}")
    rest = regf - set(folders) - extra_folders
    if rest:                                             # planned versions whose task failed: the loader skips them
        warn(f"registry lists {len(rest)} planned folders that were not built: {sorted(rest)[:10]}")
    if not filecmp.cmp(os.path.join(root, "parton", "metadata", "particles.json"),
                       os.path.join(cv.PARTON, "metadata", "particles.json"), shallow=False):
        err("particles.json differs from the stored one")

    # 3 split
    if not filecmp.cmp(os.path.join(root, "parton", "test_split.json"), os.path.join(cv.PARTON, "test_split.json"),
                       shallow=False):
        err("test_split.json differs from the stored one")
    for vf, r in catalog.items():
        if r["parent"] in held:
            err(f"{vf}: variant of held-out {r['parent']}")

    # 4-8 per new folder
    new = [vf for vf, r in catalog.items() if os.path.isdir(os.path.join(proc, vf)) and not os.path.islink(os.path.join(proc, vf))
           and not (r["family"] == "a" and r["version"] == "parent")]      # family-a parents: stored data, re-rendered
    for vf, r in catalog.items():                        # family-a parent own cross column == stored data (first N)
        if r["family"] == "a" and r["version"] == "parent":
            ct = np.load(os.path.join(root, "extra", "cross_targets", f"{vf}.npy"), mmap_mode="r")
            col = r["cross_target_columns"].index(vf)
            st = np.load(os.path.join(proc, vf, "data_running_alpha.npy"), mmap_mode="r")[:ct.shape[0], -1]
            if not np.array_equal(np.asarray(ct[:, col]), np.asarray(st)):
                err(f"{vf}: own cross-target column != stored data")
    sample = new if not a.sample else random.Random(1).sample(new, min(a.sample, len(new)))
    for vf in sample:
        r = catalog[vf]
        p = os.path.join(proc, vf)
        meta = json.load(open(os.path.join(p, "metadata.json")))
        pmeta = json.load(open(os.path.join(cv.STORED, r["parent"], "metadata.json")))
        for k in ("incoming", "outgoing", "outgoing_masses_gev", "madgraph_process"):
            if meta[k] != pmeta[k]:
                err(f"{vf}: metadata {k} {meta[k]} != parent {pmeta[k]}")
        amp_meta = {k: v for k, v in meta["amplitude_data"].items()}
        if amp_meta != pmeta["amplitude_data"]:
            err(f"{vf}: amplitude_data differs from the parent's")
        el = sorted(Path(p, "diagrams", "edgelists").glob("diagram_*.txt"), key=lambda q: int(q.stem.split("_")[1]))
        strings = [q.read_text().strip() for q in el]
        internals = cv.internals_of_edgelists(strings)
        if meta["proc_str"] != cv.version_proc_str(stored_cat[r["parent"]]["proc_str"], internals):
            err(f"{vf}: proc_str {meta['proc_str']} is not the parent's proc_str restricted to its internal "
                "particles (cv_common.version_proc_str)")
        if {cv.species(x) for x in meta["intermediates"]} != {cv.species(x) for x in internals}:
            err(f"{vf}: intermediates {meta['intermediates']} != edge-list internals {internals}")
        n_diag = r.get("n_diagrams")
        for sub in SUBS[1:]:
            pngs = list(Path(p, "diagrams", sub).glob("diagram_*.png"))
            if len(pngs) != len(el):
                err(f"{vf}: {sub} has {len(pngs)} images for {len(el)} edge lists")
        if n_diag is not None and len(el) != n_diag:
            err(f"{vf}: {len(el)} edge lists, catalog says {n_diag}")
        try:
            from PIL import Image
            for q in Path(p, "diagrams").rglob("*.png"):
                Image.open(q).verify()
        except Exception as e:  # noqa: BLE001
            err(f"{vf}: image does not open: {e}")
        if r["version"] == "parent" and r["family"] == "b":       # corrected prompt = stored kept diagrams, in order
            kept = [d["file"] for d in survey[vf]["diagrams"] if d["kept"]]
            ref = [open(os.path.join(cv.STORED, vf, "diagrams", "edgelists", k)).read().strip() for k in kept]
            if strings != ref:
                err(f"{vf}: corrected edge lists differ from the stored kept diagrams")
        # data
        c = np.load(os.path.join(p, "data_const_alpha.npy"), mmap_mode="r")
        u = np.load(os.path.join(p, "data_running_alpha.npy"), mmap_mode="r")
        npart = len(meta["incoming"]) + len(meta["outgoing"])
        if c.dtype != np.float64 or u.dtype != np.float64 or c.shape != u.shape or c.shape[1] != 4 * npart + 2:
            err(f"{vf}: data dtype/shape {c.dtype} {c.shape} {u.shape}")
            continue
        if c.shape[0] < a.expect_rows or meta["num_events"] != c.shape[0]:     # 210,000 rows, 1,000,000 for 23 tasks
            err(f"{vf}: rows {c.shape[0]}, num_events {meta['num_events']}, expected >= {a.expect_rows}")
        C, U = np.asarray(c), np.asarray(u)
        if not np.array_equal(C[:, :4 * npart], U[:, :4 * npart]):
            err(f"{vf}: const and running momenta differ")
        if not (np.all(np.isfinite(C)) and np.all(np.isfinite(U)) and np.all(C[:, -1] > 0) and np.all(U[:, -1] > 0)):
            err(f"{vf}: non-finite or non-positive values")
        mom = U[:, :4 * npart].reshape(-1, npart, 4)
        nin = len(meta["incoming"])
        bal = mom[:, :nin].sum(1) - mom[:, nin:].sum(1)
        scale = mom[:, :nin, 0].sum(1)
        if np.max(np.abs(bal) / scale[:, None]) > 1e-6:
            err(f"{vf}: momentum not conserved (max {np.max(np.abs(bal) / scale[:, None]):.1e})")
        m2 = mom[:, nin:, 0] ** 2 - (mom[:, nin:, 1:] ** 2).sum(2)
        mexp = np.array(meta["outgoing_masses_gev"]) ** 2
        dm = np.max(np.abs(m2 - mexp) / np.maximum(mom[:, nin:, 0] ** 2, 1.0))
        if dm > 1e-6:
            err(f"{vf}: final-state masses off shell ({dm:.1e})")
        if not np.all(C[:, 4 * npart] == cv.ALPHA_S_FIXED):
            err(f"{vf}: const alpha_s is not 0.13")
        if not (U[:, 4 * npart].min() >= 0.05 and U[:, 4 * npart].max() <= 0.3):
            err(f"{vf}: running alpha_s outside [0.05, 0.3]")
        for k, arr in (("me2_const_range", C[:, -1]), ("me2_running_range", U[:, -1]), ("alpha_s_running_range", U[:, 4 * npart])):
            if meta[k] != [float(arr.min()), float(arr.max())]:
                err(f"{vf}: {k} does not match the file")
        # cross targets and helicity
        ct = np.load(os.path.join(root, "extra", "cross_targets", f"{vf}.npy"))
        cols = r["cross_target_columns"]
        if ct.shape != (c.shape[0], len(cols)) or not np.array_equal(ct[:, cols.index(vf)], U[:, -1]):
            err(f"{vf}: cross targets shape {ct.shape} or own column")
        h = np.load(os.path.join(root, "extra", "helicity", f"{vf}.npz"))
        if np.any(h["values"] < 0) or h["values"].shape[1] != len(h["columns"]) or h["nhel"].shape[0] < len(h["columns"]):
            err(f"{vf}: helicity file inconsistent")

    # 6b corrected prompts of all 548 processes whose stored prompt shows dropped diagrams (503 family-b parents, 45
    #    held-out) and of the re-rendered family-a parents: edge lists equal the stored kept diagrams in order; images
    #    compared (decoded) with the stored images of those diagrams, differences counted
    from PIL import Image
    for f in sorted(set(fam["mismatch"]) | set(fam["family_a"])):
        p = os.path.join(proc, f)
        if not os.path.isdir(p) or os.path.islink(p):
            continue
        kept = [d["file"] for d in survey[f]["diagrams"] if d["kept"]]
        if f not in fam["mismatch"]:                          # re-rendered family-a parent: all stored diagrams kept
            kept = [d["file"] for d in survey[f]["diagrams"]]
            for k in ("data_const_alpha.npy", "data_running_alpha.npy"):
                if os.path.realpath(os.path.join(p, k)) != os.path.realpath(os.path.join(cv.STORED, f, k)):
                    err(f"{f}: {k} is not the stored file")
        mine = sorted(Path(p, "diagrams", "edgelists").glob("diagram_*.txt"), key=lambda q: int(q.stem.split("_")[1]))
        ref = [open(os.path.join(cv.STORED, f, "diagrams", "edgelists", k)).read().strip() for k in kept]
        if [q.read_text().strip() for q in mine] != ref:
            err(f"{f}: corrected edge lists differ from the stored kept diagrams")
            continue
        for sub in ("with_couplings", "without_couplings", "with_couplings_adaptive", "without_couplings_adaptive"):
            for i, k in enumerate(kept):
                a_png = Path(p, "diagrams", sub, f"diagram_{i + 1}.png")
                b_png = Path(cv.STORED, f, "diagrams", sub, k.replace(".txt", ".png"))
                if not b_png.is_file():
                    continue
                ia, ib = np.asarray(Image.open(a_png)), np.asarray(Image.open(b_png))
                if ia.shape != ib.shape or not np.array_equal(ia, ib):     # expected: the stored PNGs came from an
                    DIFFER.append(f)                                        # older gs/ImageMagick (counted, see 6d)
        meta = json.load(open(os.path.join(p, "metadata.json")))
        if f not in catalog or f not in fam["mismatch"]:      # stored metadata except the corrected fields
            smeta = json.load(open(os.path.join(cv.STORED, f, "metadata.json")))
            free = ("proc_str", "intermediates", "virtuals") if f in fam["mismatch"] else ()
            for k in smeta:
                if k not in free and meta.get(k) != smeta[k]:
                    err(f"{f}: metadata {k} differs from the stored file")
        info(f"{f}: corrected prompt checked ({len(kept)} diagrams)")

    info(f"6b: {len(DIFFER)} re-rendered images differ in pixels from the stored images of the same diagram "
         f"({len(set(DIFFER))} folders); a renderer difference only if 6d (render dates) passes")

    # 6c re-rendered stored folders (--one-renderer): prompt text, data and metadata exactly the stored ones
    if a.one_renderer:
        for f in sorted(stored_cat):
            p = os.path.join(proc, f)
            if f in fam["mismatch"] or f in fam["family_a"] or os.path.islink(p) or not os.path.isdir(p):
                continue
            mine = {q.name: q.read_text().strip() for q in Path(p, "diagrams", "edgelists").glob("*.txt")}
            ref = {q.name: q.read_text().strip() for q in Path(cv.STORED, f, "diagrams", "edgelists").glob("*.txt")}
            if mine != ref:
                err(f"{f}: re-rendered edge lists differ from the stored files (name by name)")
            for k in ("data_const_alpha.npy", "data_running_alpha.npy"):
                if os.path.realpath(os.path.join(p, k)) != os.path.realpath(os.path.join(cv.STORED, f, k)):
                    err(f"{f}: {k} is not the stored file")
            if json.load(open(os.path.join(p, "metadata.json"))) != json.load(open(os.path.join(cv.STORED, f, "metadata.json"))):
                err(f"{f}: metadata differs from the stored file")
            for m in check_images_match_edgelists(p):
                err(f"{f}: {m}")
            for m in check_not_stored_images(p, os.path.join(cv.STORED, f))[:3]:
                err(f"{f}: image byte-identical to the stored image {m}")

    # 6d one renderer: every PNG was written by this pipeline (PNG date:create on or after the cut date below); a stored
    #    image (no date chunk in raw renders; old file time for adaptive copies made with copy2) is an error.
    if a.one_renderer:
        from PIL import Image
        import datetime as _dt
        cut = _dt.datetime.fromisoformat("2026-10-16T00:00:00+00:00")
        trees = [proc] + [os.path.join(root, x, "processes") for x in a.extra_trees]
        n_png, old = 0, []
        for tr in trees:
            for q in Path(tr).glob("*/diagrams/*/*.png"):
                n_png += 1
                if q.parent.name.endswith("_adaptive"):      # derived images carry no PNG date: file time instead
                    ok = q.stat().st_mtime >= cut.timestamp()
                else:                                         # raw renders: ImageMagick writes date:create; the
                    dc = Image.open(q).info.get("date:create")   # stored raw images carry none
                    try:
                        ok = dc is not None and _dt.datetime.fromisoformat(dc) >= cut
                    except ValueError:
                        ok = False
                if not ok:
                    old.append(str(q))
        if old:
            err(f"6d: {len(old)} images not rendered by this pipeline, e.g. {old[:3]}")
        info(f"6d: {n_png} images checked for the render date")

    # extra evaluation trees (heldout_fresh, heldout_std)
    regf_all = {e["folder"] for e in reg["processes"]}
    for x in a.extra_trees:
        tp = os.path.join(root, x, "processes")
        for f in sorted(os.listdir(tp)):
            p = os.path.join(tp, f)
            base = f.split("__")[0]
            if f not in regf_all:
                err(f"{x}/{f}: not in the registry")
            if base not in held:
                err(f"{x}/{f}: not a held-out process")
            if set(os.listdir(p)) != ITEMS or sorted(os.listdir(os.path.join(p, "diagrams"))) != SUBS:
                err(f"{x}/{f}: structure {sorted(os.listdir(p))}")
                continue
            meta = json.load(open(os.path.join(p, "metadata.json")))
            if list(meta.keys()) != stored_keys:
                err(f"{x}/{f}: metadata keys {list(meta.keys())}")
            c = np.load(os.path.join(p, "data_const_alpha.npy"), mmap_mode="r")
            u = np.load(os.path.join(p, "data_running_alpha.npy"), mmap_mode="r")
            npart = len(meta["incoming"]) + len(meta["outgoing"])
            C, U = np.asarray(c), np.asarray(u)
            if C.shape != U.shape or C.shape[1] != 4 * npart + 2 or C.shape[0] != meta["num_events"] or C.shape[0] < 210000:
                err(f"{x}/{f}: shape {C.shape} num_events {meta['num_events']}")
                continue
            if not np.array_equal(C[:, :4 * npart], U[:, :4 * npart]) or not np.all(C[:, 4 * npart] == cv.ALPHA_S_FIXED):
                err(f"{x}/{f}: momenta or const alpha_s column")
            if not (np.all(np.isfinite(U)) and np.all(U[:, -1] > 0) and np.all(C[:, -1] > 0)):
                err(f"{x}/{f}: non-finite or non-positive values")
            mom = U[:, :4 * npart].reshape(-1, npart, 4)
            nin = len(meta["incoming"])
            bal = mom[:, :nin].sum(1) - mom[:, nin:].sum(1)
            if np.max(np.abs(bal) / mom[:, :nin, 0].sum(1)[:, None]) > 1e-6:
                err(f"{x}/{f}: momentum not conserved")
            for k, arr in (("me2_const_range", C[:, -1]), ("me2_running_range", U[:, -1]), ("alpha_s_running_range", U[:, 4 * npart])):
                if meta[k] != [float(arr.min()), float(arr.max())]:
                    err(f"{x}/{f}: {k} does not match the file")
            pv = os.path.join(root, x, "extra", "provenance", f"{base}.json")
            d = json.load(open(pv)) if os.path.isfile(pv) else {}
            if "finished" not in d or d.get("failures"):
                err(f"{x}/{f}: provenance not finished or failed")
            for m in check_images_match_edgelists(p):
                err(f"{x}/{f}: {m}")
            if base in stored_cat:
                for m in check_not_stored_images(p, os.path.join(cv.STORED, base))[:3]:
                    err(f"{x}/{f}: image byte-identical to the stored image {m}")
            if x == "heldout_fresh":
                if edgelists_by_name(p) != edgelists_by_name(os.path.join(proc, f)):
                    err(f"{x}/{f}: edge lists != {proc}/{f}")
                st = np.load(os.path.join(cv.STORED, f, "data_running_alpha.npy"), mmap_mode="r")
                srows = {np.ascontiguousarray(r[:-2]).tobytes() for r in st[:20000]}
                if any(np.ascontiguousarray(r[:-2]).tobytes() in srows for r in U[:20000]):
                    err(f"{x}/{f}: rows coincide with stored rows")
            if x == "heldout_std" and not f.endswith("__qcd"):
                prov = json.load(open(os.path.join(root, x, "extra", "provenance", f"{f}.json")))["checks"]["sigma_qcd_over_standard"]
                for m in check_heldout_std_pair(p, p + "__qcd", os.path.join(cv.STORED, f), os.path.join(proc, f), 210000, prov):
                    err(f"{x}/{f}: {m}")
        info(f"{x}: {len(os.listdir(tp))} folders checked")

    # disk footprint of the new folders and the extras (info only)
    du = subprocess.run(["du", "-sk"] + [os.path.join(proc, vf) for vf in new] +
                        [os.path.join(root, "extra", d) for d in ("cross_targets", "helicity") if os.path.isdir(os.path.join(root, "extra", d))],
                        capture_output=True, text=True).stdout.split("\n")
    tot = sum(int(x.split()[0]) for x in du if x.strip())
    info(f"disk: {tot / 1e6:.3f} GB for {len(new)} new folders + extras ({tot / max(len(new), 1) / 1e3:.1f} MB per folder)")

    # sibling cross-target files of one parent must be identical (each holds all siblings' columns)
    groups = {}
    for vf, r in catalog.items():
        groups.setdefault(r["parent"], []).append(vf)
    for par, vfs in groups.items():
        arrs = [np.load(os.path.join(root, "extra", "cross_targets", f"{vf}.npy"), mmap_mode="r") for vf in vfs]
        if any(not np.array_equal(np.asarray(arrs[0]), np.asarray(x)) for x in arrs[1:]):
            err(f"{par}: sibling cross-target files differ")

    # orphaned extras (not in the catalog)
    for sub, ext in (("cross_targets", ".npy"), ("helicity", ".npz")):
        for q in Path(root, "extra", sub).glob(f"*{ext}"):
            if q.stem not in catalog:
                warn(f"orphaned extra/{sub}/{q.name}")

    # checks summary
    for p in sorted(Path(root, "extra", "checks").glob("*.json")):
        try:
            d = json.load(open(p))
        except json.JSONDecodeError:
            warn(f"{p.stem}: torn checks file (task killed)")
            continue
        if d.get("failures"):
            warn(f"{p.stem}: left out: {d['failures']}")
        elif "finished" not in d:
            warn(f"{p.stem}: task did not finish")
        else:
            ch = d["checks"]
            if "interference" in ch:
                info(f"{p.stem}: interference {ch['interference']['cls']}, max |I|/all {ch['interference']['max_rel']:.2e}")
            for v in d["lines"]:
                c2 = ch.get(v, {})
                if "cm_vs_lab_summed_maxrel" in c2 and c2["cm_vs_lab_summed_maxrel"] > 1e-8:
                    info(f"{p.stem}/{v}: summed |M|^2 lab vs CM differs up to {c2['cm_vs_lab_summed_maxrel']:.1e} (fixed widths)")

    # 9 the store, the copy of data/parton and MadGraph's models untouched since --since
    mgmodels = os.path.join(os.environ.get("MG5_DIR", "/path/to/MG5_aMC_v3_5_12"), "models")
    for tree in (cv.STORED, cv.PARTON, mgmodels):      # Python walk on mtimes, no excludes (independent of find's
        newer = []                                     # date parsing and exit code)
        for dirpath, dirnames, filenames in os.walk(tree):
            for name in dirnames + filenames:
                q = os.path.join(dirpath, name)
                try:
                    if os.lstat(q).st_mtime > since_ts:
                        newer.append(q)
                except FileNotFoundError:
                    pass
        if os.lstat(tree).st_mtime > since_ts:
            newer.append(tree)
        if newer:
            err(f"stored tree modified since {a.since}: {newer[:5]} ({len(newer)} paths)")

    lines = ["# VALIDATION", "", f"root: {root}", f"new folders checked: {len(sample)} of {len(new)}", "",
             f"## Errors ({len(ERR)})", *[f"- {e}" for e in ERR], "", f"## Warnings ({len(WARN)})",
             *[f"- {w}" for w in WARN], "", f"## Info ({len(INFO)})", *[f"- {i}" for i in INFO]]
    with open(os.path.join(root, "extra", "VALIDATION.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(1 if ERR else 0)


if __name__ == "__main__":
    main()
