#!/usr/bin/env python3
"""Re-renders the diagrams of the stored folders that build_layout.py left as symlinks, so that one renderer
(render_version.py) makes every image of the new dataset. Stage rr of data/amplitude/complete_lo/generation/README.md
runs it through rr_task.sh.

main turns each listed folder that is still a symlink to the stored (MadGraph-default) folder in <root>/processes/
into a real folder: the stored data files symlinked, metadata.json copied unchanged, and diagrams re-rendered from the
stored generation line (for these processes the default line has exactly the stored prompt's diagrams).
Checks before the folder replaces the symlink: the re-rendered edge lists equal the stored edge lists as a multiset
(the prompt text does not change, only the images); 2 PNGs per diagram (with and without couplings) plus adaptive
copies. The folder is built in <folder>.rr_tmp and then replaces the symlink; metadata.json comes last and marks it
finished, so a rerun skips it. The stored tree is never written.

Usage: rerender_stored.py --root ROOT --list LIST [--index I --count N]   (lines I*N+1 .. I*N+N of LIST; without
       --count all of them)
"""
import argparse
import glob
import json
import os
import shutil
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cv_common as cv  # noqa: E402


def edge_multiset(d):
    return sorted(open(p).read().strip() for p in glob.glob(os.path.join(d, "diagrams", "edgelists", "*.txt")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--count", type=int, default=0)
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    if os.path.realpath(root).startswith(os.path.realpath(cv.STORED)):
        raise SystemExit("root inside the stored tree")
    folders = [l.split()[0] for l in open(a.list) if l.strip()]
    if a.count:
        folders = folders[a.index * a.count:(a.index + 1) * a.count]
    work = os.environ.get("MG5_WORK_BASE") or os.path.join(os.environ.get("TMPDIR", "/tmp"), "rr_work")
    os.makedirs(work, exist_ok=True)
    gp, ga, pam = cv.load_pipeline(work, os.path.join(root, "processes"))
    os.chdir(work)
    import render_version as rv
    from tools.downsize_diagrams import collect_tasks, process_task
    catalog = {e["folder"]: e for e in json.load(open(os.path.join(cv.PARTON, "process_catalog_sm.json")))}
    mismatch = set(cv.load_families()["mismatch"])
    va = rv.VersionAmplitudes(cv.model_copy(work))
    n2p = ga._load_name_to_pdg()
    done, skipped = 0, 0
    for folder in folders:
        dst = os.path.join(root, "processes", folder)
        src = os.path.join(cv.STORED, folder)
        if folder in mismatch:
            raise RuntimeError(f"{folder} is a mismatched process (already a real folder with a corrected prompt)")
        if not (os.path.islink(dst) and os.readlink(dst) == src):
            if os.path.isdir(dst) and not os.path.islink(dst) and os.path.isfile(os.path.join(dst, "metadata.json")):
                skipped += 1                       # already re-rendered by an earlier run
                continue
            raise RuntimeError(f"{dst} is neither the stored symlink nor a finished folder")
        tmp = dst + ".rr_tmp"
        if os.path.lexists(tmp):
            shutil.rmtree(tmp)
        os.makedirs(tmp)
        for name in ("data_const_alpha.npy", "data_running_alpha.npy"):
            os.symlink(os.path.join(src, name), os.path.join(tmp, name))
        entry = catalog[folder]
        amp = va.amplitude(entry["madgraph_process"],
                           expected_pdgs=[n2p[x] for x in entry["incoming"]] + list(entry["pdg_ids_outgoing"]))
        process = dict(entry)                  # rendered under the true folder name in a scratch root, then copied
        sroot = os.path.join(work, "rr_root")
        sdir = os.path.join(sroot, "processes", folder)
        if os.path.lexists(sdir):
            shutil.rmtree(sdir)
        os.makedirs(sdir)
        strings = rv.render_edgelists(gp, process, va.model, amp, os.path.join(sdir, "diagrams"))
        n_png, _ = rv.render_diagrams(gp, process, va.model, amp, os.path.join(sdir, "diagrams"))
        for task in collect_tasks(parton_dir=Path(sroot), subdirs=["without_couplings", "with_couplings"],
                                  output_suffix="adaptive", processes=[folder]):
            process_task(task, crop_margin=16, fixed_budget=None)
        ddir = os.path.join(tmp, "diagrams")
        shutil.copytree(os.path.join(sdir, "diagrams"), ddir)
        shutil.rmtree(sdir)
        n_diag = len(amp.get("diagrams"))
        if len(strings) != n_diag or n_png != 2 * n_diag:
            raise RuntimeError(f"{folder}: {len(strings)} edge lists, {n_png} PNGs, {n_diag} diagrams")
        if edge_multiset(tmp) != edge_multiset(src):
            raise RuntimeError(f"{folder}: re-rendered edge lists differ from the stored prompt")
        for sub in ("without_couplings_adaptive", "with_couplings_adaptive"):
            if len(glob.glob(os.path.join(ddir, sub, "*.png"))) != n_diag:
                raise RuntimeError(f"{folder}: {sub} has the wrong number of images")
        shutil.copy2(os.path.join(src, "metadata.json"), os.path.join(tmp, "metadata.json"))   # last: marks finished
        os.unlink(dst)
        os.rename(tmp, dst)
        done += 1
        print(f"re-rendered {folder}: {n_diag} diagrams", flush=True)
    print(f"done {done}, already done {skipped}, of {len(folders)}")


if __name__ == "__main__":
    main()
