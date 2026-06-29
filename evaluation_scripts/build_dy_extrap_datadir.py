#!/usr/bin/env python
"""Build a local *extended* DY data dir for off-registry mass sampling.

The text and mass-adapter conditioning methods condition on a continuous mass
(``metadata.json::proc_str`` = the text prompt, ``scan_value`` = the mass-adapter
MLP input), so they can be sampled at masses for which we have **no real dataset**.
This script mirrors the shared DY data layout but adds *virtual* sample-only masses:

  <OUT>/metadata/processes.json   real 36 (ids 0-35, verbatim) + virtual N (ids 36..)
  <OUT>/metadata/particles.json   symlink -> real
  <OUT>/processes/DY_mz_<m>/       real      = symlink -> real dir
                                   virtual   = synth metadata.json (proc_str/scan_value=m)
                                               + tiny placeholder momenta.npy

The placeholder momenta only satisfy the loader's ``momenta.npy`` requirement
(``partonlevel/data.py``); they never enter a sample (sampling is conditioning-driven)
and the virtual masses are marked ``exclude_from_training`` so they don't touch
normalization. Point a DY eval config at it via ``data.parton_dir=<OUT>``.

The real 36 keep their original registry ids 0-35, so a checkpoint trained against the
36-proc registry still aligns; the larger 54-row registry is absorbed by the
registry-pad in ``_load_checkpoint_into_model`` (the new rows are never read because
text skips the categorical embedding and mass-adapter replaces it).
"""
import argparse
import json
import os
import shutil

import numpy as np

# DY dataset root, resolved from the environment (see README).
_DATA_ROOT = os.environ.get(
    "JETLLM_DATA", os.path.join(os.environ.get("JETLLM_ROOT", "."), "data")
)
REAL = os.path.join(_DATA_ROOT, "DY")
# requested scan for text / mass-adapter = the FULL 70..150 in 1-GeV steps (81 masses).
# virtual = requested masses that have no real dataset (real = 80..110, 115, 120, 130, 140, 150).
VIRTUAL_MASSES = (
    list(range(60, 80))                       # 60-79
    + list(range(121, 130))                   # 121-129
    + list(range(131, 140))                   # 131-139
    + list(range(141, 150))                   # 141-149
)
# NOTE: mass ids 111-114 and 116-119 are real (symlinked) masses, not virtual.


def _nearest(m: int, reals: list[int]) -> int:
    return min(reals, key=lambda r: (abs(r - m), r))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./dy_extrap_data")
    ap.add_argument("--placeholder-events", type=int, default=1024)
    args = ap.parse_args()
    out = args.out

    with open(os.path.join(REAL, "metadata", "processes.json")) as f:
        reg = json.load(f)
    real_entries = reg["processes"]  # ids 0..35, verbatim order (keep!)
    real_masses = sorted(int(e["folder"].split("_")[-1]) for e in real_entries)
    # particle-id fields are identical across DY procs -> reuse as the virtual template
    tmpl_ids = {
        k: real_entries[0][k]
        for k in ("madgraph_process", "incoming_ids", "outgoing_ids", "intermediate_ids")
    }
    with open(os.path.join(REAL, "processes", real_entries[0]["folder"], "metadata.json")) as f:
        meta_tmpl = json.load(f)

    os.makedirs(os.path.join(out, "metadata"), exist_ok=True)
    os.makedirs(os.path.join(out, "processes"), exist_ok=True)

    # particles.json -> symlink
    pj = os.path.join(out, "metadata", "particles.json")
    if os.path.lexists(pj):
        os.remove(pj)
    os.symlink(os.path.join(REAL, "metadata", "particles.json"), pj)

    # real processes -> symlink the whole dir
    for e in real_entries:
        link = os.path.join(out, "processes", e["folder"])
        if os.path.lexists(link):
            # a prior build may have left a real DIR here (a virtual mass that since
            # gained a real dataset, e.g. 111-119) — rmtree it; else it's a symlink/file.
            if os.path.isdir(link) and not os.path.islink(link):
                shutil.rmtree(link)
            else:
                os.remove(link)
        os.symlink(os.path.join(REAL, "processes", e["folder"]), link)

    # virtual processes -> synth metadata + placeholder momenta + registry entry
    new_entries = []
    next_id = len(real_entries)
    for m in VIRTUAL_MASSES:
        folder = f"DY_mz_{m}"
        pdir = os.path.join(out, "processes", folder)
        os.makedirs(pdir, exist_ok=True)
        md = dict(meta_tmpl)
        md["proc_str"] = str(m)          # text prompt
        md["scan_value"] = float(m)      # mass-adapter input
        md["num_events"] = args.placeholder_events
        with open(os.path.join(pdir, "metadata.json"), "w") as f:
            json.dump(md, f, indent=2)
        src = os.path.join(REAL, "processes", f"DY_mz_{_nearest(m, real_masses)}", "momenta.npy")
        placeholder = np.ascontiguousarray(np.load(src, mmap_mode="r")[: args.placeholder_events])
        np.save(os.path.join(pdir, "momenta.npy"), placeholder)
        new_entries.append({"id": next_id, "folder": folder, **tmpl_ids})
        next_id += 1

    ext = {
        "num_processes": len(real_entries) + len(new_entries),
        "processes": real_entries + new_entries,
    }
    with open(os.path.join(out, "metadata", "processes.json"), "w") as f:
        json.dump(ext, f, indent=2)

    folders = [e["folder"] for e in ext["processes"]]
    print(f"Built {out}")
    print(f"  {len(real_entries)} real (symlinked) + {len(new_entries)} virtual = {ext['num_processes']} procs")
    print(f"  virtual: {[e['folder'] for e in new_entries]}")
    # the data.procs list for text/MA configs (all 54, sorted by mass for readability)
    by_mass = sorted(folders, key=lambda s: int(s.split('_')[-1]))
    print(f"  data.procs (54): [{','.join(by_mass)}]")


if __name__ == "__main__":
    main()
