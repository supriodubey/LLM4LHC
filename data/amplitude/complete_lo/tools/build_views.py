"""Build the two views of the Complete-LO dataset (data/amplitude/complete_lo/README.md): folders of links into the
dataset folder; nothing is copied, and the dataset stays read-only.

  ROOT/standards/processes/<folder>  for in-out and species-only: the 1352 training standards + 149 held-out standards
  ROOT/diagrams/processes/<folder>   for edge-list, in-interm-out, image: the above + the 950 training variants

build(root, kind, frozen) makes one view. Every link points to the folder named in the frozen lookup file
(<dataset folder>/parton/standard_versions.json): the standard of a family-b process is <f>__all, of the 45 changed
held-out processes heldout_std/processes/<f>, of every other process the folder itself. The check-only (199) and
evaluation-only (45 <f>__qcd) variants are in no view; check_view.py gives the rules and the reasons. The frozen
hashes are verified first (check_view.verify_frozen), and the finished view must pass check_view.check_view, else the
script stops.

A run on a view gets (src/utils/servers.py; run_scripts/amplitude/train.slurm passes them on)
  data.amplitude_dir=ROOT/<kind>
  data.parton_dir=<checkout>/data/amplitude/complete_lo/parton                (registry, 2695 ids)
  data.exclude_from_training_file=<checkout>/data/amplitude/complete_lo/parton/test_split_eval.json
  data.max_events_per_process=120000
The two parton files are copies of those in <dataset folder>/parton; run_scripts/amplitude/check_dataset.py keeps them
identical.

Usage:  COMPLETE_LO_ROOT=<dataset folder> COMPLETE_LO_VIEWS=<views folder> python build_views.py [ROOT]
        (ROOT defaults to $COMPLETE_LO_VIEWS)
        (the folders are complete_lo_root and complete_lo_views in config/servers/<server>.ini)
Refuses an existing ROOT/<kind>.
"""

from __future__ import annotations

import datetime
import json
import os
import sys

from check_view import KINDS, COMPLETE_LO_ROOT, check_view, expected, verify_frozen

DEFAULT_ROOT = os.environ.get("COMPLETE_LO_VIEWS", "")


def build(root: str, kind: str, frozen: dict[str, str]) -> None:
    out = os.path.join(root, kind)
    if os.path.exists(out):
        raise SystemExit(f"{out} exists -- not overwritten")
    exp = expected(kind)
    os.makedirs(os.path.join(out, "processes"))
    for name, (tree, _role) in sorted({**exp["train"], **exp["held"]}.items()):
        target = os.path.join(COMPLETE_LO_ROOT, tree, name)
        if not os.path.isfile(os.path.join(target, "data_running_alpha.npy")):
            raise SystemExit(f"{target} has no data_running_alpha.npy")
        os.symlink(target, os.path.join(out, "processes", name))
    manifest = {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "kind": kind,
        "encodings": ("in-out, species-only" if kind == "standards" else "edge-list, in-interm-out, image"),
        "dataset": COMPLETE_LO_ROOT,
        "frozen_sha256": frozen,
        "split_file": os.path.join(COMPLETE_LO_ROOT, "parton", "test_split_eval.json"),
        "registry": os.path.join(COMPLETE_LO_ROOT, "parton", "metadata", "processes.json"),
        "counts": {"training": len(exp["train"]), "held_out": len(exp["held"]),
                   "excluded_check_only": len(exp["check_only"]), "excluded_eval_only": len(exp["eval_only"])},
        "training": sorted(exp["train"]),
        "held_out": sorted(exp["held"]),
        "rules": "check_view.py docstring; README.md",
    }
    with open(os.path.join(out, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    problems = check_view(out, kind)
    if problems:
        raise SystemExit(f"{out} failed its check: {problems}")
    print(f"{out}: built and checked")


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ROOT
    if not root:
        raise SystemExit("build_views.py: set COMPLETE_LO_VIEWS to the views folder, or give it as ROOT")
    frozen = verify_frozen()
    for kind in KINDS:
        build(root, kind, frozen)
