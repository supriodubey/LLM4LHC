#!/usr/bin/env python3
"""Writes parton/test_split_eval.json, the held-out list of the Complete-LO dataset
(data/amplitude/complete_lo/README.md): the stock test_split.json unchanged, plus one extrapolation group with the 45
evaluation-only <f>__qcd folders of heldout_std/. No run may train on these folders, so every run that can see them
(a loader pointed at heldout_std/ or at a tree that contains them) uses this file as data.exclude_from_training_file.

Usage: make_eval_split.py ROOT, with ROOT the dataset root. Stage post_std, after post_std.py
(data/amplitude/complete_lo/generation/README.md).
"""
import json, os, sys
root = os.path.abspath(sys.argv[1])
sp = json.load(open(os.path.join(root, "parton", "test_split.json")))
qcd = sorted(f for f in os.listdir(os.path.join(root, "heldout_std", "processes")) if f.endswith("__qcd"))
assert len(qcd) == 45
out = dict(sp)
out["extrapolation"] = list(sp["extrapolation"]) + [{
    "group": "evaluation-only restricted variants of held-out processes",
    "motivation": "Default (max-QCD) coupling-order class of the 45 held-out processes whose all-diagram standard is in "
                  "heldout_std; same events as the standard, prompt = the restricted diagrams. Never training: tests "
                  "that the prediction follows the prompt at fixed particles and momenta.",
    "folders": qcd}]
p = os.path.join(root, "parton", "test_split_eval.json")
json.dump(out, open(p + ".tmp", "w"), indent=2); os.replace(p + ".tmp", p)
print("written", p, "groups", len(out["interpolation"]) + len(out["extrapolation"]),
      "folders", sum(len(g["folders"]) for g in out["interpolation"] + out["extrapolation"]))
