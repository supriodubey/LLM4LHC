#!/usr/bin/env python3
"""Lists the tasks of the stage camp (generate_variants.py, one per line of the task list) that need a rerun: no
readable checks file (ROOT/extra/checks/<folder>.json), no 'finished' entry, or failures.

Usage: resubmit_list.py ROOT LIST, with ROOT the dataset root and LIST the stage's task list
(ROOT/repro_lists/camp.txt). Prints the 0-based line numbers as a comma-separated Slurm array list ("none" if no task
needs a rerun), the value for --tasks of repro/make_dataset.sh with --from camp or --only camp
(data/amplitude/complete_lo/generation/README.md). Tasks that failed a physics check (not a crash) also go to stderr,
since a rerun would fail the same way.
"""
import json, os, sys
root, lst = sys.argv[1], sys.argv[2]
idx = []
for i, line in enumerate(open(lst)):
    f = line.split()[0]
    p = os.path.join(root, "extra", "checks", f"{f}.json")
    try:
        d = json.load(open(p)) if os.path.isfile(p) else {}
    except json.JSONDecodeError:
        d = {}
    if "finished" not in d or d.get("failures"):
        idx.append(i)
        if d.get("failures") and "checks" in d and not d.get("crash"):
            print(f"physics-check failure (rerun will repeat it): {f}: {d['failures'][:1]}", file=sys.stderr)
print(",".join(map(str, idx)) if idx else "none")
