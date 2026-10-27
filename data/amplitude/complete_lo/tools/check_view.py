"""Pre-job check of a view of the Complete-LO dataset (data/amplitude/complete_lo/README.md): what the loader would
train on must be exactly what the frozen lookup file allows, and nothing held out, check-only or evaluation-only may
be among it. Run it after building a view and before every training or evaluation job on it (exit status 1 on any
problem); run_scripts/amplitude/check_dataset.py runs it, and every training job runs that check first. Main
function: check_view(view_root, kind), which lists the problems; build_views.py also uses expected and verify_frozen.

Rules (frozen before any training, hashes in standard_versions.FROZEN.txt; recorded in the dataset's RELEASE_NOTE.md,
section 3):
  * standards view  (in-out, species-only): training = the standard of every training process (1352).
    These encodings cannot tell a variant from its standard (same particles, same momenta, different targets),
    so a variant there would only be label noise.
  * diagrams view   (edge-list, in-interm-out, image): training = standards + the "training_variants" (1352 + 950).
  * both views: held out = the 149 held-out standards (data/parton/test_split.json; the 45 changed ones live in
    heldout_std/), marked by test_split_eval.json. Held-out processes never reach training, not even a
    normalisation constant.
  * in no view: the 199 "check_only_variants" and the 45 "eval_only_variants" (<f>__qcd). They are only evaluated,
    after training.

Why check-only variants are never trained (rule: a variant trains only if >= 1% of its shared rows have
|ln(M_variant / M_standard)| > 0.05; else check only; w4_rule in standard_versions.json, w4/w4_rule.json):
  1. Below the network's resolution. A check-only variant equals its standard within 5% on at least 99% of its rows
     (median difference 7e-4 in ln|M|^2), while the trained networks' error is 0.25-0.33 in ln|M|^2 (pooled RMSE on
     the seen processes). The pair carries no learnable prompt signal; it would only teach "this prompt difference
     changes nothing", which holds here (the missing diagrams are suppressed by their couplings, or one class
     dominates through a resonance) but not in general.
  2. Weight and compute. Variants share their standard's events, so training both would count the process twice.
  3. A test instead. The cut has the opposite bias (every trained variant differs from its standard, so a network
     could learn "any prompt change changes the number"); the check-only pairs measure exactly that: the prediction
     must stay the same for both prompts, within the true difference.
  4. Fixed before training, from data only, with a hash (standard_versions.FROZEN.txt): never tuned to results.
  Per row, not per cross section: bbx_aemep__zboson carries 98.6% of sigma but differs by more than 5% on 25% of its
  rows, so it trains. 16 variants lie between 0.8% and 1.25% of rows (binomial error ~0.02%); flavour partners can
  fall on different sides, a deliberate consequence of a fixed cut.

Usage:  COMPLETE_LO_ROOT=<dataset folder> python check_view.py VIEW_ROOT {standards|diagrams}
        (the dataset folder is complete_lo_root in config/servers/<server>.ini; check_dataset.py sets COMPLETE_LO_ROOT)
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

# the dataset folder on this server; no default, so the check never reads another server's copy
COMPLETE_LO_ROOT = (os.environ.get("COMPLETE_LO_ROOT")
                    or sys.exit("check_view.py: set COMPLETE_LO_ROOT to the dataset folder (complete_lo_root)"))
FROZEN = os.path.join(COMPLETE_LO_ROOT, "parton", "standard_versions.FROZEN.txt")
LOOKUP = os.path.join(COMPLETE_LO_ROOT, "parton", "standard_versions.json")
SPLIT = os.path.join(COMPLETE_LO_ROOT, "parton", "test_split_eval.json")
REGISTRY = os.path.join(COMPLETE_LO_ROOT, "parton", "metadata", "processes.json")
AMP_FILE = "data_running_alpha.npy"
KINDS = ("standards", "diagrams")
EXPECTED_COUNTS = {"standards": (1352, 149), "diagrams": (1352 + 950, 149)}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen() -> dict[str, str]:
    """sha256 of every file listed in standard_versions.FROZEN.txt (paths relative to COMPLETE_LO_ROOT) must match."""
    frozen, bad = {}, []
    with open(FROZEN) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            digest, rel = line.split()
            frozen[rel] = digest
            if sha256(os.path.join(COMPLETE_LO_ROOT, rel)) != digest:
                bad.append(rel)
    if bad or not frozen:
        raise SystemExit(f"FROZEN check failed for {bad or 'an empty list'} ({FROZEN})")
    return frozen


def expected(kind: str) -> dict:
    """Folder -> (tree, role) for the training view `kind`, from the frozen lookup file; and the excluded sets."""
    if kind not in KINDS:
        raise SystemExit(f"kind {kind!r}; valid: {KINDS}")
    procs = json.load(open(LOOKUP))["processes"]
    train, held, check_only, eval_only = {}, {}, set(), set()
    for name, e in procs.items():
        tree = e["tree"]
        if e["held_out"]:
            held[e["standard"]] = (tree, "held-out standard")
            eval_only.update(e.get("eval_only_variants", []))
            continue
        train[e["standard"]] = (tree, "standard")
        check_only.update(e.get("check_only_variants", []))
        if kind == "diagrams":
            for v in e.get("training_variants", []):
                train[v] = (tree, "training variant")
    return {"train": train, "held": held, "check_only": check_only, "eval_only": eval_only}


def split_held_out() -> set[str]:
    split = json.load(open(SPLIT))
    return {f for kind in ("interpolation", "extrapolation") for g in split.get(kind, []) for f in g.get("folders", [])}


def check_view(view_root: str, kind: str) -> list[str]:
    """All problems of the view (empty list = OK); prints the counts."""
    verify_frozen()
    exp = expected(kind)
    held_split = split_held_out()
    registry = {p["folder"] for p in json.load(open(REGISTRY))["processes"]}
    pdir = os.path.join(view_root, "processes")
    entries = sorted(os.listdir(pdir))
    loaded = [d for d in entries if os.path.isfile(os.path.join(pdir, d, AMP_FILE))]   # what the loader lists
    errors = []
    silent = sorted(set(entries) - set(loaded))
    if silent:
        errors.append(f"{len(silent)} entries without {AMP_FILE} (the loader would skip them silently): {silent[:5]}")
    allowed = set(exp["train"]) | set(exp["held"])
    if set(loaded) != allowed:
        errors.append(f"view differs from the lookup: missing {sorted(allowed - set(loaded))[:5]}, "
                      f"extra {sorted(set(loaded) - allowed)[:5]}")
    training = [d for d in loaded if d not in held_split]
    held = [d for d in loaded if d in held_split]
    if set(training) != set(exp["train"]):
        errors.append(f"training set differs: missing {sorted(set(exp['train']) - set(training))[:5]}, "
                      f"extra {sorted(set(training) - set(exp['train']))[:5]}")
    if set(held) != set(exp["held"]):
        errors.append(f"held-out set differs: {sorted(set(held) ^ set(exp['held']))[:5]}")
    for label, names in (("check-only", exp["check_only"]), ("evaluation-only", exp["eval_only"])):
        found = sorted(set(entries) & names)
        if found:
            errors.append(f"{len(found)} {label} folders in a training view: {found[:5]}")
    leaked = sorted(d for d in training if d in exp["held"] or d.endswith("__qcd") or d in exp["eval_only"])
    if leaked:
        errors.append(f"held-out or evaluation-only folders among the training processes: {leaked[:5]}")
    for d in loaded:
        tree = (exp["train"].get(d) or exp["held"].get(d) or (None,))[0]
        if tree is None:                     # not allowed at all: reported above as "extra"
            continue
        path = os.path.join(pdir, d)
        if (not os.path.islink(path)
                or os.path.realpath(path) != os.path.realpath(os.path.join(COMPLETE_LO_ROOT, tree, d))):
            errors.append(f"{d}: not a link to {tree}/{d} (points to {os.path.realpath(path)})")
    missing_reg = sorted(set(loaded) - registry)
    if missing_reg:
        errors.append(f"not in the registry {REGISTRY}: {missing_reg[:5]}")
    n_train, n_held = EXPECTED_COUNTS[kind]
    if (len(training), len(held)) != (n_train, n_held):
        errors.append(f"counts {len(training)} training / {len(held)} held out, expected {n_train} / {n_held}")
    roles = {}
    for d in training:
        role = exp["train"].get(d, (None, "NOT ALLOWED"))[1]
        roles[role] = roles.get(role, 0) + 1
    n_hstd = sum(1 for d in held if exp["held"].get(d, ("not allowed",))[0] == "heldout_std/processes")
    n_excluded = len(set(entries) & (exp["check_only"] | exp["eval_only"]))
    print(f"{view_root} [{kind}]: {len(loaded)} folders; training {len(training)} {roles}; held out {len(held)} "
          f"({n_hstd} from heldout_std); check-only or evaluation-only folders in the view: {n_excluded}; "
          f"frozen files verified")
    return errors


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    problems = check_view(sys.argv[1], sys.argv[2])
    for p in problems:
        print(f"!! {p}")
    print("CHECK OK" if not problems else f"CHECK FAILED ({len(problems)} problems)")
    sys.exit(1 if problems else 0)
