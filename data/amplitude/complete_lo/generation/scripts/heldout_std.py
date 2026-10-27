#!/usr/bin/env python3
"""All-diagram standard of one of the 45 held-out processes whose MadGraph-default target keeps only part of the
diagrams its prompt shows (the held-out part of the 548 processes under "mismatch" in repro/inputs/families_stepA.json).
Evaluation only.

Standard = all tree diagrams (explicit orders QCD<=n QED<=n, n = n_ext - 2: every (QCD, QED) class, with
interference); its prompt = the stored prompt (checked: equal edge-list multisets). The evaluation-only variant
`<folder>__qcd` = the stored default line (the max-QCD class, the stored target's convention) with its own (trimmed)
prompt, on the same rows, so that a held-out test can check that the prediction follows the prompt at fixed particles
and momenta.

events  one MadEvent pool of the all-diagram line (density PDF x |M|^2_all, as for every other standard), dataset
        cards, iseed = python_seed = 10*k+1 with a k unused by the stage camp (1..503) and by heldout_fresh.py
        (541..564);
targets standalone builds of both lines; |M|^2 at alpha_s 0.13 and at the event's alpha_s; nhel=-1 with the explicit
        lab-helicity-sum protection (eval_me.py, as for the variants of generate_variants.py);
checks  the default line reproduces the stored |M|^2 bit for bit on 1000 stored rows; MadGraph's check gauge passes on
        the all-diagram line (with an external b or tau, a relative difference up to 1e-4 is accepted); finite,
        positive targets; no pool row equals a stored row (first 100k) of the process; the standard's edge lists equal
        the stored prompt, those of __qcd the corrected default-class prompt of the stage layout; bridge: the
        all-diagram |M|^2 on 20k stored rows and the effective sample size of w = M_all/M_default there.
output  <root>/processes/<folder>/ and <folder>__qcd/ (stored layout; prompts rendered by render_version.py),
        <root>/extra/provenance/<folder>.json, <root>/extra/bridge/<folder>.npz.

Entry point main(). Run by scripts/hs_task.sh in the stage hs of repro/make_dataset.sh, one array task per line
"folder seed_k" of repro/inputs/hs.txt:
    heldout_std.py --folder ssx_ddx --root $COMPLETE_LO_ROOT/heldout_std --nevents 210000 --seed-k 539
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cv_common as cv  # noqa: E402
import generate_variants as gv  # noqa: E402


def edge_multiset(d):
    return sorted(open(p).read().strip() for p in glob.glob(os.path.join(d, "diagrams", "edgelists", "*.txt")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--nevents", type=int, required=True)
    ap.add_argument("--seed-k", type=int, required=True)
    ap.add_argument("--stored-check-rows", type=int, default=1000)
    ap.add_argument("--bridge-rows", type=int, default=20000)
    ap.add_argument("--keep-work", action="store_true")
    a = ap.parse_args()
    if not (504 <= a.seed_k <= 599) or 541 <= a.seed_k <= 564:
        raise SystemExit("--seed-k must lie in 504..599 outside 541..564 (stage camp 1..503, heldout_fresh 541..564)")
    root, folder = os.path.abspath(a.root), a.folder
    fam = cv.load_families()
    split = json.load(open(os.path.join(cv.PARTON, "test_split.json")))
    held = {f for g in split["interpolation"] + split["extrapolation"] for f in g["folders"]}
    if folder not in held or folder not in set(fam["mismatch"]):
        raise SystemExit(f"{folder} is not a held-out mismatched process")

    wb = os.environ.get("MG5_WORK_BASE") or os.path.join(os.environ.get("TMPDIR", "/tmp"), "hs_work")
    os.makedirs(wb, exist_ok=True)
    os.makedirs(os.path.join(root, "processes"), exist_ok=True)
    gp, ga, pam = cv.load_pipeline(wb, os.path.join(root, "processes"))
    os.chdir(wb)
    gv.MODEL = cv.model_copy(wb)
    gp.SHARED_PARAM_CARDS[gv.MODEL] = gp.SHARED_PARAM_CARDS["sm"]
    entry = {e["folder"]: e for e in json.load(open(os.path.join(cv.PARTON, "process_catalog_sm.json")))}[folder]
    bare = entry["madgraph_process"]
    n2p = ga._load_name_to_pdg()
    pdg_in = [n2p[x] for x in entry["incoming"]]
    pdgs = pdg_in + list(entry["pdg_ids_outgoing"])
    n = len(pdgs) - 2
    lines = {"standard": f"{bare} QCD<={n} QED<={n}", "qcd": bare}
    nproc = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    res = dict(folder=folder, lines=lines, nevents=a.nevents, purpose="held-out evaluation only; never training",
               started=time.strftime("%Y-%m-%dT%H:%M:%S"))
    gv.log(f"{folder}: {lines}")

    mom, als, info = gv.generate_pool(gp, ga, folder, lines["standard"], pdg_in, entry["pdg_ids_outgoing"], a.nevents,
                                      a.seed_k, wb)
    res["events"] = dict(source="pool of the all-diagram line", **info)
    ev, sa = {}, {}
    for v, line in lines.items():
        sa[v] = gv.build(ga, gp, f"{folder}__{v}", line, wb)
        ev[v] = gv.evaluate_parallel(sa[v], pdgs, mom, als, wb, v, hel_rows=0, rot_check=0, nproc=nproc)
    checks = {v: ev[v]["checks"] for v in lines}

    smom, sals, sc, sr = gv.stored_rows(folder, a.stored_check_rows)
    e2 = gv.evaluate(sa["qcd"], pdgs, smom, sals, wb, "stored", original_order=True)
    checks["stored_reproduction"] = dict(rows=len(smom), running_equal=bool(np.array_equal(e2["nhelm1_run"], sr)),
                                         const_equal=bool(np.array_equal(e2["nhelm1_const"], sc)),
                                         maxrel=float(np.max(np.abs(e2["nhelm1_run"] / sr - 1))))
    checks["check_gauge"] = gv.check_gauge(gp, {"standard": lines["standard"]}, wb)
    checks["differs_qcd_vs_standard"] = gv.differs(ev["qcd"]["me_run"], ev["standard"]["me_run"])
    checks["sigma_qcd_over_standard"] = float(np.mean(ev["qcd"]["me_run"] / ev["standard"]["me_run"]))
    fresh = {r.tobytes() for r in mom.reshape(len(mom), -1)}
    st = np.load(os.path.join(cv.STORED, folder, "data_running_alpha.npy"), mmap_mode="r")
    checks["overlap_with_stored_first_100k"] = int(sum(np.ascontiguousarray(st[i, :4 * len(pdgs)]).tobytes() in fresh
                                                       for i in range(min(100000, len(st)))))
    # bridge: all-line |M|^2 on stored rows (density of the default line) and the effective sample size
    bmom, bals, _, bsr = gv.stored_rows(folder, a.bridge_rows)
    eb = gv.evaluate_parallel(sa["standard"], pdgs, bmom, bals, wb, "bridge", hel_rows=0, rot_check=0, nproc=nproc)
    w = eb["me_run"] / bsr
    checks["bridge"] = dict(rows=len(w), ess_over_n=float(w.sum() ** 2 / (w ** 2).sum() / len(w)),
                            sigma_standard_over_qcd_on_stored=float(w.mean()))
    os.makedirs(os.path.join(root, "extra", "bridge"), exist_ok=True)
    np.savez(gv.safe_target(os.path.join(root, "extra", "bridge", f"{folder}.npz"), root),
             me_run_standard=eb["me_run"], me_const_standard=eb["me_const"], rows=np.arange(len(w)),
             description="all-diagram |M|^2 on the first rows of the STORED held-out file (default-line density)")

    fails = []
    for v in lines:
        c = checks[v]
        if not (c["me_const_finite"] and c["me_run_finite"]) or c["me_const_n_nonpositive"] or c["me_run_n_nonpositive"]:
            fails.append(f"{v}: non-finite or non-positive |M|^2")
    sr_ = checks["stored_reproduction"]
    if not (sr_["running_equal"] and sr_["const_equal"]):
        fails.append(f"stored reproduction failed: {sr_}")
    cg = checks["check_gauge"]
    if len(cg.get("verdicts", [])) != 1 or cg["verdicts"][0] != "Passed":
        heavy = any(x in ("b", "b~", "ta-", "ta+") for x in entry["incoming"] + entry["outgoing"])
        if not (heavy and cg.get("rel_diffs") and float(cg["rel_diffs"][0]) <= 1e-4):   # orphan-G0 exception (b, tau)
            fails.append(f"check gauge on the all line: {cg}")
    if checks["overlap_with_stored_first_100k"]:
        fails.append("pool rows coincide with stored rows")
    res["checks"], res["failures"] = checks, fails
    os.makedirs(os.path.join(root, "extra", "provenance"), exist_ok=True)
    gv.safe_json(os.path.join(root, "extra", "provenance", f"{folder}.json"), res, root)
    if fails:
        gv.log("FAILED: " + "; ".join(fails))
        sys.exit(2)

    from render_version import VersionAmplitudes
    va = VersionAmplitudes(gv.MODEL)
    name_to_mass = gp._build_name_to_mass(va.model, gp.SHARED_PARAM_CARDS["sm"])
    written = {}
    for v, vf in (("standard", folder), ("qcd", f"{folder}__qcd")):
        written[vf] = gv.write_version_folder(gp, pam, va, root, entry, vf, lines[v], mom, als, ev[v], name_to_mass)
    if edge_multiset(os.path.join(root, "processes", folder)) != edge_multiset(os.path.join(cv.STORED, folder)):
        fails.append("standard prompt (all-line edge lists) != stored prompt")
    corrected = os.path.join(cv.COMPLETE_LO_ROOT, "processes", folder)       # the corrected prompt of the stage layout
    if edge_multiset(os.path.join(root, "processes", f"{folder}__qcd")) != edge_multiset(corrected):
        fails.append("qcd-variant prompt != the corrected default-class prompt")
    res["folders"] = written
    if fails:
        res["failures"] = fails
        for vf in written:
            import shutil
            shutil.rmtree(os.path.join(root, "processes", vf), ignore_errors=True)
        gv.safe_json(os.path.join(root, "extra", "provenance", f"{folder}.json"), res, root)
        gv.log("FAILED: " + "; ".join(fails))
        sys.exit(2)
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    gv.safe_json(os.path.join(root, "extra", "provenance", f"{folder}.json"), res, root)
    if not a.keep_work:
        for v in lines:
            gp.clean_directory(sa[v])
    gv.log("done")


if __name__ == "__main__":
    main()
