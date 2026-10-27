#!/usr/bin/env python3
"""Fresh events for one held-out process whose stored data files equal those of a training process (its twin), so
that its held-out score does not rest on training events. Evaluation only: the output never enters training; the
stored held-out folder and test_split.json stay unchanged.

A twin has byte-identical data files: the same momenta and |M|^2, only the particle labels differ. The
MadGraph-default store was generated with iseed = 0, which is why twins are identical. The twins of each held-out
process are listed in $COMPLETE_LO_ROOT/parton/twin_flags.json ($COMPLETE_LO_ROOT = the dataset root; written by
repro/twin_flags.py).

Per process:
  events  one MadEvent pool (generate_variants.generate_pool) of the stored generation line (the catalog's
          madgraph_process, the line the stored events were generated with), with the dataset cards (run_card.dat,
          param_card_sm.dat) and a unique, recorded iseed = python_seed;
  target  the standalone output of the same line: |M|^2 at alpha_s = 0.13 and at the event's running alpha_s, lab
          frame; nhel=-1, replaced per row by the explicit lab helicity sum where the two disagree (eval_me.py, as
          for the variants of generate_variants.py);
  checks  the line reproduces the stored |M|^2 bit for bit on 1000 stored rows (in the call order of the
          MadGraph-default generator); finite, positive targets; no fresh row equals a stored row of the process or
          of its twins (first 100k stored rows). --accept-stored-roundoff accepts a stored reproduction within a given
          maximum relative deviation if no stored row misses helicities, and records it (the exception for
          ssx_wpemvex in repro/inputs/exceptions.tsv);
  output  <root>/processes/<folder>/ in the stored layout: data_const_alpha.npy, data_running_alpha.npy, and
          metadata.json and diagrams/ copied from $COMPLETE_LO_ROOT/processes/<folder> of the stage layout (the stored
          prompt, corrected where it shows dropped diagrams; num_events and the value ranges updated); provenance in
          <root>/extra/provenance/<folder>.json.

Entry point main(). Run by scripts/hf_task.sh in the stages hf and hf_exc of repro/make_dataset.sh, one array task
per line "folder seed_k" of repro/inputs/hf.txt:
    heldout_fresh.py --folder bbx_mummup --root $COMPLETE_LO_ROOT/heldout_fresh --nevents 210000 --seed-k 547
                     [--keep-work]
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cv_common as cv  # noqa: E402
import generate_variants as gv  # noqa: E402

TWINS = os.path.join(cv.COMPLETE_LO_ROOT, "parton", "twin_flags.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--root", required=True, help="output root, e.g. $COMPLETE_LO_ROOT/heldout_fresh")
    ap.add_argument("--nevents", type=int, required=True)
    ap.add_argument("--seed-k", type=int, required=True,
                    help="seed index for generate_pool (iseed = 10*(k+600*attempt)+1); stage camp used k = 1..503")
    ap.add_argument("--stored-check-rows", type=int, default=1000)
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--accept-stored-roundoff", type=float, default=0.0,
                    help="the exception of ssx_wpemvex (repro/inputs/exceptions.tsv): accept a stored "
                         "reproduction that is not bit-exact if the max relative deviation is <= this value and "
                         "no stored row misses helicities; recorded in the provenance file. Default 0: bit-exact "
                         "required.")
    a = ap.parse_args()
    if not 504 <= a.seed_k <= 599:
        raise SystemExit("--seed-k must lie in 504..599 (1..503 are the pools of stage camp)")

    root = os.path.abspath(a.root)
    folder = a.folder
    twins = json.load(open(TWINS))["heldout"]
    if folder not in twins:
        raise SystemExit(f"{folder} is not a held-out process with a training twin ({TWINS})")
    split = json.load(open(os.path.join(cv.PARTON, "test_split.json")))
    held = {f for g in split["interpolation"] + split["extrapolation"] for f in g["folders"]}
    assert folder in held

    work_base = os.environ.get("MG5_WORK_BASE") or os.path.join(os.environ.get("TMPDIR", "/tmp"), "hf_work")
    os.makedirs(work_base, exist_ok=True)
    os.makedirs(os.path.join(root, "processes"), exist_ok=True)
    gp, ga, pam = cv.load_pipeline(work_base, os.path.join(root, "processes"))
    os.chdir(work_base)
    gv.MODEL = cv.model_copy(work_base)
    gp.SHARED_PARAM_CARDS[gv.MODEL] = gp.SHARED_PARAM_CARDS["sm"]

    catalog = {e["folder"]: e for e in json.load(open(os.path.join(cv.PARTON, "process_catalog_sm.json")))}
    entry = catalog[folder]
    line = entry["madgraph_process"]
    stored_meta = json.load(open(os.path.join(cv.STORED, folder, "metadata.json")))
    if stored_meta["madgraph_process"] != line:
        raise RuntimeError(f"catalog line {line!r} != stored metadata {stored_meta['madgraph_process']!r}")
    n2p = ga._load_name_to_pdg()
    pdg_in = [n2p[x] for x in entry["incoming"]]
    pdgs = pdg_in + entry["pdg_ids_outgoing"]
    N = a.nevents
    res = dict(folder=folder, line=line, nevents=N, purpose="evaluation only; never training",
               twins=twins[folder]["twins"], started=time.strftime("%Y-%m-%dT%H:%M:%S"))
    gv.log(f"{folder}: {line}")

    # events: the stored generation line, unique recorded seeds
    mom, als, info = gv.generate_pool(gp, ga, folder, line, pdg_in, entry["pdg_ids_outgoing"], N, a.seed_k, work_base)
    res["events"] = dict(source="fresh pool of the stored generation line", **info)

    # target
    sa = gv.build(ga, gp, f"{folder}__fresh", line, work_base)
    ev = gv.evaluate_parallel(sa, pdgs, mom, als, work_base, "fresh", hel_rows=0, rot_check=0,
                              nproc=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    checks = {"target": ev["checks"]}

    # stored reproduction (the same line reproduces the stored held-out |M|^2 exactly)
    smom, sals, sc, sr = gv.stored_rows(folder, a.stored_check_rows)
    e2 = gv.evaluate(sa, pdgs, smom, sals, work_base, "stored", original_order=True)
    checks["stored_reproduction"] = dict(rows=len(smom), running_equal=bool(np.array_equal(e2["nhelm1_run"], sr)),
                                         const_equal=bool(np.array_equal(e2["nhelm1_const"], sc)))
    rel = np.abs(e2["nhelm1_run"] / sr - 1)
    rel_sum = np.abs(e2["labsum_run"] / sr - 1)
    checks["stored_reproduction"].update(
        n_rows_differ=int(np.sum(rel > 0)), maxrel=float(rel.max()), medianrel=float(np.median(rel)),
        first_rows_differ=[int(i) for i in np.where(rel > 0)[0][:10]],
        explicit_sum_vs_stored_maxrel=float(rel_sum.max()), stored_rows_missing_helicities=e2["checks"]["n_missing_helicities"])

    # independence: no fresh row equals a stored row of this process or of its twins
    nrow = 100000
    fresh = {r.tobytes() for r in mom.reshape(len(mom), -1)}
    overlap = {}
    for f in [folder] + twins[folder]["twins"]:
        s = np.load(os.path.join(cv.STORED, f, "data_running_alpha.npy"), mmap_mode="r")
        npart = (s.shape[1] - 2) // 4
        overlap[f] = int(sum(np.ascontiguousarray(s[i, :4 * npart]).tobytes() in fresh for i in range(min(nrow, len(s)))))
    checks["overlap_with_stored_first_100k"] = overlap

    fails = []
    c = checks["target"]
    if not (c["me_const_finite"] and c["me_run_finite"]) or c["me_const_n_nonpositive"] or c["me_run_n_nonpositive"]:
        fails.append("non-finite or non-positive |M|^2")
    sr_ = checks["stored_reproduction"]
    if not (sr_["running_equal"] and sr_["const_equal"]):
        if a.accept_stored_roundoff > 0 and sr_["maxrel"] <= a.accept_stored_roundoff \
                and sr_["explicit_sum_vs_stored_maxrel"] <= a.accept_stored_roundoff \
                and sr_["stored_rows_missing_helicities"] == 0:
            sr_["accepted_exception"] = (
                f"not bit-exact: {sr_['n_rows_differ']}/{sr_['rows']} rows differ, max rel {sr_['maxrel']:.2e} "
                f"<= {a.accept_stored_roundoff:g}; accepted as an exception (repro/inputs/exceptions.tsv). "
                "Same deviation on both CPU types (milan, genoa) and with the twin line (s s~ > w+ mu- vm~); no "
                "stored row misses helicities; cause not identified "
                "(hypothesis: a different helicity summation order in the original evaluation).")
        else:
            fails.append(f"stored reproduction failed: {sr_}")
    if any(overlap.values()):
        fails.append(f"fresh rows coincide with stored rows: {overlap}")
    res["checks"], res["failures"] = checks, fails
    os.makedirs(os.path.join(root, "extra", "provenance"), exist_ok=True)
    gv.safe_json(os.path.join(root, "extra", "provenance", f"{folder}.json"), res, root)
    if fails:
        gv.log("FAILED: " + "; ".join(fails))
        sys.exit(2)

    # write the folder in the stored layout
    outdir = os.path.join(root, "processes", folder)
    gv.prepare_folder(outdir, root)
    n = len(mom)
    flat = mom.reshape(n, -1)
    const = np.concatenate([flat, np.full((n, 1), cv.ALPHA_S_FIXED), ev["me_const"][:, None]], axis=1)
    run = np.concatenate([flat, als[:, None], ev["me_run"][:, None]], axis=1)
    gv.safe_save(os.path.join(outdir, "data_const_alpha.npy"), const, root)
    gv.safe_save(os.path.join(outdir, "data_running_alpha.npy"), run, root)
    src = os.path.join(cv.COMPLETE_LO_ROOT, "processes", folder)          # stage layout: prompt corrected where needed
    shutil.copytree(os.path.join(src, "diagrams"), os.path.join(outdir, "diagrams"), symlinks=False)
    meta = json.load(open(os.path.join(src, "metadata.json")))
    meta["num_events"] = n
    meta["alpha_s_running_range"] = [float(als.min()), float(als.max())]
    meta["me2_const_range"] = [float(ev["me_const"].min()), float(ev["me_const"].max())]
    meta["me2_running_range"] = [float(ev["me_run"].min()), float(ev["me_run"].max())]
    gv.safe_json(os.path.join(outdir, "metadata.json"), meta, root, indent=2)
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    gv.safe_json(os.path.join(root, "extra", "provenance", f"{folder}.json"), res, root)
    if not a.keep_work:
        gp.clean_directory(sa)
    gv.log("done")


if __name__ == "__main__":
    main()
