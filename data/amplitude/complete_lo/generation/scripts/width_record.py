#!/usr/bin/env python3
"""Size of the fixed-width effects of one held-out all-diagram standard (heldout_std.py), recorded next to it. The
data files stay unchanged.

On all rows of the standard folder, the same all-diagram line (read from its provenance file) is evaluated with all
widths 0 (DECAY 6, 23, 24, 25 = 0; lab frame) and with the dataset widths in the partonic CM frame. This records the
size of the fixed-width effects (resonant W/t/Z propagators; fixed Gamma_W in t-channel W with photon exchange).
Output: <root>/extra/width/<folder>.npz (+ .json summary: quantiles of |fixed/zero - 1| and |lab/CM - 1|). Exits
with status 2 unless the fixed-width lab recomputation reproduces both data files bit for bit on the first 1000 rows
and the zero-width target (running alpha_s) is finite and positive.

Entry point main(); it reuses zero_width_card and run_eval of width_extras.py. Run by scripts/wr_task.sh in the stage
wr of repro/make_dataset.sh, one array task per folder of repro/inputs/wr.txt (15 standards):
    width_record.py --folder ssx_duxwp --root $COMPLETE_LO_ROOT/heldout_std
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cv_common as cv  # noqa: E402
import generate_variants as gv  # noqa: E402
import width_extras as we  # noqa: E402
from eval_me import boost_to_cm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--root", required=True)
    a = ap.parse_args()
    root, f = os.path.abspath(a.root), a.folder
    pv = json.load(open(os.path.join(root, "extra", "provenance", f"{f}.json")))
    line = pv["lines"]["standard"]
    wb = os.environ.get("MG5_WORK_BASE") or os.path.join(os.environ.get("TMPDIR", "/tmp"), "wr_work")
    os.makedirs(wb, exist_ok=True)
    gp, ga, pam = cv.load_pipeline(wb, os.path.join(wb, "out"))
    os.chdir(wb)
    gv.MODEL = cv.model_copy(wb)
    gp.SHARED_PARAM_CARDS[gv.MODEL] = gp.SHARED_PARAM_CARDS["sm"]
    entry = {e["folder"]: e for e in json.load(open(os.path.join(cv.PARTON, "process_catalog_sm.json")))}[f]
    n2p = ga._load_name_to_pdg()
    pdgs = [n2p[x] for x in entry["incoming"]] + list(entry["pdg_ids_outgoing"])
    nproc = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    d = np.load(os.path.join(root, "processes", f, "data_running_alpha.npy"))
    c = np.load(os.path.join(root, "processes", f, "data_const_alpha.npy"), mmap_mode="r")
    npart = len(pdgs)
    mom = d[:, :4 * npart].reshape(len(d), npart, 4)
    als = d[:, 4 * npart].copy()
    sa = gv.build(ga, gp, f"{f}__wr", line, wb)
    card = os.path.join(sa, "Cards", "param_card.dat")
    card0 = os.path.join(sa, "Cards", "param_card_zero_widths.dat")
    we.zero_width_card(card, card0)
    k = 1000
    lc, lr, _ = we.run_eval(sa, card, pdgs, mom[:k], als[:k], wb, "lab", nproc)
    rep = dict(rows=k, run=bool(np.array_equal(lr, d[:k, -1])), const=bool(np.array_equal(lc, c[:k, -1])))
    cm = np.stack([boost_to_cm(p) for p in mom])
    mc_cm, mr_cm, _ = we.run_eval(sa, card, pdgs, cm, als, wb, "cm", nproc)
    mc_g0, mr_g0, _ = we.run_eval(sa, card0, pdgs, mom, als, wb, "g0", nproc)
    q = lambda v: {p: float(np.quantile(v, float(p))) for p in ("0.5", "0.99", "0.999")} | {"max": float(v.max()),
                                                                                           "frac_gt_5e-3": float(np.mean(v > 5e-3))}
    res = dict(folder=f, line=line, rows=len(d), data_reproduced=rep,
               fixed_vs_zero_width=q(np.abs(d[:, -1] / mr_g0 - 1)), lab_vs_cm=q(np.abs(d[:, -1] / mr_cm - 1)),
               finite=bool(np.all(np.isfinite(mr_g0)) and np.all(mr_g0 > 0)), finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    out = os.path.join(root, "extra", "width")
    os.makedirs(out, exist_ok=True)
    np.savez(gv.safe_target(os.path.join(out, f"{f}.npz"), root), me_const_g0=mc_g0, me_run_g0=mr_g0,
             me_const_cm=mc_cm, me_run_cm=mr_cm,
             description="rows as the standard's data files; *_g0: all widths 0 (lab); *_cm: dataset widths, partonic CM")
    gv.safe_json(os.path.join(out, f"{f}.json"), res, root)
    gp.clean_directory(sa)
    gv.log("done " + json.dumps(res))
    if not (rep["run"] and rep["const"] and res["finite"]):
        sys.exit(2)


if __name__ == "__main__":
    main()
