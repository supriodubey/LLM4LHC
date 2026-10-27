#!/usr/bin/env python3
"""Width and frame extras for the t t~ + photon/gluon folders: extra targets on the rows of one version folder, for
the size of the width and frame effects. The data files stay unchanged.

For one version folder (e.g. uux_ttxa, uux_ttxa__ew, uux_ttxa__all), on its existing rows:
  me_{const,run}_cm      the dataset target (fixed widths, nhel=-1 with the explicit-sum protection of eval_me.py)
                         evaluated in the partonic CM frame, the frame of MadEvent's event density (me_frame default)
  me_{const,run}_g0      the same line with ALL widths set to 0 (DECAY 6, 23, 24, 25 = 0 in the card), lab frame:
                         the gauge-invariant stable-particle reference (no propagator can resonate in these processes)
  x                      m_t Gamma_t / min(2 p_t.k, 2 p_tbar.k), k = the external photon/gluon (labels the scheme
                         uncertainty)
  me_run_g0_cm           the zero-width target in the CM frame on rows [0, g0_cm_rows); its |lab/CM - 1| tests the
                         frame independence (expected at round-off level; reported, not enforced)
Checks: the fixed-width lab recomputation equals the data file bit for bit on the first 1000 rows; the me_*_cm and
me_*_g0 targets are finite and positive. Output: <root>/extra/width_extras/<folder>.npz (the arrays) and
<folder>.json (checks and quantiles of the deviations). The stage we_post then replaces the description in the .npz
by a corrected text (diag/we_fixdesc.py): the CM-frame target equals MadEvent's |M|^2 only where no t-channel
propagator carries a width.

Entry point main(); width_record.py reuses zero_width_card and run_eval. Run by scripts/we_task.sh in the stage we of
repro/make_dataset.sh, one array task per folder of repro/inputs/we.txt (30 folders):
    width_extras.py --folder uux_ttxa__ew --root $COMPLETE_LO_ROOT [--g0-cm-rows 20000]
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cv_common as cv  # noqa: E402
import generate_variants as gv  # noqa: E402
from eval_me import boost_to_cm  # noqa: E402

WIDTH_PDGS = (6, 23, 24, 25)


def zero_width_card(src, dst):
    txt = open(src).read()
    for pid in WIDTH_PDGS:
        txt, n = re.subn(rf"^(\s*DECAY\s+{pid}\s+)\S+", r"\g<1>0.000000e+00", txt, flags=re.M | re.I)
        if n != 1:
            raise RuntimeError(f"DECAY {pid}: {n} lines in {src}")
    with open(dst, "w") as f:
        f.write(txt)


def run_eval(sa, card, pdgs, mom, als, work_base, tag, nproc):
    """eval_me.py on contiguous chunks (fresh process per chunk and card), summed targets only."""
    import concurrent.futures as cf
    import subprocess
    n = len(mom)
    nproc = max(1, min(nproc, n // 100))
    edges = np.linspace(0, n, nproc + 1).astype(int)

    def one(j):
        a, b = edges[j], edges[j + 1]
        t = f"{tag}_c{j}"
        mp, ap, out = (os.path.join(work_base, f"{t}_{s}") for s in ("mom.npy", "als.npy", "eval.npz"))
        np.save(mp, mom[a:b]); np.save(ap, als[a:b])
        cmd = [sys.executable, os.path.join(HERE, "eval_me.py"), "--alpha-fixed", str(cv.ALPHA_S_FIXED),
               "--", sa, card, ",".join(map(str, pdgs)), mp, ap, out]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"eval {t} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
        z = np.load(out)
        return z["me_const"], z["me_run"], json.loads(str(z["checks"]))["n_replaced_by_lab_helicity_sum"]

    with cf.ThreadPoolExecutor(nproc) as ex:
        parts = list(ex.map(one, range(nproc)))
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), sum(p[2] for p in parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--g0-cm-rows", type=int, default=20000)
    ap.add_argument("--check-rows", type=int, default=1000)
    ap.add_argument("--rows", type=int, default=0, help="test only: use the first N rows (0: all)")
    ap.add_argument("--out", default=None, help="output dir (default <root>/extra/width_extras)")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    vf = a.folder
    row = json.load(open(os.path.join(root, "extra", "catalog_variants.json")))[vf]
    line, parent = row["line"], row["parent"]
    work_base = os.environ.get("MG5_WORK_BASE") or os.path.join(os.environ.get("TMPDIR", "/tmp"), "we_work")
    os.makedirs(work_base, exist_ok=True)
    gp, ga, pam = cv.load_pipeline(work_base, os.path.join(work_base, "out"))
    os.chdir(work_base)
    gv.MODEL = cv.model_copy(work_base)
    gp.SHARED_PARAM_CARDS[gv.MODEL] = gp.SHARED_PARAM_CARDS["sm"]
    entry = {e["folder"]: e for e in json.load(open(os.path.join(cv.PARTON, "process_catalog_sm.json")))}[parent]
    n2p = ga._load_name_to_pdg()
    pdgs = [n2p[x] for x in entry["incoming"]] + list(entry["pdg_ids_outgoing"])
    names = entry["incoming"] + entry["outgoing"]
    nproc = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))

    d = np.load(os.path.join(root, "processes", vf, "data_running_alpha.npy"))
    c = np.load(os.path.join(root, "processes", vf, "data_const_alpha.npy"), mmap_mode="r")
    if a.rows:
        d = d[:a.rows]
    npart = len(names)
    mom = d[:, :4 * npart].reshape(len(d), npart, 4)
    als = d[:, 4 * npart].copy()
    res = dict(folder=vf, parent=parent, line=line, rows=len(d), widths_zeroed=list(WIDTH_PDGS), test_rows=a.rows,
               started=time.strftime("%Y-%m-%dT%H:%M:%S"))
    gv.log(f"{vf}: {line}, {len(d)} rows")

    sa = gv.build(ga, gp, f"{vf}__we", line, work_base)
    card = os.path.join(sa, "Cards", "param_card.dat")
    card0 = os.path.join(sa, "Cards", "param_card_zero_widths.dat")   # next to ident_card.dat (lha_read lookup)
    zero_width_card(card, card0)

    # sanity: the fixed-width lab recomputation reproduces the data file
    k = min(a.check_rows, len(d))
    lc, lr, _ = run_eval(sa, card, pdgs, mom[:k], als[:k], work_base, "lab", nproc)
    res["data_reproduced"] = dict(rows=k, run=bool(np.array_equal(lr, d[:k, -1])), const=bool(np.array_equal(lc, c[:k, -1])))
    cm = np.stack([boost_to_cm(p) for p in mom])
    mc_cm, mr_cm, rep_cm = run_eval(sa, card, pdgs, cm, als, work_base, "cm", nproc)
    mc_g0, mr_g0, rep_g0 = run_eval(sa, card0, pdgs, mom, als, work_base, "g0", nproc)
    kk = min(a.g0_cm_rows, len(d))
    _, mr_g0cm, _ = run_eval(sa, card0, pdgs, cm[:kk], als[:kk], work_base, "g0cm", nproc)

    # x per row (Lorentz invariants)
    it, itx = names.index("t"), names.index("t~")
    ik = [i for i, x in enumerate(names) if x in ("a", "g") and i >= len(entry["incoming"])][0]
    dot = lambda u, v: u[:, 0] * v[:, 0] - np.sum(u[:, 1:] * v[:, 1:], axis=1)
    card_txt = open(card).read()
    mt = float(re.search(r"^\s*6\s+(\S+)\s*#\s*mt\s*$", card_txt, flags=re.M | re.I).group(1))
    wt = float(re.search(r"^\s*DECAY\s+6\s+(\S+)", card_txt, flags=re.M | re.I).group(1))
    x = mt * wt / np.minimum(2 * dot(mom[:, it], mom[:, ik]), 2 * dot(mom[:, itx], mom[:, ik]))

    fw_cm_dev = np.abs(d[:, -1] / mr_cm - 1)
    g0_dev = np.abs(d[:, -1] / mr_g0 - 1)
    g0_frame = np.abs(mr_g0[:kk] / mr_g0cm - 1)
    q = lambda v: {p: float(np.quantile(v, float(p))) for p in ("0.5", "0.99", "0.999")} | {"max": float(v.max())}
    res["summary"] = dict(
        fixed_width_lab_vs_cm=q(fw_cm_dev), fixed_width_vs_zero_width_lab=q(g0_dev), zero_width_lab_vs_cm=q(g0_frame),
        frac_lab_vs_cm_gt_0p005=float(np.mean(fw_cm_dev > 5e-3)), x=q(x),
        n_replaced_cm=int(rep_cm), n_replaced_g0=int(rep_g0), mt=mt, wt=wt,
        finite=bool(all(np.all(np.isfinite(v)) for v in (mc_cm, mr_cm, mc_g0, mr_g0))),
        positive=bool(all(np.all(v > 0) for v in (mc_cm, mr_cm, mc_g0, mr_g0))))
    fails = []
    if not (res["data_reproduced"]["run"] and res["data_reproduced"]["const"]):
        fails.append(f"fixed-width lab recomputation != data file: {res['data_reproduced']}")
    if not (res["summary"]["finite"] and res["summary"]["positive"]):
        fails.append("non-finite or non-positive extra target")
    res["failures"] = fails
    out = os.path.abspath(a.out) if a.out else os.path.join(root, "extra", "width_extras")
    os.makedirs(out, exist_ok=True)
    gv.safe_json(os.path.join(out, f"{vf}.json"), res, root)
    if fails:
        gv.log("FAILED: " + "; ".join(fails))
        sys.exit(2)
    np.savez(gv.safe_target(os.path.join(out, f"{vf}.npz"), root),
             me_const_cm=mc_cm, me_run_cm=mr_cm, me_const_g0=mc_g0, me_run_g0=mr_g0, x=x,
             g0_cm_rows=np.int64(kk), me_run_g0_cm=mr_g0cm,
             description=("rows as data_*_alpha.npy of this folder. *_cm: dataset target (fixed widths) in the partonic "
                          "CM frame (the value MadEvent's event density used). *_g0: all widths (t, Z, W, H) set to 0, "
                          "lab frame: gauge-invariant stable-particle reference. x = m_t Gamma_t / min(2 p_t.k). "
                          "me_run_g0_cm: zero-width target in the CM frame on rows [0, g0_cm_rows) (frame-independence test)."))
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    gv.safe_json(os.path.join(out, f"{vf}.json"), res, root)
    gp.clean_directory(sa)
    gv.log("done " + json.dumps(res["summary"]))


if __name__ == "__main__":
    main()
