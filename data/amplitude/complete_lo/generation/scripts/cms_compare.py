#!/usr/bin/env python3
"""Compares the dataset's fixed widths (FW, its convention) with the complex-mass scheme (CMS) for one all-diagram
standard: same momenta, same alpha_s, same real inputs; no dataset file is changed. Stage cms of
data/amplitude/complete_lo/generation/README.md runs it through cms_task.sh for the 75 standards of
repro/inputs/cms.txt.

Steps of main:
1. FW: build the standard's line as the dataset does (generate_variants.build); reproduce the |M|^2 of the standard's
   data files (running and fixed alpha_s) on the first 1000 rows bit for bit.
2. CMS: `set complex_mass_scheme True` before `import model` (private model copy), same line, standalone + f2py.
   CMS card = the CMS output's own card with every external set to the dataset card's value; MASS 24 (external under
   CMS) = the W mass the FW model derives from (aEWM1, Gf, MZ), written at 15 significant digits (20 characters).
3. Zero-width check: with DECAY 6, 23, 24, 25 = 0 both schemes are real and must agree (max rel. diff < 1e-9) on
   1000 rows; the CMS evaluation output must not contain "not found" (a parameter falling back to its compiled
   default).
4. CMS |M|^2 on all rows; r = M_CMS/M_FW per row; statistics in the json, arrays in the npz.

Output: <out>/<folder>.npz, <out>/<folder>.json; exit code 2 if a check fails. --fw-roundoff-tol accepts an FW
reproduction that differs by round-off; stage cms_exc passes it for the folders of repro/inputs/exceptions.tsv.
Usage: cms_compare.py --folder F --tree heldout_std|processes --line "..." --out DIR [--rows N] [--stratum LABEL]
       [--fw-roundoff-tol T]
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import textwrap
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cv_common as cv  # noqa: E402
import generate_variants as gv  # noqa: E402
import width_extras as we  # noqa: E402

NW = os.environ["COMPLETE_LO_ROOT"]


def card_values(path):
    """{(block, id): float} of the dataset card (independent parameters as written)."""
    vals, blk = {}, None
    for ln in open(path):
        s = ln.split("#")[0].split()
        if not s:
            continue
        if s[0].upper() == "BLOCK":
            blk = s[1].upper()
        elif s[0].upper() == "DECAY":
            vals[("DECAY", int(s[1]))] = float(s[2]); blk = None
        elif blk and len(s) >= 2:
            try:
                vals[(blk, int(s[0]))] = float(s[1])
            except ValueError:
                pass
    return vals


def mw_fw(v):
    """W mass as the FW sm model derives it (parameters.py of sm: MW from MZ, aEW, Gf)."""
    aew, gf, mz = 1.0 / v[("SMINPUTS", 1)], v[("SMINPUTS", 2)], v[("MASS", 23)]
    return math.sqrt(mz ** 2 / 2 + math.sqrt(mz ** 4 / 4 - aew * math.pi * mz ** 2 / (gf * math.sqrt(2))))


def write_cms_card(cms_default, data_vals, dst):
    """Set every entry of the CMS card that also exists in the dataset card to the dataset value; MASS 24 = mw_fw.
    Returns that W mass, the CMS-card entries that were set and those left at the CMS default."""
    out, blk, set_, left = [], None, [], []
    mw = mw_fw(data_vals)
    for ln in open(cms_default):
        s = ln.split("#")[0].split()
        if s and s[0].upper() == "BLOCK":
            blk = s[1].upper(); out.append(ln); continue
        if s and s[0].upper() == "DECAY":
            key = ("DECAY", int(s[1])); blk = None
            if key in data_vals:
                ln = re.sub(r"^(\s*DECAY\s+\d+\s+)\S+", rf"\g<1>{data_vals[key]:.14e}", ln, flags=re.I); set_.append(key)
            else:
                left.append(key)
            out.append(ln); continue
        if blk and len(s) >= 2 and re.fullmatch(r"-?\d+", s[0]):
            key = (blk, int(s[0]))
            val = mw if key == ("MASS", 24) else data_vals.get(key)
            if val is not None:
                ln = re.sub(r"^(\s*-?\d+\s+)\S+", rf"\g<1>{val:.14e}", ln); set_.append(key)
            else:
                left.append(key)
        out.append(ln)
    open(dst, "w").write("".join(out))
    return mw, set_, left


def build_cms(gp, ga, name, line, wb):
    sa = os.path.join(wb, f"{name}_cms_sa")
    gp.clean_directory(sa)
    logp = os.path.join(wb, "_scripts", f"{name}_cms_build.log")
    os.makedirs(os.path.dirname(logp), exist_ok=True)
    scr = os.path.join(wb, "_scripts", f"{name}_cms.cmd")
    with open(scr, "w") as f:
        f.write(textwrap.dedent(f"""\
            set complex_mass_scheme True
            import model {cv.model_copy(wb)}
            set group_subprocesses False
            generate {line}
            output standalone {sa} --prefix=int
        """))
    r = subprocess.run([gp.MG5_BIN, scr], capture_output=True, text=True, timeout=900)
    open(logp, "a").write(r.stdout + r.stderr)
    if r.returncode or not os.path.isdir(os.path.join(sa, "SubProcesses")):
        raise RuntimeError(f"CMS output failed:\n{r.stdout[-3000:]}")
    if "complex mass" not in r.stdout.lower():
        raise RuntimeError("CMS output log does not mention the complex mass scheme")
    ga.build_matrix2py(sa, logp)
    inc = open(os.path.join(sa, "Source", "MODEL", "param_read.inc")).read() if os.path.exists(
        os.path.join(sa, "Source", "MODEL", "param_read.inc")) else ""
    return sa, logp, inc


def eval_capture(sa, card, pdgs, mom, als, wb, tag):
    """One eval_me run with stdout kept (to catch Fortran 'not found' fallbacks)."""
    mp, ap, out = (os.path.join(wb, f"{tag}_{s}") for s in ("mom.npy", "als.npy", "eval.npz"))
    np.save(mp, mom); np.save(ap, als)
    r = subprocess.run([sys.executable, os.path.join(HERE, "eval_me.py"), "--alpha-fixed", str(cv.ALPHA_S_FIXED),
                        "--", sa, card, ",".join(map(str, pdgs)), mp, ap, out], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"eval {tag} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    z = np.load(out)
    return z["me_const"], z["me_run"], r.stdout + r.stderr


def stats(r, sqrt_s):
    lr = np.log(r)
    a = np.abs(lr)
    edges = [0, 100, 200, 400, 800, 1600, 3200, 1e9]
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (sqrt_s >= lo) & (sqrt_s < hi)
        if m.sum():
            bins.append(dict(sqrt_s=[lo, hi], rows=int(m.sum()), median_abslog=float(np.median(a[m])),
                             p99_abslog=float(np.quantile(a[m], 0.99)), mean_r=float(r[m].mean())))
    return dict(signed_median_log=float(np.median(lr)), mean_log=float(lr.mean()),
                abslog_quantiles={q: float(np.quantile(a, float(q))) for q in ("0.5", "0.9", "0.99", "0.999")},
                abslog_max=float(a.max()), frac_gt_1pct=float(np.mean(a > 0.01)), frac_gt_10pct=float(np.mean(a > 0.1)),
                sigma_cms_over_fw=float(r.mean()), sigma_ratio_stat_err=float(r.std() / math.sqrt(len(r))),
                by_sqrt_shat=bins)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--tree", required=True, choices=["heldout_std", "processes"])
    ap.add_argument("--line", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=210000)
    ap.add_argument("--stratum", default="")
    ap.add_argument("--fw-roundoff-tol", type=float, default=0.0,
                    help="accept a FW reproduction that is not bit-exact if max rel <= this (only the exceptions of "
                         "repro/inputs/exceptions.tsv; "
                         "default 0 = bit-exact)")
    a = ap.parse_args()
    t0 = time.time()
    f, out = a.folder, os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    wb = os.environ.get("MG5_WORK_BASE") or os.path.join(os.environ.get("TMPDIR", "/tmp"), "cms_work")
    os.makedirs(wb, exist_ok=True)
    gp, ga, pam = cv.load_pipeline(wb, os.path.join(wb, "out"))
    os.chdir(wb)
    gv.MODEL = cv.model_copy(wb)
    gp.SHARED_PARAM_CARDS[gv.MODEL] = gp.SHARED_PARAM_CARDS["sm"]
    parent = f[:-5] if f.endswith("__all") else f
    entry = {e["folder"]: e for e in json.load(open(os.path.join(cv.PARTON, "process_catalog_sm.json")))}[parent]
    n2p = ga._load_name_to_pdg()
    pdgs = [n2p[x] for x in entry["incoming"]] + list(entry["pdg_ids_outgoing"])
    nproc = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    base = os.path.join(NW, a.tree, "processes", f) if a.tree == "heldout_std" else os.path.join(NW, "processes", f)
    d = np.load(os.path.join(base, "data_running_alpha.npy"), mmap_mode="r")[:a.rows]
    c = np.load(os.path.join(base, "data_const_alpha.npy"), mmap_mode="r")[:a.rows]
    d = np.array(d); cl = np.array(c[:, -1])
    npart = len(pdgs)
    mom = d[:, :4 * npart].reshape(len(d), npart, 4)
    als = d[:, 4 * npart].copy()
    fails = []
    # 1 FW reproduction
    fw = gv.build(ga, gp, f"{f}__fw", a.line, wb)
    fw_card = os.path.join(fw, "Cards", "param_card.dat")
    k = min(1000, len(d))
    lc, lr, _ = we.run_eval(fw, fw_card, pdgs, mom[:k], als[:k], wb, "fw", nproc)
    rep = dict(rows=k, run=bool(np.array_equal(lr, d[:k, -1])), const=bool(np.array_equal(lc, cl[:k])),
               max_rel_run=float(np.max(np.abs(lr / d[:k, -1] - 1))), max_rel_const=float(np.max(np.abs(lc / cl[:k] - 1))),
               n_differ_run=int(np.sum(lr != d[:k, -1])), host=os.uname().nodename)
    exact = rep["run"] and rep["const"]
    rep["roundoff_tol"] = a.fw_roundoff_tol
    rep["accepted_roundoff"] = bool(not exact and a.fw_roundoff_tol > 0
                                    and max(rep["max_rel_run"], rep["max_rel_const"]) <= a.fw_roundoff_tol)
    if not (exact or rep["accepted_roundoff"]):
        fails.append("FW build does not reproduce the stored |M|^2")
    # 2 CMS build and card
    cms, logp, inc = build_cms(gp, ga, f, a.line, wb)
    cms_default = os.path.join(cms, "Cards", "param_card_cms_default.dat")
    os.replace(os.path.join(cms, "Cards", "param_card.dat"), cms_default)
    data_vals = card_values(fw_card)
    cms_card = os.path.join(cms, "Cards", "param_card.dat")
    mw, set_, left = write_cms_card(cms_default, data_vals, cms_card)
    left_nonzero = [x for x in left if x[0] not in ("MASS", "DECAY") or card_values(cms_default).get(x, 0) != 0]
    if left_nonzero:
        fails.append(f"CMS card entries not in the dataset card: {left_nonzero}")
    # 3 falsifier at zero width
    fw0, cms0 = os.path.join(fw, "Cards", "param_card_g0.dat"), os.path.join(cms, "Cards", "param_card_g0.dat")
    we.zero_width_card(fw_card, fw0)
    we.zero_width_card(cms_card, cms0)
    _, f0, out_f0 = eval_capture(fw, fw0, pdgs, mom[:k], als[:k], wb, "fw_g0")
    _, c0, out_c0 = eval_capture(cms, cms0, pdgs, mom[:k], als[:k], wb, "cms_g0")
    _, c1, out_c1 = eval_capture(cms, cms_card, pdgs, mom[:k], als[:k], wb, "cms_1k")
    g0_maxrel = float(np.max(np.abs(c0 / f0 - 1)))
    if not g0_maxrel < 1e-9:
        fails.append(f"zero-width FW vs CMS differ: max rel {g0_maxrel:.2e}")
    nf = [o for o in (out_c0, out_c1) if re.search(r"not found", o, re.I)]
    if nf:
        fails.append("CMS evaluation: a parameter was not found in the card: " +
                     "; ".join(sorted(set(re.findall(r".*not found.*", nf[0], re.I))))[:500])
    # 4 full CMS evaluation
    res = dict(folder=f, tree=a.tree, stratum=a.stratum, line=a.line, rows=len(d), fw_reproduced=rep,
               mw_cms_input=mw, cms_card_set=len(set_), cms_card_left=[list(x) for x in left],
               zero_width_check=dict(rows=k, max_rel=g0_maxrel), failures=fails)
    if not fails:
        mc, mr, _ = we.run_eval(cms, cms_card, pdgs, mom, als, wb, "cms", nproc)
        ok = np.isfinite(mr) & (mr > 0) & np.isfinite(mc) & (mc > 0)
        if not ok.all():
            fails.append(f"{int((~ok).sum())} non-positive or non-finite CMS rows")
        pin = mom[:, 0] + mom[:, 1]
        sqrt_s = np.sqrt(np.maximum(pin[:, 0] ** 2 - (pin[:, 1:] ** 2).sum(axis=1), 0))
        r_run, r_const = mr[ok] / d[ok, -1], mc[ok] / cl[ok]
        res.update(running=stats(r_run, sqrt_s[ok]), const=stats(r_const, sqrt_s[ok]),
                   run_vs_const_ratio_maxdiff=float(np.max(np.abs(r_run / r_const - 1))))
        np.savez(gv.safe_target(os.path.join(out, f"{f}.npz"), NW), me_run_cms=mr, me_const_cms=mc,
                 description="rows as the standard's data files (first `rows`); dataset param values, complex-mass scheme")
    res.update(failures=fails, minutes=round((time.time() - t0) / 60, 2), finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    gv.safe_json(os.path.join(out, f"{f}.json"), res, NW)
    gv.log("done " + json.dumps({k2: res[k2] for k2 in ("folder", "failures", "zero_width_check", "minutes")}))
    sys.exit(2 if fails else 0)


if __name__ == "__main__":
    main()
