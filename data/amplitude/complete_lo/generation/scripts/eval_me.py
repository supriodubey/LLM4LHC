#!/usr/bin/env python3
"""Evaluates one standalone output (one version) on a set of events, in a fresh Python process, through the output's
f2py module all_matrix2py. generate_variants.evaluate, width_extras.run_eval, width_check.py and cms_compare.py run it
once per compiled module and card: MadGraph's helicity filter (GOODHEL) keeps its state as long as the module lives.

main writes an .npz with:
  me_const   |M|^2 at alpha_s = --alpha-fixed (0.13), lab frame
  me_run     |M|^2 at the event's alpha_s, lab frame
             Both use nhel=-1, the convention of the stored (MadGraph-default) targets, except in rows where nhel=-1
             differs from the explicit lab helicity sum by more than 1e-12 (relative): there both are explicit sums.
             nhel=-1 can miss helicities: it drops for good every helicity that was exactly 0 in its first 19 calls
             (GOODHEL); e.g. h-only lines with a massive incoming b moving against its beam get exactly 0.
  nhelm1_run nhel=-1 values at the event's alpha_s, before that replacement; the number of replaced rows in checks
  hel        per-helicity |M_k|^2 / IDEN (= smatrixhel(k)/HELAVGFACTOR) at the event's alpha_s, partonic CM frame,
             rows [0, hel_rows); all NCOMB columns (generate_variants.write_helicity drops all-zero columns)
  sum_cm     nhel=-1 in the CM frame at the event's alpha_s, rows [0, hel_rows)
  checks     dict as JSON string
and nhel, iden, helavgfactor, n_diagrams of matrix.f (cv_common.read_matrix_f). With --original-order it replays
generate_amplitudes.compute_me2 instead (nhel=-1 only: a fixed-alpha_s pass over all rows, then a running pass), adds
the explicit lab helicity sum per row and writes nhelm1_const, nhelm1_run, labsum_run and checks; the check against
the stored |M|^2 uses this mode.

Usage: eval_me.py SA_DIR CARD PDGS(comma) MOM.npy ALPHAS.npy OUT.npz [--hel-rows R] [--rot-check N]
       [--alpha-fixed A] [--original-order]
"""
import argparse
import json
import os
import sys

import numpy as np


def boost_to_cm(p):
    """p: (n_part, 4) with (E, px, py, pz); incoming legs 0 and 1 along z. Returns the z-boosted copy."""
    beta = (p[0, 3] + p[1, 3]) / (p[0, 0] + p[1, 0])
    g = 1.0 / np.sqrt(1.0 - beta * beta)
    q = p.copy()
    q[:, 0] = g * (p[:, 0] - beta * p[:, 3])
    q[:, 3] = g * (p[:, 3] - beta * p[:, 0])
    return q


def rotation(rng):
    a, b, c = rng.uniform(0, 2 * np.pi, 3)
    rz = lambda t: np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    rx = lambda t: np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    return rz(a) @ rx(b) @ rz(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sa_dir"); ap.add_argument("card"); ap.add_argument("pdgs")
    ap.add_argument("mom"); ap.add_argument("alphas"); ap.add_argument("out")
    ap.add_argument("--hel-rows", type=int, default=0)
    ap.add_argument("--rot-check", type=int, default=0)
    ap.add_argument("--alpha-fixed", type=float, default=0.13)
    ap.add_argument("--original-order", action="store_true",
                    help="replay generate_amplitudes.compute_me2 exactly (nhel=-1 only: a const pass over all rows, "
                         "then a running pass), then the explicit lab helicity sum per row; for the stored check")
    a = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from cv_common import read_matrix_f
    mf = read_matrix_f(a.sa_dir)
    sub = os.path.join(a.sa_dir, "SubProcesses")
    sys.path.insert(0, sub)
    import all_matrix2py as m2
    card = os.path.abspath(a.card)          # before the chdir
    cwd = os.getcwd()
    os.chdir(a.sa_dir)                      # initialise looks for Cards/ident_card.dat relative to the output dir
    try:
        m2.initialise(card)
    finally:
        os.chdir(cwd)

    pdgs = [int(x) for x in a.pdgs.split(",")]
    pdg_rows, _ = m2.get_pdg_order()
    rows = [list(r[:len(pdgs)]) for r in np.atleast_2d(pdg_rows)]
    if pdgs not in rows:                    # an unmatched pdg list returns 0.0 silently
        raise SystemExit(f"pdgs {pdgs} not in get_pdg_order {rows}")

    mom = np.load(a.mom)                    # (N, n_part, 4)
    als = np.load(a.alphas)                 # (N,)
    n = len(mom)
    if a.original_order:
        ncomb, havg = mf["ncomb"], mf["helavgfactor"]
        c = np.array([m2.smatrixhel(pdgs, -1, mom[i].T.tolist(), a.alpha_fixed, 0.0, -1) for i in range(n)])
        r = np.array([m2.smatrixhel(pdgs, -1, mom[i].T.tolist(), float(als[i]), 0.0, -1) for i in range(n)])
        lab = np.array([sum(m2.smatrixhel(pdgs, -1, mom[i].T.tolist(), float(als[i]), 0.0, k)
                            for k in range(1, ncomb + 1)) / havg for i in range(n)])
        miss = np.where(np.abs(lab - r) > 1e-12 * np.abs(lab))[0]
        checks = {"n_missing_helicities": int(len(miss)), "missing_rows_first": [int(x) for x in miss[:20]],
                  "max_rel_missing": float(np.max(np.abs(lab - r) / np.abs(lab))) if n else 0.0}
        np.savez(a.out, nhelm1_const=c, nhelm1_run=r, labsum_run=lab, checks=json.dumps(checks))
        print(json.dumps(checks))
        return
    me_const = np.empty(n); me_run = np.empty(n); nh_run = np.empty(n); replaced = []
    hr = min(a.hel_rows, n)
    ncomb, havg = mf["ncomb"], mf["helavgfactor"]
    hel = np.zeros((hr, ncomb)); sum_cm = np.empty(hr)
    for i in range(n):
        p = mom[i]
        al = float(als[i])
        if i < hr:                          # per-helicity first (nhel=k never changes later nhel=-1 values except
            q = boost_to_cm(p).T.tolist()   # to re-enable GOODHEL rows that are non-zero)
            for k in range(1, ncomb + 1):
                hel[i, k - 1] = m2.smatrixhel(pdgs, -1, q, al, 0.0, k) / havg
            sum_cm[i] = m2.smatrixhel(pdgs, -1, q, al, 0.0, -1)
        pt = p.T.tolist()
        me_const[i] = m2.smatrixhel(pdgs, -1, pt, a.alpha_fixed, 0.0, -1)
        me_run[i] = nh_run[i] = m2.smatrixhel(pdgs, -1, pt, al, 0.0, -1)
        lab_sum = sum(m2.smatrixhel(pdgs, -1, pt, al, 0.0, k) for k in range(1, ncomb + 1)) / havg
        if abs(lab_sum - me_run[i]) > 1e-12 * abs(lab_sum):
            replaced.append(i)
            me_run[i] = lab_sum
            me_const[i] = sum(m2.smatrixhel(pdgs, -1, pt, a.alpha_fixed, 0.0, k) for k in range(1, ncomb + 1)) / havg

    checks = {"n_replaced_by_lab_helicity_sum": len(replaced), "replaced_rows_first": replaced[:20]}
    for name, v in (("me_const", me_const), ("me_run", me_run)):
        checks[f"{name}_finite"] = bool(np.all(np.isfinite(v)))
        checks[f"{name}_n_nonpositive"] = int(np.sum(~(v > 0)))
    if hr:
        hs = hel.sum(1)
        rel = np.abs(hs - sum_cm) / np.abs(sum_cm)
        checks["helsum_vs_nhel-1_cm_maxrel"] = float(rel.max())        # same frame: round-off expected
        lab = np.abs(sum_cm - me_run[:hr]) / np.abs(me_run[:hr])
        checks["cm_vs_lab_summed_maxrel"] = float(lab.max())            # measured and reported, no tolerance
        checks["cm_vs_lab_summed_median"] = float(np.median(lab))
        tiny = np.max(hel, axis=0) <= 1e-20 * np.max(hel.sum(1))   # exact zeros and round-off (~1e-43) columns
        checks["hel_zero_columns"] = [int(k) for k in np.where(tiny)[0]]
        checks["hel_negative_entries"] = int(np.sum(hel < 0))
    if a.rot_check and hr:
        rng = np.random.default_rng(12345)
        worst = 0.0
        for i in range(min(a.rot_check, hr)):
            q = boost_to_cm(mom[i]); R = rotation(rng)
            qr = q.copy(); qr[:, 1:] = q[:, 1:] @ R.T
            hk = np.array([m2.smatrixhel(pdgs, -1, qr.T.tolist(), float(als[i]), 0.0, k) / havg
                           for k in range(1, ncomb + 1)])
            worst = max(worst, float(np.max(np.abs(hk - hel[i])) / hel[i].sum()))
        # exact up to round-off (~1e-12, more near the beam axis): a real violation is O(1)
        checks["rotation_maxdev_over_sum"] = worst
    np.savez(a.out, me_const=me_const, me_run=me_run, nhelm1_run=nh_run, hel=hel, sum_cm=sum_cm,
             nhel=np.array(mf["nhel"]), iden=mf["iden"], helavgfactor=havg, n_diagrams=mf["n_diagrams"],
             checks=json.dumps(checks))
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
