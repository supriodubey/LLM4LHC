#!/usr/bin/env python3
"""Size of the fixed-width gauge breaking per process and version: |M|^2 of the dataset scheme against two references
on the same phase-space points. The stage finalize (repro/run_stage.sh) runs it for 8 family-b processes and writes
one JSON per process to <root>/extra/width/.

Three schemes on the same points: the dataset scheme (fixed widths in every propagator, unitary gauge), all widths
zero (exactly gauge invariant at tree level; the clean reference), and the complex-mass scheme (which itself breaks
the Ward identities at O(Gamma/M) when the same species is external with a real mass, so it is not a reference for
lines with an external t/W/Z). Points: fixed sqrt(s) values, RAMBO (massive), binned in sqrt(s) and in the smallest
|t| (incl. a forward bin |t| < 1e-4 s); optionally the pool rows of a built folder (--pool-file).
Rule (fixed beforehand): gauge breaking grows ~ s/M^2, a width effect is flat; for each reference, a version is
flagged when the median |fixed/reference - 1| in the highest sqrt(s) bin exceeds 1e-3 AND exceeds 3x the lowest
bin's median. Maxima are reported only (they are driven by amplitude zeros and s-channel poles).

Entry point main(). Usage:
    width_check.py --folder F --versions parent,ew,all --out OUT.json [--npts 200] [--roots 300,500,1000,2000,3000]
                   [--pool-file data_running_alpha.npy] [--pool-rows 20000]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cv_common as cv  # noqa: E402

THRESHOLD = 1e-3


def rambo(roots, masses, n, rng):
    """RAMBO (Kleiss, Stirling, Ellis 1986) for n_out massive particles at fixed sqrt(s), CM frame. Returns the momenta
    (n, n_out, 4) only: the bins do not use the phase-space weights, so they are not computed."""
    nout = len(masses)
    out = np.empty((n, nout, 4))
    for k in range(n):
        q = np.empty((nout, 4))
        for i in range(nout):
            c = 2 * rng.random() - 1; f = 2 * np.pi * rng.random()
            e = -np.log(rng.random() * rng.random())
            s = np.sqrt(1 - c * c)
            q[i] = [e, e * s * np.cos(f), e * s * np.sin(f), e * c]
        Q = q.sum(0); M = np.sqrt(Q[0] ** 2 - Q[1:] @ Q[1:])
        b = -Q[1:] / M; x = roots / M; gam = Q[0] / M; a = 1 / (1 + gam)
        p = np.empty_like(q)
        for i in range(nout):
            bq = b @ q[i, 1:]
            p[i, 0] = x * (gam * q[i, 0] + bq)
            p[i, 1:] = x * (q[i, 1:] + b * q[i, 0] + a * bq * b)
        if any(masses):                                     # massive correction: rescale 3-momenta by xi
            pm = np.sqrt(np.sum(p[:, 1:] ** 2, 1))
            xi = np.sqrt(1 - (sum(masses) / roots) ** 2)
            for _ in range(50):
                e = np.sqrt(np.array(masses) ** 2 + (xi * pm) ** 2)
                fval = e.sum() - roots
                xi -= fval / np.sum(xi * pm ** 2 / e)
            p[:, 1:] *= xi
            p[:, 0] = np.sqrt(np.array(masses) ** 2 + np.sum(p[:, 1:] ** 2, 1))
        out[k] = p
    return out


def initial(roots, m1, m2):
    """Incoming legs along +-z in the CM frame (masses from the model; massless for light quarks and gluons)."""
    pz = np.sqrt((roots ** 2 - (m1 + m2) ** 2) * (roots ** 2 - (m1 - m2) ** 2)) / (2 * roots)
    return np.array([[np.sqrt(m1 ** 2 + pz ** 2), 0, 0, pz], [np.sqrt(m2 ** 2 + pz ** 2), 0, 0, -pz]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--versions", default="parent,ew,all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--npts", type=int, default=200)
    ap.add_argument("--roots", default="300,500,1000,2000,3000")
    ap.add_argument("--pool-file", help="data_running_alpha.npy of a built folder: also report d on its rows")
    ap.add_argument("--pool-rows", type=int, default=20000, help="use the first N pool rows (time budget)")
    a = ap.parse_args()
    work = os.environ.get("MG5_WORK_BASE") or os.path.join(os.environ.get("TMPDIR", "/tmp"), "cv_width")
    os.makedirs(work, exist_ok=True)
    gp, ga, pam = cv.load_pipeline(work, os.path.join(work, "processes"))
    os.chdir(work)
    fam = cv.load_families()
    lines = cv.version_lines(a.folder, fam)
    entry = {e["folder"]: e for e in json.load(open(os.path.join(cv.PARTON, "process_catalog_sm.json")))}[a.folder]
    n2p = ga._load_name_to_pdg()
    pdgs = [n2p[x] for x in entry["incoming"]] + entry["pdg_ids_outgoing"]
    import models.import_ufo as iu
    mdl = iu.import_model(cv.model_copy(work))
    n2m = gp._build_name_to_mass(mdl, gp.SHARED_PARAM_CARDS["sm"])
    m_in = [n2m[x] for x in entry["incoming"]]; m_out = [n2m[x] for x in entry["outgoing"]]
    rng = np.random.default_rng(2026)
    roots = [float(x) for x in a.roots.split(",")]
    mom, rs = [], []
    for r in roots:
        if r <= max(sum(m_out), sum(m_in)) * 1.05:
            continue
        po = rambo(r, m_out, a.npts, rng)
        pi = initial(r, *m_in)
        mom.append(np.concatenate([np.repeat(pi[None], a.npts, 0), po], axis=1)); rs += [r] * a.npts
    mom = np.concatenate(mom); rs = np.array(rs)
    als = np.full(len(mom), cv.ALPHA_S_FIXED)
    nin = 2
    tmin = np.min([np.abs((lambda d: d[:, 0] ** 2 - np.sum(d[:, 1:] ** 2, 1))(mom[:, i] - mom[:, j]))
                   for i in range(nin) for j in range(nin, mom.shape[1])], axis=0)
    allmom, allals = mom, als
    if a.pool_file:
        pf = np.load(a.pool_file, mmap_mode="r")[:a.pool_rows]
        npart = mom.shape[1]
        allmom = np.concatenate([mom, np.array(pf[:, :4 * npart]).reshape(-1, npart, 4)])
        allals = np.concatenate([als, np.array(pf[:, 4 * npart])])
    result = dict(folder=a.folder, threshold=THRESHOLD, versions={})
    for v in a.versions.split(","):
        vals = {}
        for scheme in ("fixed", "zero", "cms"):
            sa = os.path.join(work, f"{a.folder}_{v}_{scheme}_sa")
            gp.clean_directory(sa)
            script = os.path.join(work, f"{v}_{scheme}.mg5")
            with open(script, "w") as f:
                f.write(("set complex_mass_scheme True\n" if scheme == "cms" else "") +
                        f"import model {cv.model_copy(work)}\nset group_subprocesses False\ngenerate {lines[v]}\n"
                        f"output standalone {sa} --prefix=int\n")
            res = subprocess.run([gp.MG5_BIN, script], capture_output=True, text=True, timeout=900)
            if res.returncode != 0:
                raise RuntimeError(res.stdout[-2000:])
            card = open(gp.SHARED_PARAM_CARDS["sm"]).read()
            if scheme == "zero":
                import re as _re
                card = _re.sub(r"^(DECAY\s+\d+\s+)\S+", lambda m: m.group(1) + "0.000000e+00", card, flags=_re.M)
            with open(os.path.join(sa, "Cards", "param_card.dat"), "w") as f:
                f.write(card)
            ga.build_matrix2py(sa, os.path.join(work, f"{v}_{scheme}.log"))
            mp, apath, op = (os.path.join(work, f"{v}_{scheme}_{x}") for x in ("m.npy", "a.npy", "o.npz"))
            np.save(mp, allmom); np.save(apath, allals)
            r = subprocess.run([sys.executable, os.path.join(HERE, "eval_me.py"), "--", sa,   # "--": pdgs may start with "-"
                                os.path.join(sa, "Cards", "param_card.dat"), ",".join(map(str, pdgs)), mp, apath, op],
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(r.stderr[-2000:])
            vals[scheme] = np.load(op)["me_run"]
        out_v = {}
        for ref in ("zero", "cms"):
            d_all = np.abs(vals["fixed"] / vals[ref] - 1)
            d = d_all[:len(mom)]
            rows = []
            for r in sorted(set(rs)):
                sel = rs == r
                for name, cut in (("forward |t|<1e-4 s", tmin < 1e-4 * r * r), ("|t|<1e4", (tmin >= 1e-4 * r * r) & (tmin < 1e4)),
                                  ("1e4<=|t|<1e5", (tmin >= 1e4) & (tmin < 1e5)), ("|t|>=1e5", tmin >= 1e5)):
                    s2 = sel & cut
                    if s2.sum():
                        rows.append(dict(roots=r, tbin=name, n=int(s2.sum()), median=float(np.median(d[s2])),
                                         q90=float(np.quantile(d[s2], 0.9)), max=float(d[s2].max())))
            med = {r: float(np.median(d[rs == r])) for r in sorted(set(rs))}
            lo, hi = med[min(med)], med[max(med)]
            out_v[ref] = dict(bins=rows, median_by_roots=med, growth=hi / lo if lo > 0 else None,
                              flagged=bool(hi > THRESHOLD and hi > 3 * lo))
            if len(d_all) > len(mom):
                dp = d_all[len(mom):]
                out_v[ref]["pool_rows"] = dict(n=int(len(dp)), median=float(np.median(dp)), q90=float(np.quantile(dp, 0.9)),
                                               q99=float(np.quantile(dp, 0.99)), max=float(dp.max()))
        result["versions"][v] = out_v
    with open(a.out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({v: {r: (x[r]["median_by_roots"], x[r]["flagged"]) for r in x} for v, x in result["versions"].items()}))


if __name__ == "__main__":
    main()
