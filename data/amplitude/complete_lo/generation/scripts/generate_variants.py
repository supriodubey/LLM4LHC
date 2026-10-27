#!/usr/bin/env python3
"""One task of the stage camp (data/amplitude/complete_lo/generation/README.md): the versions of one family-a or
family-b process, with their events, |M|^2 targets, prompts and physics checks. Versions, folders and prompt strings
come from cv_common.py.

Family a (stored events): the photon and zboson versions (and honly for the 5 processes with an internal Higgs) are
evaluated on rows [0, N) of the process's stored (MadGraph-default) events. The parent keeps the folder that
build_layout.py made (stored data linked, diagrams re-rendered).
Family b (new events): one event pool per process, generated with the `all` line and the shared cards of data/parton
(only nevents and a unique iseed = python_seed change). The parent (the process's own folder, rewritten with real
files), ew and all are evaluated on the same rows.

Per version: a standalone build (ga.build_standalone, ga.build_matrix2py), the evaluation in its own Python process
(eval_me.py), the data files in the stored layout, the prompts (render_version.py), metadata.json (gp.write_metadata
with the parent's bare madgraph_process, then pam.patch_one) and adaptive images for both image folders
(data/parton/tools/downsize_diagrams.py). The physics checks run before any folder is written: a failure is recorded
in <root>/extra/checks/<folder>.json and the task exits with 2. Extra outputs go to <root>/extra/ only: cross_targets,
helicity, checks, catalog entries. gp, ga and pam are upstream's data/parton/generate_processes.py and the
MadGraph-default generator (data/amplitude/madgraph_default/generate_amplitudes.py, patch_amplitude_metadata.py),
imported through cv_common.load_pipeline.

Entry point main_guarded (main, plus a checks file with the traceback on a crash). Usage, one line of the task list
per Slurm array task (scripts/cv_task.sh):
    generate_variants.py --folder ud_ud --root <root> --nevents N [--hel-rows R] [--rot-check M] [--seed-offset K]
                         [--keep-work]
"""
import argparse
import gzip
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cv_common as cv  # noqa: E402
import render_version as rv  # noqa: E402

RESULT = {}
MODEL = "sm"            # replaced in main() by a scratch copy of models/sm (imported by path; the shared install is
                        # never a pickle target, even if a job finds its py3_model.pkl out of date)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------------------
# Safety: never write through a symlink into the stored tree
# ---------------------------------------------------------------------------------------------------------------
def safe_target(path, root):
    path = os.path.abspath(path)
    real_parent = os.path.realpath(os.path.dirname(path))
    if not real_parent.startswith(os.path.realpath(root) + os.sep):
        raise RuntimeError(f"refusing to write {path}: resolves to {real_parent}, outside {root}")
    if real_parent.startswith(os.path.realpath(cv.STORED)) or real_parent.startswith(os.path.realpath(cv.PARTON)):
        raise RuntimeError(f"refusing to write into the stored tree: {path}")
    if os.path.islink(path):
        os.unlink(path)                                  # replace a symlink by a real file, never write through it
    return path


def safe_save(path, arr, root):
    np.save(safe_target(path, root), arr)


def safe_json(path, obj, root, indent=1):
    """Atomic: a killed task never leaves a half-written json (the stage finalize and resubmit_list.py read the
    checks files)."""
    p = safe_target(path, root)
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
        f.write("\n")
    os.replace(tmp, p)


def prepare_folder(outdir, root):
    """A version folder is rebuilt from scratch; a family-b parent folder made by build_layout.py (real folder with
    data symlinks) loses its symlinks and old diagrams."""
    safe_target(os.path.join(os.path.dirname(outdir), "x"), root)       # check before touching anything
    if os.path.islink(outdir):
        os.unlink(outdir)
    os.makedirs(outdir, exist_ok=True)
    safe_target(os.path.join(outdir, "x"), root)
    for name in os.listdir(outdir):
        p = os.path.join(outdir, name)
        if os.path.islink(p) or os.path.isfile(p):
            os.unlink(p)
        else:
            shutil.rmtree(p)


# ---------------------------------------------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------------------------------------------
def write_run_card(src, dst, nevents, seed):
    txt = open(src).read()
    txt, n1 = re.subn(r"^\s*\d+\s*=\s*nevents\b", f" {nevents} = nevents", txt, flags=re.M)
    txt, n2 = re.subn(r"^\s*-?\d+\s*=\s*iseed\b", f" {seed} = iseed", txt, flags=re.M)
    if n1 != 1 or n2 != 1:
        raise RuntimeError(f"run card edit failed (nevents {n1}, iseed {n2})")
    if re.search(r"=\s*python_seed\b", txt):
        raise RuntimeError("shared run card already has python_seed")
    txt += f" {seed} = python_seed ! unique, equal to iseed (default -2 is a constant)\n"
    with open(dst, "w") as f:
        f.write(txt)


def lhe_facts(lhe):
    """Event count, the incoming PDG pair of every event, the iseed / python_seed read back from the banner."""
    n, inc, cur, ev = 0, [], [], False
    seeds = {}
    with gzip.open(lhe, "rt") as f:
        for line in f:
            s = line.strip()
            if not ev:
                m = re.match(r"^(-?\d+)\s*=\s*(iseed|python_seed)\b", s)
                if m:
                    seeds[m.group(2)] = int(m.group(1))
            if s.startswith("<event"):
                ev, cur = True, []
                continue
            if s.startswith("</event>"):
                ev = False
                n += 1
                inc.append(tuple(cur))
                continue
            if ev and not s.startswith("<") and not s.startswith("#"):
                parts = s.split()
                if len(parts) >= 10 and parts[1] == "-1":
                    cur.append(int(parts[0]))
    return n, inc, seeds


class _LaunchCapture:
    """Stand-in for gp.subprocess: upstream's run_madgraph writes the launch script itself and discards its stdout.
    For launch scripts this prepends `set stdout_level DEBUG` (MadGraph logs the unweighting truncation % only at
    DEBUG, lhe_parser.py:622) and keeps the stdout; every other call passes through unchanged."""

    def __init__(self, real):
        self._real, self.last_launch_stdout = real, None

    def __getattr__(self, name):
        return getattr(self._real, name)

    def run(self, cmd, *args, **kw):
        if isinstance(cmd, list) and len(cmd) == 2 and str(cmd[1]).endswith("_launch.cmd"):
            body = open(cmd[1]).read()
            if not body.startswith("set stdout_level DEBUG"):
                with open(cmd[1], "w") as f:
                    f.write("set stdout_level DEBUG\n" + body)
            res = self._real.run(cmd, *args, **kw)
            self.last_launch_stdout = res.stdout or ""
            return res
        return self._real.run(cmd, *args, **kw)


def unweighting_facts(stdout):
    s = re.sub(r"\x1b\[[0-9;]*m", "", stdout or "")
    trunc = [float(x) for x in re.findall(r"truncation\s+([0-9.eE+-]+)\s*%", s)]
    return dict(truncation_percent=trunc, fail_to_reach_target=len(re.findall(r"fail to reach target", s)),
                not_enough_events=len(re.findall(r"failed to generate enough events", s, flags=re.I)))


def generate_pool(gp, ga, folder, line, pdg_in, pdg_out, nev, seed_k, work_base):
    """One pool = one or more MadEvent runs of the `all` line (fresh dirs, unique seeds), merged, shuffled with the
    first run's seed, first nev rows kept. Asserts the incoming PDG order of every event (ga.parse_lhe_full keeps
    the incoming momenta in encounter order without checking)."""
    MAXRUN = 1000000                                   # MadEvent caps nevents at 1e6 silently (check_nb_events)
    want = int(math.ceil(1.05 * nev))
    nfirst = int(math.ceil(want / MAXRUN))             # e.g. 2 runs of 525k for a task with 1,000,000 events
    parts, runs, attempt = [], [], 0
    have = 0
    while have < nev:
        if attempt >= nfirst + 3:
            raise RuntimeError(f"pool for {folder}: only {have} of {nev} events after {attempt} runs")
        request = int(math.ceil(want / nfirst)) if attempt < nfirst else \
            min(MAXRUN, max(1000, int(math.ceil(1.1 * (nev - have)))))      # top-up: only the missing rows
        seed = 10 * (seed_k + 600 * attempt) + 1          # unique: k <= 600 per process index block
        card = os.path.join(work_base, "_cards", f"{folder}_pool{attempt}.dat")
        os.makedirs(os.path.dirname(card), exist_ok=True)
        write_run_card(os.path.join(cv.PARTON, "run_card.dat"), card, request, seed)
        gp.SHARED_RUN_CARD = card
        proc = {"folder": f"{folder}__pool{attempt}", "madgraph_process": line}
        wdir = os.path.join(work_base, proc["folder"])
        gp.clean_directory(wdir)
        t0 = time.time()
        cap = _LaunchCapture(gp.subprocess) if not isinstance(gp.subprocess, _LaunchCapture) else gp.subprocess
        gp.subprocess = cap
        gp.run_madgraph(proc, wdir, 0, 1, model=MODEL)
        with open(os.path.join(work_base, "_scripts", f"{proc['folder']}_launch.log"), "w") as f:
            f.write(cap.last_launch_stdout or "")
        uw = unweighting_facts(cap.last_launch_stdout)
        lhe = os.path.join(wdir, "Events", "run_01", "unweighted_events.lhe.gz")
        n, inc, seeds = lhe_facts(lhe)
        bad = sum(1 for x in inc if list(x) != pdg_in)
        if bad:
            raise RuntimeError(f"{bad} of {n} events have incoming PDGs != {pdg_in} (mirror?)")
        if seeds.get("iseed") != seed:
            raise RuntimeError(f"banner iseed {seeds} != requested {seed}")
        incoming, outgoing, alphas = ga.parse_lhe_full(lhe, pdg_in, pdg_out)
        parts.append((np.concatenate([incoming, outgoing], axis=1), alphas))
        runs.append(dict(dir=proc["folder"], iseed=seed, banner_seeds=seeds, requested=request, events=n,
                         minutes=round((time.time() - t0) / 60, 2), unweighting=uw))
        have += n
        attempt += 1
    mom = np.concatenate([p[0] for p in parts]); als = np.concatenate([p[1] for p in parts])
    shuffle_seed = runs[0]["iseed"]
    perm = np.random.default_rng(shuffle_seed).permutation(len(mom))
    keep = perm[:nev]
    return mom[keep], als[keep], dict(runs=runs, shuffle_seed=shuffle_seed, merged=len(mom), kept=nev)


def stored_rows(parent, nrows):
    """Momenta (N, n_part, 4), running alpha_s, stored |M|^2 (const, running) of rows [0, nrows) of a stored folder."""
    c = np.load(os.path.join(cv.STORED, parent, "data_const_alpha.npy"), mmap_mode="r")
    r = np.load(os.path.join(cv.STORED, parent, "data_running_alpha.npy"), mmap_mode="r")
    if len(r) < nrows:
        raise RuntimeError(f"{parent}: stored file has {len(r)} rows < {nrows}")
    npart = (r.shape[1] - 2) // 4
    mom = np.array(r[:nrows, :4 * npart]).reshape(nrows, npart, 4)
    if not np.array_equal(mom.reshape(nrows, -1), np.array(c[:nrows, :4 * npart])):
        raise RuntimeError(f"{parent}: const and running files have different momenta")
    return mom, np.array(r[:nrows, 4 * npart]), np.array(c[:nrows, 4 * npart + 1]), np.array(r[:nrows, 4 * npart + 1])


# ---------------------------------------------------------------------------------------------------------------
# Standalone builds and evaluation
# ---------------------------------------------------------------------------------------------------------------
def build(ga, gp, name, line, work_base):
    sa_dir = os.path.join(work_base, f"{name}_sa")
    gp.clean_directory(sa_dir)
    logp = os.path.join(work_base, "_scripts", f"{name}_build.log")
    os.makedirs(os.path.dirname(logp), exist_ok=True)
    ga.build_standalone({"folder": name, "madgraph_process": line}, sa_dir, MODEL, logp)
    ga.build_matrix2py(sa_dir, logp)
    return sa_dir


def evaluate_parallel(sa_dir, pdgs, mom, als, work_base, tag, hel_rows=0, rot_check=0, nproc=1):
    """Rows split into nproc contiguous chunks, one eval_me process each (GOODHEL state is per process; every row's
    value is protected by the explicit lab helicity sum). Checks are recomputed on the concatenated arrays."""
    import concurrent.futures as cf
    n = len(mom)
    nproc = max(1, min(nproc, n // 100))                 # at least 100 rows per chunk
    edges = np.linspace(0, n, nproc + 1).astype(int)
    jobs = []
    with cf.ThreadPoolExecutor(nproc) as ex:
        for j in range(nproc):
            a, b = edges[j], edges[j + 1]
            hr = max(0, min(hel_rows, b) - a)
            jobs.append(ex.submit(evaluate, sa_dir, pdgs, mom[a:b], als[a:b], work_base, f"{tag}_c{j}", hr,
                                  rot_check if j == 0 else 0))
        parts = [j.result() for j in jobs]
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("me_const", "me_run", "nhelm1_run", "sum_cm")}
    hels = [p["hel"] for p in parts if p["hel"].shape[0]]
    out["hel"] = np.concatenate(hels) if hels else parts[0]["hel"]
    for k in ("nhel", "iden", "helavgfactor", "n_diagrams"):
        out[k] = parts[0][k]
    hel, sc, mr = out["hel"], out["sum_cm"], out["me_run"]
    hr = hel.shape[0]
    c = {"n_replaced_by_lab_helicity_sum": int(sum(p["checks"]["n_replaced_by_lab_helicity_sum"] for p in parts)),
         "replaced_rows_first": sum([[int(r) + int(edges[i]) for r in p["checks"]["replaced_rows_first"]]
                                     for i, p in enumerate(parts)], [])[:20],
         "me_const_finite": bool(np.all(np.isfinite(out["me_const"]))), "me_run_finite": bool(np.all(np.isfinite(mr))),
         "me_const_n_nonpositive": int(np.sum(~(out["me_const"] > 0))), "me_run_n_nonpositive": int(np.sum(~(mr > 0))),
         "chunks": int(nproc)}
    if hr:
        c["helsum_vs_nhel-1_cm_maxrel"] = float(np.max(np.abs(hel.sum(1) - sc) / np.abs(sc)))
        lab = np.abs(sc - mr[:hr]) / np.abs(mr[:hr])
        c["cm_vs_lab_summed_maxrel"] = float(lab.max()); c["cm_vs_lab_summed_median"] = float(np.median(lab))
        c["cm_vs_lab_summed_quantiles"] = {q: float(np.quantile(lab, float(q))) for q in ("0.99", "0.999", "0.9999")}
        c["cm_vs_lab_frac_gt_0p005"] = float(np.mean(lab > 0.005))   # fixed-width gauge breaking (frame dependence)
        tiny = np.max(hel, axis=0) <= 1e-20 * np.max(hel.sum(1))
        c["hel_zero_columns"] = [int(k) for k in np.where(tiny)[0]]
        c["hel_negative_entries"] = int(np.sum(hel < 0))
    if "rotation_maxdev_over_sum" in parts[0]["checks"]:
        c["rotation_maxdev_over_sum"] = parts[0]["checks"]["rotation_maxdev_over_sum"]
    out["checks"] = c
    return out


def evaluate(sa_dir, pdgs, mom, als, work_base, tag, hel_rows=0, rot_check=0, original_order=False):
    mp = os.path.join(work_base, f"{tag}_mom.npy"); ap = os.path.join(work_base, f"{tag}_als.npy")
    out = os.path.join(work_base, f"{tag}_eval.npz")
    np.save(mp, mom); np.save(ap, als)
    card = os.path.join(sa_dir, "Cards", "param_card.dat")
    cmd = [sys.executable, os.path.join(HERE, "eval_me.py"),
           "--hel-rows", str(hel_rows), "--rot-check", str(rot_check), "--alpha-fixed", str(cv.ALPHA_S_FIXED)]
    if original_order:
        cmd.append("--original-order")
    # "--" ends the options: a pdg list of an antiquark-first process ("-1,-5,...") would otherwise parse as a flag
    cmd += ["--", sa_dir, card, ",".join(map(str, pdgs)), mp, ap, out]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"eval {tag} failed:\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    z = np.load(out, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["checks"] = json.loads(str(z["checks"]))
    return d


def check_gauge(gp, lines, work_base):
    """MadGraph's `check gauge` per version line (zero widths inside the check). The result is recorded; honly is
    judged by honly_feynman_check instead."""
    script = os.path.join(work_base, "_scripts", "check_gauge.mg5")
    with open(script, "w") as f:
        f.write(f"import model {cv.model_copy(work_base)}\n" + "".join(f"check gauge {l}\n" for l in lines.values()))
    res = subprocess.run([gp.MG5_BIN, script], capture_output=True, text=True, timeout=3000)
    out = re.sub(r"\x1b\[[0-9;]*m", "", res.stdout)
    # one line per process starting in column 0; per-colour-flow 'JAMP' lines are indented
    hits = re.findall(r"^\S.*?\s([0-9.]+e[-+]\d+)\s+(Passed|Failed)\s*$", out, flags=re.M)
    return dict(verdicts=[h[1] for h in hits], rel_diffs=[h[0] for h in hits], n_lines=len(lines),
                not_checked="Not checked processes" in out, returncode=res.returncode)


def honly_feynman_check(gp, ga, line, pdgs, mom, als, work_base):
    """h-only is independent of the gauge parameter xi: the unitary-gauge h-only line equals the Feynman-gauge line
    with the G0 also excluded. `check gauge` cannot test this: it fails here from the orphan G0 (the Z's Goldstone
    boson, which '/ a z' keeps in Feynman gauge)."""
    name = "honly_feynman"
    sa_dir = os.path.join(work_base, f"{name}_sa")
    gp.clean_directory(sa_dir)
    script = os.path.join(work_base, "_scripts", f"{name}.mg5")
    with open(script, "w") as f:
        f.write(f"set gauge Feynman\nimport model {cv.model_copy(work_base)}\nset group_subprocesses False\n"
                f"generate {line} g0\noutput standalone {sa_dir} --prefix=int\n")
    res = subprocess.run([gp.MG5_BIN, script], capture_output=True, text=True, timeout=900)
    if res.returncode != 0:
        raise RuntimeError(f"Feynman-gauge h-only output failed:\n{res.stdout[-2000:]}")
    shutil.copy2(gp.SHARED_PARAM_CARDS["sm"], os.path.join(sa_dir, "Cards", "param_card.dat"))
    ga.build_matrix2py(sa_dir, os.path.join(work_base, "_scripts", f"{name}_build.log"))
    return evaluate(sa_dir, pdgs, mom, als, work_base, name)


# ---------------------------------------------------------------------------------------------------------------
# Folder writing (stored layout)
# ---------------------------------------------------------------------------------------------------------------
def write_version_folder(gp, pam, va, root, catalog_entry, folder, line, mom, als, ev, name_to_mass):
    outdir = os.path.join(root, "processes", folder)
    prepare_folder(outdir, root)
    n = len(mom)
    flat = mom.reshape(n, -1)
    const = np.concatenate([flat, np.full((n, 1), cv.ALPHA_S_FIXED), ev["me_const"][:, None]], axis=1)
    run = np.concatenate([flat, als[:, None], ev["me_run"][:, None]], axis=1)
    safe_save(os.path.join(outdir, "data_const_alpha.npy"), const, root)
    safe_save(os.path.join(outdir, "data_running_alpha.npy"), run, root)

    amp = va.amplitude(line, expected_pdgs=_pdgs_of(catalog_entry))
    ddir = os.path.join(outdir, "diagrams")
    process = dict(catalog_entry)
    process["folder"] = folder
    strings = rv.render_edgelists(gp, process, va.model, amp, ddir)
    internals = cv.internals_of_edgelists(strings)
    process["proc_str"] = cv.version_proc_str(catalog_entry["proc_str"], internals)
    process["madgraph_process"] = catalog_entry["madgraph_process"]          # the parent's bare process line
    n_png, virtuals = rv.render_diagrams(gp, process, va.model, amp, ddir)

    from tools.downsize_diagrams import collect_tasks, process_task           # adaptive images, both image folders
    for task in collect_tasks(parton_dir=Path(root), subdirs=["without_couplings", "with_couplings"],
                              output_suffix="adaptive", processes=[folder]):
        process_task(task, crop_margin=16, fixed_budget=None)

    gp.write_metadata(process, n, outdir, model="sm", virtuals=virtuals, name_to_mass=name_to_mass)
    mp = os.path.join(outdir, "metadata.json")
    meta = json.load(open(mp))
    meta["alpha_s_fixed"] = cv.ALPHA_S_FIXED
    safe_json(mp, meta, root, indent=2)
    if not pam.patch_one(outdir):
        raise RuntimeError(f"patch_one failed for {folder}")
    meta = json.load(open(mp))
    n_diag = len(amp.get("diagrams"))
    if len(strings) != n_diag or n_png != 2 * n_diag:
        raise RuntimeError(f"{folder}: {len(strings)} edge lists, {n_png} PNGs for {n_diag} diagrams")
    if n_diag != int(ev["n_diagrams"]):
        raise RuntimeError(f"{folder}: prompt has {n_diag} diagrams, target matrix.f has {int(ev['n_diagrams'])}")
    return dict(proc_str=process["proc_str"], intermediates=meta["intermediates"], n_diagrams=n_diag,
                virtuals=virtuals, num_events=n)


def _pdgs_of(entry):
    import generate_amplitudes as ga
    n2p = ga._load_name_to_pdg()
    return [n2p[x] for x in entry["incoming"]] + list(entry["pdg_ids_outgoing"])


def write_helicity(root, folder, ev):
    hel = ev["hel"]
    keep = np.where(np.max(hel, axis=0) > 1e-20 * np.max(hel.sum(1)))[0]      # drops exact zeros and round-off columns
    path = os.path.join(root, "extra", "helicity", f"{folder}.npz")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(safe_target(path, root), values=hel[:, keep], columns=keep, nhel=ev["nhel"],
             iden=ev["iden"], helavgfactor=ev["helavgfactor"], frame=cv.FRAME,
             alpha_s="the row's alpha_s of data_running_alpha.npy",
             normalisation="|M_k|^2/IDEN = smatrixhel(nhel=k)/HELAVGFACTOR; sum over columns = |M|^2 in this frame")
    return dict(rows=int(hel.shape[0]), ncomb=int(hel.shape[1]), kept_columns=int(len(keep)))


# ---------------------------------------------------------------------------------------------------------------
# Physics checks
# ---------------------------------------------------------------------------------------------------------------
def differs(v, p):
    r = np.abs(v / p - 1.0)
    lg = np.abs(np.log(v / p))
    return dict(median=float(np.median(r)), min=float(r.min()), frac_below_1em6=float(np.mean(r < 1e-6)),
                frac_abslog_gt_0p05=float(np.mean(lg > 0.05)), frac_abslog_gt_0p5=float(np.mean(lg > 0.5)))


def interference_b(P, E, A):
    I = A - P - E
    rel = np.abs(I) / A
    bound = 2 * np.sqrt(P * E) * (1 + 1e-9) + 1e-12 * A
    sig = rel > 1e-12                                   # signs only where |I| is above round-off
    pos, neg = bool(np.any(I[sig] > 0)), bool(np.any(I[sig] < 0))
    cls = "zero" if rel.max() < 1e-10 else ("both" if pos and neg else ("single+" if pos else "single-"))
    return dict(cls=cls, rows_below_noise=int(np.sum(~sig)), max_rel=float(rel.max()), median_rel=float(np.median(rel)), frac_negative=float(np.mean(I < 0)),
                bound_violations=int(np.sum(np.abs(I) > bound)))


_DY_F = {"u": (2 / 3, 0.5, 3), "c": (2 / 3, 0.5, 3), "d": (-1 / 3, -0.5, 3), "s": (-1 / 3, -0.5, 3),
         "e-": (-1.0, -0.5, 1), "mu-": (-1.0, -0.5, 1)}


def dy_formula(s, cos, parts, f, l, card):
    """Analytic tree-level |M|^2 of massless f f~ -> l- l+ through an s-channel photon (parts 'a'), Z ('z') or both
    ('az'), averaged over spins and colours, at CM energy squared s and cos = cosine of the angle between f and l-.
    Couplings from T3 and Q (_DY_F: u, c, d, s, e-, mu-); alpha_EW, G_F, m_Z and the fixed Z width from the param
    card, m_W and sin^2 theta_W derived from them."""
    txt = open(card).read()
    val = lambda blk, i: float(re.search(rf"(?ims)^block\s+{blk}\b.*?^\s*{i}\s+(\S+)", txt).group(1))
    aewm1, gf, mz = val("sminputs", 1), val("sminputs", 2), val("mass", 23)
    wz = float(re.search(r"(?im)^DECAY\s+23\s+(\S+)", txt).group(1))
    aew = 1.0 / aewm1
    mw = np.sqrt(mz ** 2 / 2 + np.sqrt(mz ** 4 / 4 - np.pi * aew * mz ** 2 / (np.sqrt(2) * gf)))
    sw2 = 1 - mw ** 2 / mz ** 2; cw2 = 1 - sw2; e2 = 4 * np.pi * aew
    (qf, t3f, nc), (ql, t3l, _) = _DY_F[f], _DY_F[l]
    gfl = {"L": t3f - qf * sw2, "R": -qf * sw2}; gll = {"L": t3l - ql * sw2, "R": -ql * sw2}
    chi = s / (s - mz ** 2 + 1j * mz * wz)
    tot = 0.0
    for lf in "LR":
        for ll in "LR":
            amp = (qf * ql if "a" in parts else 0) + (gfl[lf] * gll[ll] / (sw2 * cw2) * chi if "z" in parts else 0)
            tot = tot + np.abs(amp) ** 2 * ((1 + cos) ** 2 if lf == ll else (1 - cos) ** 2)
    return e2 ** 2 / (4 * nc) * tot


def dy_analytic_check(entry, ev, mom, als, pdgs, work_base, card, nrows=1000):
    """The photon, zboson and parent versions of the massless Drell-Yan processes against dy_formula, on exactly
    massless CM momenta rebuilt from each of the first nrows rows (the stored rows are slightly off shell: ~1e-7
    effects). Tolerance fixed beforehand: 1e-12. Massive fermions (b, tau): not applicable (mass terms ~4m^2/s)."""
    f, l = entry["incoming"][0], entry["outgoing"][0]
    if f not in _DY_F or l not in _DY_F:
        return dict(applicable=False, reason=f"massive fermion ({f}, {l})")
    n = min(nrows, len(mom))
    k = np.empty((n, 4, 4)); s_ = np.empty(n); c_ = np.empty(n)
    for i in range(n):
        p = mom[i]
        b = (p[0, 3] + p[1, 3]) / (p[0, 0] + p[1, 0]); gm = 1 / np.sqrt(1 - b * b); q = p.copy()
        q[:, 0] = gm * (p[:, 0] - b * p[:, 3]); q[:, 3] = gm * (p[:, 3] - b * p[:, 0])
        rs = q[0, 0] + q[1, 0]; nn = q[2, 1:] / np.linalg.norm(q[2, 1:]); E = rs / 2
        k[i] = [[E, 0, 0, E], [E, 0, 0, -E], [E, *(E * nn)], [E, *(-E * nn)]]
        s_[i], c_[i] = rs * rs, nn[2]
    out = dict(applicable=True, rows=n, tolerance=1e-12)
    for v, parts in (("photon", "a"), ("zboson", "z"), ("parent", "az")):
        e = evaluate(ev[v]["sa_dir"], pdgs, k, als[:n], work_base, f"dy_{v}")
        out[f"{v}_maxrel"] = float(np.max(np.abs(dy_formula(s_, c_, parts, f, l, card) / e["me_run"] - 1)))
    return out


def decomposition_a(parent, parts):
    """parent = sum of the gauge-invariant pieces + their interferences: |parent - sum| <= sum_{i<j} 2 sqrt(v_i v_j)."""
    s = sum(parts.values())
    names = list(parts)
    bound = sum(2 * np.sqrt(parts[a] * parts[b]) for i, a in enumerate(names) for b in names[i + 1:])
    res = parent - s
    return dict(max_rel_residual=float(np.max(np.abs(res) / parent)), median_rel_residual=float(np.median(np.abs(res) / parent)),
                frac_negative=float(np.mean(res < 0)),
                bound_violations=int(np.sum(np.abs(res) > bound * (1 + 1e-9) + 1e-12 * parent)))


# ---------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--root", required=True, help="dataset root (the Complete-LO dataset folder, or a test folder)")
    ap.add_argument("--nevents", type=int, required=True)
    ap.add_argument("--hel-rows", type=int, default=120000)
    ap.add_argument("--rot-check", type=int, default=0)
    ap.add_argument("--stored-check-rows", type=int, default=1000)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--proof", action="store_true",
                    help="smoke only: also write the parent line through the driver into <root>/proof/processes/"
                         "<folder>__proof (proof of structure against the stored folder)")
    a = ap.parse_args()

    root = os.path.abspath(a.root)
    work_base = os.environ.get("MG5_WORK_BASE") or os.path.join(os.environ.get("TMPDIR", "/tmp"), "cv_work")
    os.makedirs(work_base, exist_ok=True)
    gp, ga, pam = cv.load_pipeline(work_base, os.path.join(root, "processes"))
    os.chdir(work_base)                                       # MG5 writes cwd-relative byproducts (as ga.main does)
    global MODEL
    MODEL = cv.model_copy(work_base)
    gp.SHARED_PARAM_CARDS[MODEL] = gp.SHARED_PARAM_CARDS["sm"]

    fam = cv.load_families()
    folder = a.folder
    family = cv.family_of(folder, fam)
    if family is None:
        raise SystemExit(f"{folder} is not a family a/b training process")
    split = json.load(open(os.path.join(cv.PARTON, "test_split.json")))
    held = {f for g in split["interpolation"] + split["extrapolation"] for f in g["folders"]}
    if folder in held:
        raise SystemExit(f"{folder} is held out")
    catalog = {e["folder"]: e for e in json.load(open(os.path.join(cv.PARTON, "process_catalog_sm.json")))}
    entry = catalog[folder]
    name_to_pdg = ga._load_name_to_pdg()
    pdg_in = [name_to_pdg[x] for x in entry["incoming"]]
    pdgs = pdg_in + entry["pdg_ids_outgoing"]
    lines = cv.version_lines(folder, fam)
    versions = list(lines)
    N = a.nevents
    res = dict(folder=folder, family=family, lines=lines, nevents=N, started=time.strftime("%Y-%m-%dT%H:%M:%S"))
    log(f"{folder} family {family}: {lines}")
    p = os.path.join(root, "extra", "catalog", f"{folder}.json")   # a stale catalog from an earlier run never counts
    if os.path.isfile(p):
        os.unlink(safe_target(p, root))
    os.makedirs(os.path.join(root, "extra", "checks"), exist_ok=True)   # a started-but-unfinished stub: finalize rolls
    safe_json(os.path.join(root, "extra", "checks", f"{folder}.json"),   # back a task killed before its checks write
              {"folder": folder, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "failures": []}, root)

    # events
    if family == "a":
        mom, als, st_const, st_run = stored_rows(folder, N)
        res["events"] = dict(source=f"stored {folder} rows [0,{N})")
    else:
        k = fam["family_b"].index(folder) + 1 + a.seed_offset
        mom, als, info = generate_pool(gp, ga, folder, lines["all"], pdg_in, entry["pdg_ids_outgoing"], N, k, work_base)
        res["events"] = dict(source="all-line pool", **info)

    # builds + evaluation
    ev = {}
    for v in versions:
        t0 = time.time()
        sa = build(ga, gp, f"{folder}__{v}", lines[v], work_base)
        ev[v] = evaluate_parallel(sa, pdgs, mom, als, work_base, v, hel_rows=a.hel_rows, rot_check=a.rot_check,
                                  nproc=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
        ev[v]["sa_dir"] = sa
        log(f"{v}: built+evaluated in {time.time() - t0:.0f}s, checks {ev[v]['checks']}")

    checks = {v: ev[v]["checks"] for v in versions}
    # stored reproduction: the parent line on stored rows reproduces the stored |M|^2 exactly. eval_me.py replays the
    # call order of generate_amplitudes.compute_me2 in a fresh process and counts the stored rows whose nhel=-1 value
    # misses helicities (explicit lab sum differs): a finding about the stored dataset
    if family == "a":
        k = min(a.stored_check_rows, N)
        smom, sals, sc, sr = mom[:k], als[:k], st_const[:k], st_run[:k]
    else:
        smom, sals, sc, sr = stored_rows(folder, a.stored_check_rows)
    e2 = evaluate(ev["parent"]["sa_dir"], pdgs, smom, sals, work_base, "parent_stored", original_order=True)
    checks["stored_reproduction"] = dict(rows=len(smom), running_equal=bool(np.array_equal(e2["nhelm1_run"], sr)),
                                         const_equal=bool(np.array_equal(e2["nhelm1_const"], sc)),
                                         stored_rows_missing_helicities=e2["checks"]["n_missing_helicities"],
                                         missing_max_rel=e2["checks"]["max_rel_missing"])
    if family == "a" and np.max(np.abs(ev["parent"]["me_run"][:len(smom)] / e2["labsum_run"] - 1)) > 1e-12:
        checks["stored_reproduction"]["note"] = "parent cross-target column (explicit sum) differs from the stored file"
    # helicity tables identical across versions of one process
    checks["nhel_identical"] = all(np.array_equal(ev[v]["nhel"], ev["parent"]["nhel"]) and
                                   int(ev[v]["iden"]) == int(ev["parent"]["iden"]) for v in versions)
    checks["rule7_differs_from_parent"] = {v: differs(ev[v]["me_run"], ev["parent"]["me_run"])
                                           for v in versions if v != "parent"}
    if family == "b":
        checks["interference"] = interference_b(ev["parent"]["me_run"], ev["ew"]["me_run"], ev["all"]["me_run"])
    else:
        parts = {v: ev[v]["me_run"] for v in versions if v != "parent"}
        checks["decomposition"] = decomposition_a(ev["parent"]["me_run"], parts)
        if "honly" in lines:
            n_h = min(200, N)
            ef = honly_feynman_check(gp, ga, lines["honly"], pdgs, mom[:n_h], als[:n_h], work_base)
            ok = ev["honly"]["me_run"][:n_h] > 0
            checks["honly_feynman_equal_maxrel"] = float(np.max(np.abs(ef["me_run"][ok] / ev["honly"]["me_run"][:n_h][ok] - 1)))
    if family == "a" and folder in fam["drell_yan"]:
        checks["dy_analytic"] = dy_analytic_check(entry, ev, mom, als, pdgs, work_base, gp.SHARED_PARAM_CARDS["sm"])
    checks["check_gauge"] = check_gauge(gp, {v: l for v, l in lines.items() if v != "parent"}, work_base)

    # hard failures before anything is written
    fails = []
    for v in versions:
        c = checks[v]
        if not (c["me_const_finite"] and c["me_run_finite"]) or c["me_const_n_nonpositive"] or c["me_run_n_nonpositive"]:
            fails.append(f"{v}: non-finite or non-positive |M|^2")
        if not (c.get("helsum_vs_nhel-1_cm_maxrel", 0) <= 1e-12):              # NaN fails
            fails.append(f"{v}: per-helicity sum != nhel=-1 (same frame) {c['helsum_vs_nhel-1_cm_maxrel']:.2e}")
        if c.get("hel_negative_entries", 0):
            fails.append(f"{v}: negative per-helicity values")
        if not (c.get("rotation_maxdev_over_sum", 0) <= 1e-4):      # real violations are O(1); 1e-7 seen from off-shell rounding
            fails.append(f"{v}: rotation dependence {c['rotation_maxdev_over_sum']:.2e} > 1e-4")
    sr = checks["stored_reproduction"]
    if not (sr["running_equal"] and sr["const_equal"]):
        fails.append(f"stored reproduction failed: {sr}")
    if not checks["nhel_identical"]:
        fails.append("helicity tables differ between versions")
    for v, d in checks["rule7_differs_from_parent"].items():
        if not (d["median"] >= 1e-6):
            fails.append(f"{v}: not measurably different from the parent (median {d['median']:.1e})")
    dy = checks.get("dy_analytic", {})
    if dy.get("applicable") and not (max(dy[f"{v}_maxrel"] for v in ("photon", "zboson", "parent")) <= dy["tolerance"]):
        fails.append(f"analytic Drell-Yan check failed: {dy}")
    if family == "a":                                  # the versions partition the parent's diagrams
        nd = {v: int(ev[v]["n_diagrams"]) for v in versions}
        checks["diagram_partition"] = nd
        if sum(nd[v] for v in versions if v != "parent") != nd["parent"]:
            fails.append(f"family a versions do not partition the parent's diagrams: {nd}")
    else:
        nd = {v: int(ev[v]["n_diagrams"]) for v in versions}
        checks["diagram_partition"] = nd
        if nd["parent"] + nd["ew"] != nd["all"]:
            fails.append(f"family b parent + ew != all diagrams: {nd}")
    if family == "b" and checks["interference"]["bound_violations"]:
        fails.append(f"interference bound violated on {checks['interference']['bound_violations']} rows")
    if family == "a" and checks["decomposition"]["bound_violations"]:
        fails.append(f"decomposition bound violated on {checks['decomposition']['bound_violations']} rows")
    heavy = any(x in ("b", "b~", "ta-", "ta+") for x in entry["incoming"] + entry["outgoing"])
    cg = checks["check_gauge"]
    for v, d, verdict in zip([v for v in versions if v != "parent"], cg["rel_diffs"], cg["verdicts"]):
        if v == "honly":                               # orphan G0 at O(1): judged by the Feynman comparison instead
            continue
        if v == "photon" and heavy:                    # orphan-G0 exception for b/tau: measured <= 3.5e-5
            if not (float(d) <= 1e-4):
                fails.append(f"{v}: check gauge relative difference {d} > 1e-4 (b/tau photon exception)")
        elif verdict != "Passed":
            fails.append(f"{v}: check gauge {verdict} ({d})")
    if len(checks["check_gauge"]["rel_diffs"]) != len(versions) - 1:
        fails.append(f"check gauge: parsed {len(checks['check_gauge']['rel_diffs'])} results for {len(versions) - 1} lines")
    if "honly_feynman_equal_maxrel" in checks and not checks["honly_feynman_equal_maxrel"] <= 1e-10:   # NaN fails
        fails.append(f"h-only gauge-parameter dependence {checks['honly_feynman_equal_maxrel']:.2e}")
    res["checks"] = checks
    res["failures"] = fails
    os.makedirs(os.path.join(root, "extra", "checks"), exist_ok=True)
    safe_json(os.path.join(root, "extra", "checks", f"{folder}.json"), res, root)
    if fails:
        log("FAILED: " + "; ".join(fails))
        sys.exit(2)

    # write folders (family a parent: the folder build_layout.py made, stored data symlinked, re-rendered diagrams)
    from render_version import VersionAmplitudes
    va = VersionAmplitudes(MODEL)                      # scratch copy (never a pickle target in the shared install)
    name_to_mass = gp._build_name_to_mass(va.model, gp.SHARED_PARAM_CARDS["sm"])
    written = [v for v in versions if not (family == "a" and v == "parent")]
    cross_cols = versions
    if family == "a":                                  # the parent folder's data file is the stored file: its own
        n_diff = int(np.sum(np.abs(ev["parent"]["me_run"] - st_run) > 1e-12 * np.abs(st_run)))   # column = stored
        res["checks"]["stored_rows_differ_from_explicit_helicity_sum"] = n_diff
        ev["parent"]["me_run"] = st_run
    cross = np.stack([ev[v]["me_run"] for v in cross_cols], axis=1)
    catalog_rows = {}
    try:
        _write_all(a, gp, pam, va, root, family, folder, entry, lines, versions, written, cross_cols, cross, mom, als, ev,
                   name_to_mass, res, catalog_rows)
    except Exception:
        for v in versions:                                 # a version that failed while writing is left out entirely
            vf = cv.version_folder(folder, v)
            d = os.path.join(root, "processes", vf)
            if v in written and os.path.isdir(d) and not os.path.islink(d):
                shutil.rmtree(d)
            for p in (os.path.join(root, "extra", "cross_targets", f"{vf}.npy"),
                      os.path.join(root, "extra", "helicity", f"{vf}.npz")):
                if os.path.isfile(p):
                    os.unlink(p)
        if family == "b":                                  # the parent folder is a stored process: restore it as
            import build_layout                            # build_layout made it (stored data symlinked, corrected prompt)
            build_layout.links(root, only=[folder], touch_others=False, rebuild=True)
        raise


def _write_all(a, gp, pam, va, root, family, folder, entry, lines, versions, written, cross_cols, cross, mom, als, ev,
               name_to_mass, res, catalog_rows):
    for v in versions:
        vf = cv.version_folder(folder, v)
        row = dict(folder=vf, parent=folder, family=family, version=v, line=lines[v], model="sm", theory="SM",
                   events=res["events"], helicity=write_helicity(root, vf, ev[v]),
                   cross_target_columns=[cv.version_folder(folder, c) for c in cross_cols])
        if v in written:
            row.update(write_version_folder(gp, pam, va, root, entry, vf, lines[v], mom, als, ev[v], name_to_mass))
        else:
            row.update(dict(proc_str=entry["proc_str"], note="stored data (symlinked) and metadata; diagrams re-rendered by build_layout; cross targets on stored rows"))
        cpath = os.path.join(root, "extra", "cross_targets", f"{vf}.npy")
        os.makedirs(os.path.dirname(cpath), exist_ok=True)
        safe_save(cpath, cross, root)
        own = cross[:, cross_cols.index(v)]
        data_run = np.load(os.path.join(root, "processes", vf, "data_running_alpha.npy"), mmap_mode="r")[:len(own), -1]
        if not np.array_equal(own, data_run):          # family-a parent: against the stored file (first N rows)
            raise RuntimeError(f"{vf}: own cross-target column != data file")
        catalog_rows[vf] = row
        log(f"wrote {vf}")
    if a.proof and family == "a":
        proof_root = os.path.join(root, "proof")
        os.makedirs(os.path.join(proof_root, "processes"), exist_ok=True)
        info = write_version_folder(gp, pam, va, proof_root, entry, f"{folder}__proof", lines["parent"], mom, als,
                                    ev["parent"], name_to_mass)
        log(f"proof folder written: {info}")
    os.makedirs(os.path.join(root, "extra", "catalog"), exist_ok=True)
    safe_json(os.path.join(root, "extra", "catalog", f"{folder}.json"), catalog_rows, root)
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    safe_json(os.path.join(root, "extra", "checks", f"{folder}.json"), res, root)
    if not a.keep_work:
        for v in versions:
            gp.clean_directory(ev[v]["sa_dir"])
    log("done")


def main_guarded():
    """Any exception leaves a checks file with the traceback (no silent missing record; resubmit_list lists it)."""
    a = argparse.ArgumentParser(add_help=False)
    a.add_argument("--folder"); a.add_argument("--root")
    k, _ = a.parse_known_args()
    root_abs = os.path.abspath(k.root) if k.root else None   # before main() changes the working directory
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        import traceback
        if k.folder and root_abs:
            d = os.path.join(root_abs, "extra", "checks")
            os.makedirs(d, exist_ok=True)
            p = os.path.join(d, f"{k.folder}.json")
            prev = {}
            try:
                prev = json.load(open(p))
            except Exception:
                pass
            prev.pop("finished", None)
            prev["failures"] = prev.get("failures") or [traceback.format_exc()[-3000:]]
            prev["crash"] = True
            tmp = p + ".tmp"
            with open(tmp, "w") as f:
                json.dump(prev, f, indent=1)
            os.replace(tmp, p)
        raise


if __name__ == "__main__":
    main_guarded()
