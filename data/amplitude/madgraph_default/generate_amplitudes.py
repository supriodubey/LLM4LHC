#!/usr/bin/env python3
"""
generate_amplitudes.py
=======================
Makes the MadGraph-default amplitude dataset
(data/amplitude/madgraph_default/README.md). Companion to
data/parton/generate_processes.py: for each process in the catalog it
generates events with the exact same shared cards (via
``generate_processes.run_madgraph``), then builds a MadGraph ``standalone``
matrix-element evaluator and computes |M|^2 for every event, twice -- once
at a fixed alpha_s and once at the true per-event running alpha_s MadGraph
actually used (AQCDUP, from the dynamical scale choice).

Main functions: main (the command line: every catalog entry, one entry or
one folder) and process_one_amplitude (one process). patch_amplitude_metadata.py
then adds the row layout and value ranges to every metadata.json. The
Complete-LO generator (data/amplitude/complete_lo/generation/) imports this
module: it calls build_standalone, build_matrix2py and parse_lhe_full, and,
in repro/stored/b_stored_task.py there, main to regenerate this dataset.

Diagrams and metadata are self-generated using the same MadGraph Python-API
machinery generate_processes.py itself uses (render_diagrams/render_edgelists/
write_metadata) -- deterministic given (model, process string) alone,
independent of the event sample. The PNG-rendering step calls Ghostscript
("gs") and ImageMagick ("convert") from PATH (generate_processes.py).

For each process folder this writes, alongside diagrams/ and metadata.json:
  - data_const_alpha.npy    [N, 4*n_part + 2] = (momenta(4*n_part), alpha_s,
                             me2), alpha_s held fixed (--alpha-s, default 0.13)
                             for every row.
  - data_running_alpha.npy  same layout, alpha_s = the true per-event AQCDUP,
                             me2 evaluated at that value.

``n_part = n_incoming + n_outgoing``; momenta are ordered incoming (process
definition order) then outgoing (matching metadata.json's "outgoing" order),
i.e. the same MadGraph leg order used everywhere else in this pipeline.
Outgoing-only momenta (the CFM head's convention) are columns
``[4*n_incoming : 4*n_part]``.

Usage (data/amplitude/madgraph_default/README.md):
    # MadGraph in $MG5_DIR and a scratch folder in $MG5_WORK_BASE (the
    # variables of data/parton/generate_processes.py), the output folder in
    # $AMPLITUDE_OUTPUT_BASE; a Python with numpy and f2py, gfortran, and
    # Ghostscript/ImageMagick ("gs"/"convert" on PATH, see above).
    python3 data/amplitude/madgraph_default/generate_amplitudes.py --workers 8
    python3 data/amplitude/madgraph_default/generate_amplitudes.py --catalog-index 42   # SLURM array task
"""

import argparse
import gzip
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import textwrap
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "parton"))
import generate_processes as gp

ALPHA_S_FIXED_DEFAULT = 0.13
PARTICLES_JSON = os.path.join(gp.BASE_DIR, "metadata", "particles.json")

# The full dataset (~511 GB at 1M events/process across 1501 processes) goes
# to its own data folder, not to generate_processes.py's own OUTPUT_BASE
# (<repo>/data/parton/processes/, the CFM momenta dataset). Keep that folder
# on storage that is backed up or extended in time; the server files
# (config/servers/<server>.ini) name it madgraph_default_store. No default:
# _output_dir stops when it is not set or not named processes.
AMPLITUDE_OUTPUT_BASE = os.environ.get("AMPLITUDE_OUTPUT_BASE")


def _output_dir(folder: str) -> str:
    """The output folder of one process, <$AMPLITUDE_OUTPUT_BASE>/<folder>. The base must be named processes: the
    adaptive-image step reads the diagrams from <its parent>/processes/<folder> (collect_tasks)."""
    if not AMPLITUDE_OUTPUT_BASE:
        sys.exit("generate_amplitudes: set AMPLITUDE_OUTPUT_BASE to the output folder "
                 "(data/amplitude/madgraph_default/README.md)")
    if os.path.basename(os.path.normpath(AMPLITUDE_OUTPUT_BASE)) != "processes":
        sys.exit(f"generate_amplitudes: AMPLITUDE_OUTPUT_BASE must end in /processes (e.g. /data/run1/processes), "
                 f"not {AMPLITUDE_OUTPUT_BASE}: the adaptive images are read from <its parent>/processes/<process>")
    return os.path.join(AMPLITUDE_OUTPUT_BASE, folder)


def _load_name_to_pdg() -> dict:
    with open(PARTICLES_JSON) as f:
        data = json.load(f)
    return {p["name"]: p["pdg_id"] for p in data["particles"]}


# ---------------------------------------------------------------------------
# Standalone matrix-element evaluator
# ---------------------------------------------------------------------------

def build_standalone(process: dict, sa_dir: str, model: str, log_path: str) -> None:
    """Second MG5 output for the same process: a standalone matrix-element
    evaluator (matrix2py), independent of the madevent output used for event
    generation. ``--prefix=int`` is required: it produces the combined
    ``all_matrix2py`` module whose ``smatrixhel`` takes alpha_s as a real
    argument, rather than the per-subprocess module's Fortran common-block
    variable (found not to propagate into the calculation when set from
    Python)."""
    mg_proc = process["madgraph_process"]
    scripts_dir = os.path.join(gp.WORK_BASE, "_scripts")
    gp.ensure_directory(scripts_dir)
    sa_script = os.path.join(scripts_dir, f"{process['folder']}_standalone.cmd")
    with open(sa_script, "w") as f:
        f.write(textwrap.dedent(f"""\
            import model {model}
            set group_subprocesses False
            generate {mg_proc}
            output standalone {sa_dir} --prefix=int
        """))
    result = subprocess.run([gp.MG5_BIN, sa_script], capture_output=True,
                             text=True, timeout=600)
    with open(log_path, "a") as f:
        f.write(f"\n$ {gp.MG5_BIN} {sa_script}\n{result.stdout}\n{result.stderr}\n")
    if result.returncode != 0:
        raise RuntimeError(f"MG5 standalone output failed for {process['folder']}")
    cards_dir = os.path.join(sa_dir, "Cards")
    shutil.copy2(gp.SHARED_PARAM_CARDS[model], os.path.join(cards_dir, "param_card.dat"))


def build_matrix2py(sa_dir: str, log_path: str) -> str:
    """Compile all_matrix2py.so via f2py. f2py runs under the Python that
    runs this script (sys.executable), which therefore needs numpy.f2py and
    the Python headers (Python.h); a bare system Python may lack both."""
    sub = os.path.join(sa_dir, "SubProcesses")
    env = os.environ.copy()
    env["MENUM"] = "2"
    env["F2PY"] = f"{sys.executable} -m numpy.f2py"
    p_dirs = [d for d in os.listdir(sub)
              if d.startswith("P") and os.path.isdir(os.path.join(sub, d))]
    inc_flags = " ".join([f"-I{os.path.join(sub, d)}" for d in p_dirs] + [f"-I{sub}"])
    env["FFLAGS"] = (env.get("FFLAGS", "") + " -fPIC " + inc_flags).strip()
    abs_lib = os.path.abspath(os.path.join(sa_dir, "lib"))
    result = subprocess.run(
        ["make", "all_matrix2py.so",
         f"LINKLIBS_ME=-L{abs_lib} -ldhelas -lmodel",
         f"LINKLIBS_ALL=-L{abs_lib} -lmatrix -ldhelas -lmodel"],
        cwd=sub, capture_output=True, text=True, env=env, timeout=900,
    )
    with open(log_path, "a") as f:
        f.write(f"\n$ make all_matrix2py.so  (cwd={sub})\n{result.stdout}\n{result.stderr}\n")
    if result.returncode != 0:
        raise RuntimeError(f"all_matrix2py.so build failed in {sub}")
    return sub


# ---------------------------------------------------------------------------
# LHE parsing (incoming + outgoing + true alpha_s)
# ---------------------------------------------------------------------------

def parse_lhe_full(lhe_gz_path: str, pdg_incoming: list[int],
                    pdg_outgoing: list[int]):
    """Single pass over the LHE file: outgoing momenta reordered to match
    pdg_outgoing (identical convention to generate_processes.parse_lhe_momenta),
    incoming momenta (kept in encounter order, which for LHE always matches
    the process-definition order), and the true per-event AQCDUP from the
    event header. Deliberately not reusing parse_lhe_momenta: that would
    require a second full pass over a file with up to 1M events."""
    incoming_all, outgoing_all, alphas_all = [], [], []
    with gzip.open(lhe_gz_path, "rt") as f:
        in_event = False
        header = None
        cur_in, cur_out = [], []
        for line in f:
            s = line.strip()
            if "<event>" in s:
                in_event, header, cur_in, cur_out = True, None, [], []
                continue
            if "</event>" in s:
                in_event = False
                remaining = list(cur_out)
                ordered = []
                for target in pdg_outgoing:
                    for i, (pid, E, px, py, pz) in enumerate(remaining):
                        if pid == target:
                            ordered.append([E, px, py, pz])
                            remaining.pop(i)
                            break
                    else:
                        raise ValueError(
                            f"Could not find outgoing particle with PDG ID "
                            f"{target} in event.")
                incoming_all.append([[E, px, py, pz] for _, E, px, py, pz in cur_in])
                outgoing_all.append(ordered)
                alphas_all.append(header[5])
                continue
            if in_event:
                if s.startswith("<") or s.startswith("#"):
                    continue
                parts = s.split()
                if len(parts) < 10:
                    if header is None:
                        header = [float(x) for x in parts]
                    continue
                pdg_id, status = int(parts[0]), int(parts[1])
                px, py, pz, E = (float(parts[6]), float(parts[7]),
                                  float(parts[8]), float(parts[9]))
                if status == -1:
                    cur_in.append((pdg_id, E, px, py, pz))
                elif status == 1:
                    cur_out.append((pdg_id, E, px, py, pz))
    return (np.array(incoming_all, dtype=np.float64),
            np.array(outgoing_all, dtype=np.float64),
            np.array(alphas_all, dtype=np.float64))


def compute_me2(sub_dir: str, param_card: str, pdgs_full: list[int],
                 momenta_full: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """|M|^2 of every event from the compiled standalone module, summed over
    helicities (nhel = -1). alphas: [N] per-event alpha_s to evaluate at (may
    be a constant broadcast array or the true per-event running value)."""
    if sub_dir not in sys.path:
        sys.path.insert(0, sub_dir)
    if "all_matrix2py" in sys.modules:
        del sys.modules["all_matrix2py"]
    import all_matrix2py as matrix2py

    cwd = os.getcwd()
    os.chdir(os.path.dirname(sub_dir))  # ident_card.dat lookup is relative
    try:
        matrix2py.initialise(param_card)
    finally:
        os.chdir(cwd)

    n = len(momenta_full)
    me2 = np.empty(n, dtype=np.float64)
    for i in range(n):
        p2 = momenta_full[i].T.tolist()  # (n_part, 4) -> fortran (4, n_part)
        me2[i] = matrix2py.smatrixhel(pdgs_full, -1, p2, float(alphas[i]), 0.0, -1)
    return me2


# ---------------------------------------------------------------------------
# Diagrams / metadata (self-generated via MadGraph's Python API, same
# mechanism generate_processes.py itself uses -- no external dataset needed)
# ---------------------------------------------------------------------------

def render_diagrams_and_write_metadata(process: dict, output_dir: str, model: str,
                                        mg_model, name_to_pdg: dict, name_to_mass: dict,
                                        num_events: int, alpha_s_fixed: float) -> None:
    """Diagram PNGs, edge lists, the downsized ("adaptive") PNGs and
    metadata.json of one process. diagram_generation.Amplitude (used by both
    render_diagrams and render_edgelists) is pure Python -- deterministic
    given (model, process string) alone, so this doesn't depend on the event
    sample. Only the PNG step needs external binaries: generate_processes.py
    calls "gs" and "convert" from PATH."""
    folder = process["folder"]
    diagrams_dir = os.path.join(output_dir, "diagrams")
    gp.clean_directory(diagrams_dir)
    n_diag, virtuals = gp.render_diagrams(process, mg_model, name_to_pdg, diagrams_dir)
    gp.render_edgelists(process, mg_model, name_to_pdg, diagrams_dir)

    from tools.downsize_diagrams import collect_tasks, process_task
    # collect_tasks reads <parton_dir>/processes/<folder>, which is output_dir:
    # _output_dir requires AMPLITUDE_OUTPUT_BASE to end in /processes
    tasks = collect_tasks(
        parton_dir=Path(output_dir).parent.parent,
        subdirs=["without_couplings"],
        output_suffix="adaptive",
        processes=[folder],
    )
    for task in tasks:
        process_task(task, crop_margin=16, fixed_budget=None)

    gp.write_metadata(process, num_events, output_dir, model=model,
                      virtuals=virtuals, name_to_mass=name_to_mass)
    meta_path = os.path.join(output_dir, "metadata.json")
    with open(meta_path) as f:
        metadata = json.load(f)
    metadata["alpha_s_fixed"] = alpha_s_fixed
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
        f.write("\n")


# ---------------------------------------------------------------------------
# Per-process orchestration
# ---------------------------------------------------------------------------

def process_one_amplitude(process: dict, proc_idx: int, total: int, model: str,
                           alpha_s_fixed: float, name_to_pdg: dict,
                           mg_model, name_to_mass: dict) -> None:
    folder = process["folder"]
    work_dir = os.path.join(gp.WORK_BASE, folder)
    sa_dir = os.path.join(gp.WORK_BASE, folder + "_sa")
    output_dir = _output_dir(folder)
    scripts_dir = os.path.join(gp.WORK_BASE, "_scripts")
    gp.ensure_directory(scripts_dir)
    log_path = os.path.join(scripts_dir, f"{folder}_amplitude.log")
    open(log_path, "w").close()

    gp.clean_directory(work_dir)
    gp.clean_directory(sa_dir)
    gp.ensure_directory(gp.WORK_BASE)
    gp.ensure_directory(output_dir)

    # MG5 writes byproducts into the current directory (PLY parser cache
    # "py.py", "nsqso_born.inc") from several call sites, not just event
    # generation. main() changes into WORK_BASE once at startup, so none of
    # this lands where the script was started (e.g. the repo directory).
    # Forked multiprocessing.Pool workers inherit that directory.
    # 1. Event generation -- identical cards/cuts to generate_processes.py.
    gp.print_step(proc_idx, total, folder, "Generating events ...")
    gp.run_madgraph(process, work_dir, proc_idx, total, model=model)

    # 2. Standalone matrix-element evaluator (separate MG5 output).
    gp.print_step(proc_idx, total, folder, "Building standalone matrix2py ...")
    build_standalone(process, sa_dir, model, log_path)
    sub_dir = build_matrix2py(sa_dir, log_path)

    # 3. Parse LHE: outgoing (matches metadata "outgoing" order), incoming
    #    (process-definition order), true per-event alpha_s.
    gp.print_step(proc_idx, total, folder, "Parsing LHE ...")
    lhe_path = os.path.join(work_dir, "Events", "run_01",
                            "unweighted_events.lhe.gz")
    pdg_incoming = [name_to_pdg[name] for name in process["incoming"]]
    incoming, outgoing, alphas_running = parse_lhe_full(
        lhe_path, pdg_incoming, process["pdg_ids_outgoing"])
    num_events = len(outgoing)
    momenta_full = np.concatenate([incoming, outgoing], axis=1)  # [N, n_part, 4]
    momenta_flat = momenta_full.reshape(num_events, -1)          # [N, 4*n_part]

    # 4. |M|^2 -- once at the fixed alpha_s, once at the true running alpha_s.
    gp.print_step(proc_idx, total, folder, "Computing amplitudes (fixed alpha_s) ...")
    pdgs_full = pdg_incoming + process["pdg_ids_outgoing"]
    param_card_sa = os.path.join(sa_dir, "Cards", "param_card.dat")
    alphas_const = np.full(num_events, alpha_s_fixed, dtype=np.float64)
    me2_const = compute_me2(sub_dir, param_card_sa, pdgs_full, momenta_full,
                            alphas_const)

    gp.print_step(proc_idx, total, folder, "Computing amplitudes (running alpha_s) ...")
    me2_running = compute_me2(sub_dir, param_card_sa, pdgs_full, momenta_full,
                              alphas_running)

    # 5. Save: (momenta(4*n_part), alpha_s, me2) per row.
    data_const_alpha = np.concatenate(
        [momenta_flat, alphas_const[:, None], me2_const[:, None]], axis=1)
    data_running_alpha = np.concatenate(
        [momenta_flat, alphas_running[:, None], me2_running[:, None]], axis=1)
    np.save(os.path.join(output_dir, "data_const_alpha.npy"), data_const_alpha)
    np.save(os.path.join(output_dir, "data_running_alpha.npy"), data_running_alpha)
    gp.print_step(proc_idx, total, folder, "Rendering diagrams + metadata ...")
    render_diagrams_and_write_metadata(process, output_dir, model, mg_model,
                                       name_to_pdg, name_to_mass,
                                       num_events, alpha_s_fixed)
    gp.print_step(proc_idx, total, folder,
                  f"Done. {num_events} events, "
                  f"me2_const range [{me2_const.min():.4g}, {me2_const.max():.4g}], "
                  f"me2_running range [{me2_running.min():.4g}, {me2_running.max():.4g}]\n")


# ---------------------------------------------------------------------------
# Parallel execution (as generate_processes.py's --workers): for use inside
# one SLURM array task on a compute node, not on a login node
# ---------------------------------------------------------------------------

_worker_name_to_pdg = None
_worker_mg_model = None
_worker_name_to_mass = None


def _worker_init(model_name: str) -> None:
    global _worker_name_to_pdg, _worker_mg_model, _worker_name_to_mass
    _worker_name_to_pdg = _load_name_to_pdg()
    _worker_mg_model = gp.import_ufo.import_model(model_name)
    _worker_name_to_mass = gp._build_name_to_mass(
        _worker_mg_model, gp.SHARED_PARAM_CARDS[model_name])


def _worker_func(args: tuple) -> tuple[str, bool, str]:
    process, proc_idx, total, model, alpha_s_fixed, do_cleanup = args
    folder = process.get("folder", f"index_{proc_idx}")
    try:
        process_one_amplitude(process, proc_idx, total, model, alpha_s_fixed,
                              _worker_name_to_pdg, _worker_mg_model,
                              _worker_name_to_mass)
        if do_cleanup:
            for d in (os.path.join(gp.WORK_BASE, folder),
                     os.path.join(gp.WORK_BASE, folder + "_sa")):
                if os.path.isdir(d):
                    shutil.rmtree(d, ignore_errors=True)
        return (folder, True, "")
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"\n[ERROR] Process '{folder}' failed: {exc}\n{tb}\n",
              file=sys.stderr, flush=True)
        return (folder, False, str(exc))


def _has_valid_output(folder: str) -> bool:
    out_dir = _output_dir(folder)
    const_path = os.path.join(out_dir, "data_const_alpha.npy")
    running_path = os.path.join(out_dir, "data_running_alpha.npy")
    if not (os.path.isfile(const_path) and os.path.isfile(running_path)):
        return False
    try:
        a = np.load(const_path, mmap_mode="r")
        b = np.load(running_path, mmap_mode="r")
        return a.ndim == 2 and a.shape[0] > 0 and a.shape == b.shape
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Amplitude-surrogate dataset generation (companion to "
                    "generate_processes.py)")
    parser.add_argument("--model", default=gp.DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of parallel workers within this task "
                             "(default: 1 = sequential). Use only inside a "
                             "SLURM job on a compute node -- not on login.")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--cleanup", action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument("--catalog-index", type=int, default=None,
                        help="Run only the catalog entry at this 0-based "
                             "index (used by Slurm array tasks).")
    parser.add_argument("--folder", default=None)
    parser.add_argument("--alpha-s", type=float, default=ALPHA_S_FIXED_DEFAULT,
                        help=f"Fixed alpha_s for data_const_alpha.npy "
                             f"(default: {ALPHA_S_FIXED_DEFAULT})")
    args = parser.parse_args()
    _output_dir("")                   # stops before any work unless AMPLITUDE_OUTPUT_BASE is set and ends in /processes
    model = args.model
    n_workers = max(1, args.workers)

    # MadGraph's PLY-based UFO model parser (import_ufo.import_model, used for
    # diagram rendering) caches its grammar tables ("py.py") in the current
    # directory, and other MG5 call sites write files there too. The script
    # therefore runs in WORK_BASE for its whole lifetime (simpler than finding
    # every such call site), so nothing lands where it was started (e.g. the
    # repo directory).
    gp.ensure_directory(gp.WORK_BASE)
    os.chdir(gp.WORK_BASE)

    catalog_path = gp.CATALOG_PATHS[model]
    with open(catalog_path) as f:
        catalog = json.load(f)
    total = len(catalog)

    print("=" * 70)
    print("  Amplitude Dataset Generation Pipeline")
    print(f"  Catalog  : {catalog_path}")
    print(f"  MG5      : {gp.MG5_BIN}")
    print(f"  Model    : {model}")
    print(f"  alpha_s  : {args.alpha_s} (fixed, data_const_alpha.npy)")
    print(f"  Diagrams : self-generated via MadGraph (GS_BIN={getattr(gp, 'GS_BIN', 'gs')}, "
          f"CONVERT_BIN={getattr(gp, 'CONVERT_BIN', 'convert')})")
    print(f"  Output   : {AMPLITUDE_OUTPUT_BASE}/<folder>/")
    print(f"  Work     : {gp.WORK_BASE}/<folder>/")
    print(f"  Workers  : {n_workers}")
    print("=" * 70, "\n")

    if not os.path.isfile(gp.MG5_BIN):
        print(f"[ERROR] MadGraph binary not found at {gp.MG5_BIN}", file=sys.stderr)
        sys.exit(1)

    if args.catalog_index is not None and args.folder is not None:
        print("[ERROR] --catalog-index and --folder are mutually exclusive.",
              file=sys.stderr)
        sys.exit(1)
    if args.catalog_index is not None:
        if not (0 <= args.catalog_index < total):
            print(f"[ERROR] --catalog-index {args.catalog_index} out of range "
                  f"[0, {total}).", file=sys.stderr)
            sys.exit(1)
        catalog = [catalog[args.catalog_index]]
        idx_offset = args.catalog_index
    elif args.folder is not None:
        matches = [(i, p) for i, p in enumerate(catalog) if p.get("folder") == args.folder]
        if not matches:
            print(f"[ERROR] --folder '{args.folder}' not in catalog.", file=sys.stderr)
            sys.exit(1)
        idx_offset, only_proc = matches[0]
        catalog = [only_proc]
    else:
        idx_offset = 0

    if args.skip_existing:
        work_items, skipped = [], 0
        for local_idx, process in enumerate(catalog):
            folder = process.get("folder", f"index_{idx_offset + local_idx}")
            if _has_valid_output(folder):
                skipped += 1
            else:
                work_items.append((idx_offset + local_idx, process))
        print(f"--skip-existing: {skipped} already complete, "
              f"{len(work_items)} remaining.\n")
    else:
        work_items = [(idx_offset + i, p) for i, p in enumerate(catalog)]

    if not work_items:
        print("Nothing to do -- all processes already have valid output.")
        return

    name_to_pdg = _load_name_to_pdg()
    t_start = time.time()
    failed = []

    if n_workers == 1:
        print(f"Loading MadGraph model '{model}' for diagram rendering ...")
        mg_model = gp.import_ufo.import_model(model)
        name_to_mass = gp._build_name_to_mass(mg_model, gp.SHARED_PARAM_CARDS[model])
        for idx, process in work_items:
            try:
                process_one_amplitude(process, idx, total, model, args.alpha_s,
                                      name_to_pdg, mg_model, name_to_mass)
                if args.cleanup:
                    folder = process.get("folder", f"index_{idx}")
                    for d in (os.path.join(gp.WORK_BASE, folder),
                             os.path.join(gp.WORK_BASE, folder + "_sa")):
                        if os.path.isdir(d):
                            shutil.rmtree(d, ignore_errors=True)
            except Exception as exc:
                folder = process.get("folder", f"index_{idx}")
                print(f"\n[ERROR] Process '{folder}' failed: {exc}\n", file=sys.stderr)
                failed.append(folder)
                continue
    else:
        pool_args = [
            (process, idx, total, model, args.alpha_s, args.cleanup)
            for idx, process in work_items
        ]
        completed, n_failed = 0, 0
        n_to_run = len(pool_args)
        with multiprocessing.Pool(processes=n_workers, initializer=_worker_init,
                                  initargs=(model,)) as pool:
            for folder, success, error_msg in pool.imap_unordered(_worker_func, pool_args):
                if success:
                    completed += 1
                else:
                    n_failed += 1
                    failed.append(folder)
                remaining = n_to_run - completed - n_failed
                print(f"[{gp.timestamp()}] [PROGRESS] completed={completed}  "
                      f"failed={n_failed}  remaining={remaining}  "
                      f"(of {n_to_run} to run, {total} total)", flush=True)

    elapsed = time.time() - t_start
    n_succeeded = len(work_items) - len(failed)
    print("\n" + "=" * 70)
    print(f"  Completed in {int(elapsed // 60)}m {int(elapsed % 60)}s")
    print(f"  Succeeded: {n_succeeded}/{len(work_items)} run this session")
    if failed:
        print(f"  Failed ({len(failed)}):")
        for f_name in failed:
            print(f"    - {f_name}")
    print("=" * 70)

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
