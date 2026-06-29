#!/usr/bin/env python3
"""
generate_processes.py
=====================
Regenerate parton-level event data for every process listed in the
catalog file corresponding to the chosen model (--model flag).

For each process the script:
  1. Runs MadGraph to generate LHE events (shower/detector/madspin OFF).
  2. Parses the LHE file and saves outgoing 4-momenta as momenta.npy.
  3. Renders individual Feynman diagrams using MadGraph's Python API.
  3b. Generates edge-list text files for each Feynman diagram.
  4. Writes a metadata.json file.

Usage:
    # MadGraph location is read from $MG5_DIR (default /opt/MG5_aMC); the scratch
    # working dir from $MG5_WORK_BASE (default /tmp/mg5_runs).
    python3 data/parton/generate_processes.py
"""

import argparse
import json
import gzip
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

# ---------------------------------------------------------------------------
# MadGraph Python API (for Feynman diagram rendering)
# ---------------------------------------------------------------------------
MG5_DIR = os.environ.get("MG5_DIR", "/opt/MG5_aMC")
sys.path.insert(0, MG5_DIR)

import logging as _logging
_logging.getLogger('madgraph').setLevel(_logging.WARNING)
_logging.getLogger('models').setLevel(_logging.WARNING)

import madgraph.core.base_objects as base_objects
import madgraph.core.diagram_generation as diagram_generation
import madgraph.iolibs.drawing_eps as drawing_eps
import models.import_ufo as import_ufo

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Make the co-located ``tools/`` package importable regardless of the
# caller's working directory (Feynman_to_edgelist, downsize_diagrams).
sys.path.insert(0, BASE_DIR)

MG5_BIN = os.environ.get("MG5_BIN", os.path.join(MG5_DIR, "bin", "mg5_aMC"))
CATALOG_PATHS = {
    "sm": os.path.join(BASE_DIR, "process_catalog_sm.json"),
}
SHARED_PARAM_CARDS = {
    "sm": os.path.join(BASE_DIR, "param_card_sm.dat"),
}
SHARED_RUN_CARD = os.path.join(BASE_DIR, "run_card.dat")
WORK_BASE = os.environ.get("MG5_WORK_BASE", "/tmp/mg5_runs")
OUTPUT_BASE = os.path.join(BASE_DIR, "processes")
DEFAULT_MODEL = "sm"

# ---------------------------------------------------------------------------
# Post-restriction masses: derived from the MG5 model + param_card at runtime.
# Do NOT use a static PDG table: the default `sm` restriction
# (restrict_default.dat) zeros the c, e, mu masses (consistent with zero
# Yukawa), so PDG values would mis-label the actually-generated spectrum.
# ---------------------------------------------------------------------------

def _build_name_to_mass(model, param_card_path: str) -> dict:
    """Return {particle_name -> mass_gev} consistent with the generated events.

    Reads the symbolic mass parameter per particle from the MG5 model: when
    it is 'ZERO' (after the restriction), the mass is 0; otherwise the
    numerical value is taken from the MASS block of ``param_card_path``.
    Both particle and antiparticle names are included.
    """
    import models.check_param_card as check_param_card
    param_card = check_param_card.ParamCard(param_card_path)
    mass_by_pdg = {int(p.lhacode[0]): float(p.value)
                   for p in param_card['mass']}
    name_to_mass: dict = {}
    for part in model.get('particles'):
        pdg = part.get('pdg_code')
        m_name = part.get('mass')
        m_val = 0.0 if m_name.upper() == 'ZERO' else mass_by_pdg.get(pdg, 0.0)
        name_to_mass[part.get('name')] = m_val
        if not part.get('self_antipart'):
            name_to_mass[part.get('antiname')] = m_val
    return name_to_mass

# ---------------------------------------------------------------------------
# Single-diagram EPS drawer (fixes for standalone rendering)
# ---------------------------------------------------------------------------

class _SingleEpsDiagramDrawer(drawing_eps.EpsDiagramDrawer):
    """EpsDiagramDrawer with fixes for single-diagram rendering:
    1. BoundingBox sized to encompass the full drawing area.
    2. Font initialisation (omitted by EpsDiagramDrawer, unlike Multi).
    3. Optional suppression of coupling-order labels.
    """
    width = 500
    height = 800

    def __init__(self, diagram, filename, model, amplitude,
                 show_couplings=True, number=0):
        super().__init__(diagram=diagram, filename=filename,
                         model=model, amplitude=amplitude)
        self._show_couplings = show_couplings
        self._number = number

    def draw(self, opt=None):
        self.convert_diagram(amplitude=self.amplitude, opt=opt)
        self.initialize()
        self.draw_diagram(self.diagram, number=self._number)
        self.conclude()

    def initialize(self):
        super().initialize()
        self.file.writelines('/Helvetica findfont 12 scalefont setfont\n')

    def put_diagram_number(self, number=0):
        """Write coupling orders only (no 'diagram N' label)."""
        if self._show_couplings:
            mystr = " (%s)" % ", ".join(
                "%s=%d" % (key, self.diagram.diagram['orders'][key])
                for key in sorted(self.diagram.diagram['orders'].keys())
                if key != 'WEIGHTED'
            )
            x, y = self.rescale(0.2, -0.17)
            self.text += ' %s  %s moveto \n' % (x, y)
            self.text += '%s   show\n' % mystr


def _build_name_to_pdg(model) -> dict:
    """Build a mapping from MG5 particle name strings to PDG IDs."""
    name_to_pdg = {}
    for part in model.get('particles'):
        name_to_pdg[part.get('name')] = part.get('pdg_code')
        if not part.get('self_antipart'):
            name_to_pdg[part.get('antiname')] = -part.get('pdg_code')
    return name_to_pdg


def _build_pdg_to_name(model) -> dict:
    """Build a mapping from PDG IDs to MG5 particle name strings."""
    pdg_to_name = {}
    for part in model.get('particles'):
        pdg_to_name[part.get('pdg_code')] = part.get('name')
        if not part.get('self_antipart'):
            pdg_to_name[-part.get('pdg_code')] = part.get('antiname')
    return pdg_to_name


def extract_virtuals(amplitude, ninitial: int, noutgoing: int) -> list[list[int]]:
    """
    Extract unique s-channel resonance topologies from all diagrams.

    For each s-channel propagator, determines which outgoing particle
    momenta (0-based indices) must be summed to reconstruct the virtual
    particle's 4-momentum.

    Returns a sorted list of sorted index lists, deduplicated across
    all diagrams.
    """
    diagrams = amplitude.get('diagrams')
    if not diagrams:
        return []

    all_outgoing = set(range(noutgoing))
    seen = set()

    for diagram in diagrams:
        vertices = diagram.get('vertices')
        leg_to_externals = {}  # leg number -> set of external leg numbers

        for vi, vertex in enumerate(vertices):
            if vi == len(vertices) - 1:
                break  # final vertex has no propagator

            legs = vertex.get('legs')
            input_legs = legs[:-1]
            output_leg = legs[-1]

            # Initialise external legs (those not produced by prior vertices)
            for leg in input_legs:
                num = leg.get('number')
                if num not in leg_to_externals:
                    leg_to_externals[num] = {num}

            # Output leg carries the union of all input externals
            out_num = output_leg.get('number')
            external_set = set()
            for leg in input_legs:
                external_set |= leg_to_externals[leg.get('number')]
            leg_to_externals[out_num] = external_set

            # Only process s-channel (timelike) propagators
            if output_leg.get('state') != True:
                continue

            # Determine outgoing indices on the "decay side"
            outgoing_in_set = {
                n - ninitial - 1 for n in external_set if n > ninitial
            }
            initial_in_set = any(n <= ninitial for n in external_set)

            if initial_in_set:
                # Initial legs present → decay products are the complement
                decay_indices = tuple(sorted(all_outgoing - outgoing_in_set))
            else:
                # Pure outgoing → these are the decay products
                decay_indices = tuple(sorted(outgoing_in_set))

            if decay_indices and decay_indices not in seen:
                seen.add(decay_indices)

    return sorted(list(idx) for idx in seen)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def timestamp() -> str:
    """Return a short timestamp string for log messages."""
    return time.strftime("%H:%M:%S")


def print_step(proc_idx: int, total: int, folder: str, msg: str) -> None:
    """Print a formatted progress message."""
    print(f"[{timestamp()}] [{proc_idx + 1}/{total}] {folder}: {msg}",
          flush=True)


def clean_directory(path: str) -> None:
    """Remove a directory tree if it exists."""
    if os.path.exists(path):
        shutil.rmtree(path)


def ensure_directory(path: str) -> None:
    """Create a directory (and parents) if it does not exist."""
    os.makedirs(path, exist_ok=True)


# ---------------------------------------------------------------------------
# Step 1 — MadGraph event generation
# ---------------------------------------------------------------------------

def run_madgraph(process: dict, work_dir: str, proc_idx: int, total: int,
                  model: str = DEFAULT_MODEL) -> str:
    """
    Run MadGraph for a single process.

    The generation is split into two MG5 invocations:
      (a) output  — generates code and creates the Cards directory
      (b) launch  — runs event generation with our shared cards

    Between the two we copy the shared param_card and run_card into the
    process Cards/ directory so that the launch picks them up.

    Returns the path to the process work directory (work_dir).
    """
    folder = process["folder"]
    mg_proc = process["madgraph_process"]

    # Command scripts are written to WORK_BASE (the parent of work_dir),
    # because work_dir itself does not exist yet — MG5 `output` creates it.
    scripts_dir = os.path.join(WORK_BASE, "_scripts")
    ensure_directory(scripts_dir)

    # -- (a) Generate process code ----------------------------------------
    print_step(proc_idx, total, folder, "Generating process code ...")

    output_script = os.path.join(scripts_dir, f"{folder}_output.cmd")
    with open(output_script, "w") as f:
        f.write(textwrap.dedent(f"""\
            import model {model}
            generate {mg_proc}
            output {work_dir}
        """))

    result = subprocess.run(
        [MG5_BIN, output_script],
        capture_output=True, text=True, timeout=600,
    )
    if result.returncode != 0:
        print(f"  [ERROR] MG5 output failed for {folder}:", file=sys.stderr)
        print(result.stdout[-2000:] if result.stdout else "", file=sys.stderr)
        print(result.stderr[-2000:] if result.stderr else "", file=sys.stderr)
        raise RuntimeError(f"MG5 output failed for {folder}")

    # -- Copy shared cards into the process Cards/ directory ---------------
    cards_dir = os.path.join(work_dir, "Cards")
    if not os.path.isdir(cards_dir):
        raise FileNotFoundError(f"Cards directory not found at {cards_dir}")

    param_card = SHARED_PARAM_CARDS[model]
    shutil.copy2(param_card, os.path.join(cards_dir, "param_card.dat"))
    shutil.copy2(SHARED_RUN_CARD, os.path.join(cards_dir, "run_card.dat"))
    print_step(proc_idx, total, folder, "Copied shared cards into Cards/")

    # -- (b) Launch event generation --------------------------------------
    print_step(proc_idx, total, folder, "Launching event generation ...")

    launch_script = os.path.join(scripts_dir, f"{folder}_launch.cmd")
    with open(launch_script, "w") as f:
        f.write(textwrap.dedent(f"""\
            launch {work_dir}
              shower=OFF
              detector=OFF
              madspin=OFF
              done
        """))

    result = subprocess.run(
        [MG5_BIN, launch_script],
        capture_output=True, text=True, timeout=14400,
    )
    if result.returncode != 0:
        print(f"  [ERROR] MG5 launch failed for {folder}:", file=sys.stderr)
        print(result.stdout[-2000:] if result.stdout else "", file=sys.stderr)
        print(result.stderr[-2000:] if result.stderr else "", file=sys.stderr)
        raise RuntimeError(f"MG5 launch failed for {folder}")

    # Verify that the LHE file was produced
    lhe_path = os.path.join(work_dir, "Events", "run_01",
                            "unweighted_events.lhe.gz")
    if not os.path.isfile(lhe_path):
        raise FileNotFoundError(
            f"LHE file not found at {lhe_path}. "
            "Check MG5 output for errors."
        )

    print_step(proc_idx, total, folder, "Event generation complete.")
    return work_dir


# ---------------------------------------------------------------------------
# Step 2 — Parse LHE and extract outgoing momenta
# ---------------------------------------------------------------------------

def parse_lhe_momenta(lhe_gz_path: str,
                      pdg_ids_outgoing: list[int]) -> np.ndarray:
    """
    Parse a gzipped LHE file and return outgoing 4-momenta.

    Parameters
    ----------
    lhe_gz_path : str
        Path to the gzipped LHE file.
    pdg_ids_outgoing : list[int]
        PDG IDs of outgoing particles in the desired column order.

    Returns
    -------
    np.ndarray
        Shape ``[num_events, num_outgoing, 4]`` with columns ``(E, px, py, pz)``
        in GeV.
    """
    n_out = len(pdg_ids_outgoing)
    events = []

    with gzip.open(lhe_gz_path, "rt") as f:
        in_event = False
        current_particles = []  # list of (pdg_id, E, px, py, pz) for ISTUP==1

        for line in f:
            stripped = line.strip()

            if "<event>" in stripped:
                in_event = True
                current_particles = []
                continue

            if "</event>" in stripped:
                in_event = False

                # Order particles according to pdg_ids_outgoing.
                # Build a mapping: for each target PDG id, pop the first
                # matching particle from the collected list (handles
                # duplicate PDG ids correctly).
                remaining = list(current_particles)  # copy
                ordered = []
                for target_pdg in pdg_ids_outgoing:
                    found = False
                    for i, (pid, E, px, py, pz) in enumerate(remaining):
                        if pid == target_pdg:
                            ordered.append([E, px, py, pz])
                            remaining.pop(i)
                            found = True
                            break
                    if not found:
                        raise ValueError(
                            f"Could not find outgoing particle with "
                            f"PDG ID {target_pdg} in event. "
                            f"Available: {[p[0] for p in current_particles]}"
                        )

                events.append(ordered)
                continue

            if in_event:
                # Skip XML-like lines and the event header line
                if stripped.startswith("<") or stripped.startswith("#"):
                    continue
                parts = stripped.split()
                if len(parts) < 10:
                    # Could be the event header (has ~6 fields)
                    continue

                pdg_id = int(parts[0])
                status = int(parts[1])

                if status == 1:  # final-state particle
                    px = float(parts[6])
                    py = float(parts[7])
                    pz = float(parts[8])
                    E = float(parts[9])
                    current_particles.append((pdg_id, E, px, py, pz))

    if not events:
        raise RuntimeError(f"No events found in {lhe_gz_path}")

    momenta = np.array(events, dtype=np.float64)
    assert momenta.shape == (len(events), n_out, 4), (
        f"Unexpected shape {momenta.shape}, expected "
        f"({len(events)}, {n_out}, 4)"
    )
    return momenta


# ---------------------------------------------------------------------------
# Step 3 — Render Feynman diagrams
# ---------------------------------------------------------------------------

def render_diagrams(process: dict, model, name_to_pdg: dict,
                    output_diagrams_dir: str) -> tuple[int, list[list[int]]]:
    """
    Render individual Feynman diagrams using MadGraph's Python API.

    Produces PNGs in two subdirectories:
      diagrams/with_couplings/    — PNGs with coupling order labels
      diagrams/without_couplings/ — PNGs without coupling order labels

    Returns ``(num_png_files, virtuals)`` where *virtuals* is a list of
    outgoing-index lists identifying s-channel resonances.
    """
    import tempfile

    # Build MG5 Leg objects from the catalog entry
    legs = base_objects.LegList()
    for name in process["incoming"]:
        pdg = name_to_pdg.get(name)
        if pdg is None:
            raise ValueError(f"Unknown incoming particle '{name}'")
        legs.append(base_objects.Leg({'id': pdg, 'state': False}))
    for pdg in process["pdg_ids_outgoing"]:
        legs.append(base_objects.Leg({'id': pdg, 'state': True}))

    # Generate amplitude (fast, ~1 s — no event generation)
    mg_process = base_objects.Process({'legs': legs, 'model': model})
    amplitude = diagram_generation.Amplitude(mg_process)
    diagrams = amplitude.get('diagrams')

    ninitial = len(process["incoming"])
    noutgoing = len(process["pdg_ids_outgoing"])
    virtuals = extract_virtuals(amplitude, ninitial, noutgoing)

    if not diagrams:
        return 0, virtuals

    count = 0
    for variant, show_couplings in [("with_couplings", True),
                                     ("without_couplings", False)]:
        variant_dir = os.path.join(output_diagrams_dir, variant)
        ensure_directory(variant_dir)

        for i, diag in enumerate(diagrams):
            png_file = os.path.join(variant_dir, f"diagram_{i + 1}.png")

            with tempfile.NamedTemporaryFile(
                suffix=".ps", delete=False
            ) as tmp:
                tmp_ps = tmp.name

            try:
                drawer = _SingleEpsDiagramDrawer(
                    diagram=diag, filename=tmp_ps,
                    model=model, amplitude=amplitude,
                    show_couplings=show_couplings, number=i,
                )
                drawer.draw()

                # PS -> PNG via Ghostscript (EPSCrop uses our BoundingBox)
                png_raw = tmp_ps + ".png"
                subprocess.run(
                    ["gs", "-dBATCH", "-dNOPAUSE", "-dQUIET",
                     "-sDEVICE=pnggray", "-r300",
                     "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4",
                     "-dEPSCrop",
                     f"-sOutputFile={png_raw}", tmp_ps],
                    capture_output=True, timeout=1800,
                )

                # Trim whitespace and add border
                subprocess.run(
                    ["convert", png_raw,
                     "-trim", "+repage",
                     "-bordercolor", "white", "-border", "30",
                     png_file],
                    capture_output=True, timeout=1800,
                )

                if os.path.isfile(png_file):
                    count += 1
                if os.path.isfile(png_raw):
                    os.remove(png_raw)
            finally:
                if os.path.isfile(tmp_ps):
                    os.remove(tmp_ps)

    return count, virtuals


# ---------------------------------------------------------------------------
# Step 3b — Render Feynman diagram edge-list strings
# ---------------------------------------------------------------------------

def render_edgelists(process: dict, model, name_to_pdg: dict,
                     output_diagrams_dir: str) -> int:
    """
    Generate edge-list text files for each Feynman diagram.

    Produces one text file per diagram in ``diagrams/edgelists/``,
    named ``diagram_1.txt``, ``diagram_2.txt``, etc., matching the
    corresponding PNG images.

    Particle names use MadGraph process-string conventions (e.g. ``a``
    for photon, ``mu-`` for muon) and leg numbers match the particle
    ordering in the process definition (incoming first, then outgoing).

    Returns the number of files written.
    """
    from tools.Feynman_to_edgelist.edgelist import diagram_to_edgelist, edgelist_to_string

    # Build MG5 Leg objects (same ordering as render_diagrams)
    legs = base_objects.LegList()
    for name in process["incoming"]:
        pdg = name_to_pdg.get(name)
        if pdg is None:
            raise ValueError(f"Unknown incoming particle '{name}'")
        legs.append(base_objects.Leg({'id': pdg, 'state': False}))
    for pdg in process["pdg_ids_outgoing"]:
        legs.append(base_objects.Leg({'id': pdg, 'state': True}))

    mg_process = base_objects.Process({'legs': legs, 'model': model})
    amplitude = diagram_generation.Amplitude(mg_process)
    diagrams = amplitude.get('diagrams')

    if not diagrams:
        return 0

    ninitial = len(process["incoming"])
    edgelists_dir = os.path.join(output_diagrams_dir, "edgelists")
    ensure_directory(edgelists_dir)

    # Remove any stale edgelist files from previous runs
    for old_file in os.listdir(edgelists_dir):
        if old_file.startswith("diagram_") and old_file.endswith(".txt"):
            os.remove(os.path.join(edgelists_dir, old_file))

    for i, diag in enumerate(diagrams):
        edges = diagram_to_edgelist(diag, model, ninitial)
        string = edgelist_to_string(edges)
        txt_file = os.path.join(edgelists_dir, f"diagram_{i + 1}.txt")
        with open(txt_file, "w") as f:
            f.write(string + "\n")

    return len(diagrams)


# ---------------------------------------------------------------------------
# Step 4 — Write metadata
# ---------------------------------------------------------------------------

def parse_intermediates(proc_str: str) -> list[str]:
    """
    Extract intermediate particles from a proc_str like ``"g g > [g, t] > t t~"``.

    Returns a list of particle names (e.g. ``["g", "t"]``), excluding the
    contact-interaction marker ``"-"``.  Returns an empty list when no
    brackets are present.
    """
    import re
    m = re.search(r"\[([^\]]+)\]", proc_str)
    if m is None:
        return []
    return [p.strip() for p in m.group(1).split(",")
            if p.strip() and p.strip() != "-"]


def write_metadata(process: dict, num_events: int, output_dir: str,
                    model: str = DEFAULT_MODEL,
                    virtuals: list[list[int]] | None = None,
                    name_to_mass: dict | None = None) -> None:
    """Write metadata.json for a process.

    ``name_to_mass`` must be the model-derived mass table (see
    ``_build_name_to_mass``): using PDG values would silently mis-label
    species that the model's restriction zeroes out (c, e, mu in sm).
    """
    if name_to_mass is None:
        raise ValueError("write_metadata requires a name_to_mass table "
                         "derived from the MG5 model (see _build_name_to_mass)")
    metadata = {
        "madgraph_process": process["madgraph_process"],
        "model": model,
        "incoming": process["incoming"],
        "outgoing": process["outgoing"],
        "outgoing_masses_gev": [name_to_mass[p] for p in process["outgoing"]],
        "intermediates": parse_intermediates(process["proc_str"]),
        "virtuals": virtuals if virtuals is not None else [],
        "num_events": num_events,
        "proc_str": process["proc_str"],
    }
    meta_path = os.path.join(output_dir, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
        f.write("\n")


# ---------------------------------------------------------------------------
# Parallel execution support
# ---------------------------------------------------------------------------

# Per-worker globals (set by _worker_init)
_worker_mg_model = None
_worker_name_to_pdg = None
_worker_name_to_mass = None


def _worker_init(model_name: str) -> None:
    """Pool initializer: load the MG5 model once per worker process."""
    global _worker_mg_model, _worker_name_to_pdg, _worker_name_to_mass
    _worker_mg_model = import_ufo.import_model(model_name)
    _worker_name_to_pdg = _build_name_to_pdg(_worker_mg_model)
    _worker_name_to_mass = _build_name_to_mass(
        _worker_mg_model, SHARED_PARAM_CARDS[model_name])


def _worker_func(args: tuple) -> tuple[str, bool, str]:
    """
    Worker function for multiprocessing.Pool.imap_unordered.

    Parameters
    ----------
    args : tuple
        (process_dict, proc_idx, total, model_name, do_cleanup)

    Returns
    -------
    (folder, success, error_msg)
    """
    process, proc_idx, total, model_name, do_cleanup = args
    folder = process.get("folder", f"index_{proc_idx}")
    try:
        process_one(process, proc_idx, total, model_name=model_name,
                    mg_model=_worker_mg_model,
                    name_to_pdg=_worker_name_to_pdg,
                    name_to_mass=_worker_name_to_mass)
        # Cleanup workspace directory if requested
        if do_cleanup:
            work_dir = os.path.join(WORK_BASE, folder)
            if os.path.isdir(work_dir):
                shutil.rmtree(work_dir, ignore_errors=True)
                print_step(proc_idx, total, folder,
                           "Cleaned up workspace directory.")
        return (folder, True, "")
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"\n[ERROR] Process '{folder}' failed: {exc}\n",
              file=sys.stderr, flush=True)
        return (folder, False, str(exc))


def _has_valid_output(folder: str) -> bool:
    """Check whether a process folder already has a valid momenta.npy file."""
    momenta_path = os.path.join(OUTPUT_BASE, folder, "momenta.npy")
    if not os.path.isfile(momenta_path):
        return False
    try:
        arr = np.load(momenta_path, mmap_mode='r')
        # Must be 3-D: (events, particles, 4)
        return arr.ndim == 3 and arr.shape[2] == 4 and arr.shape[0] > 0
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def process_one(process: dict, proc_idx: int, total: int,
                 model_name: str = DEFAULT_MODEL,
                 mg_model=None, name_to_pdg: dict = None,
                 name_to_mass: dict = None) -> None:
    """Run the full pipeline for a single process entry."""
    folder = process["folder"]
    work_dir = os.path.join(WORK_BASE, folder)
    output_dir = os.path.join(OUTPUT_BASE, folder)

    # Clean up any previous work directory
    print_step(proc_idx, total, folder, "Cleaning workspace ...")
    clean_directory(work_dir)
    ensure_directory(WORK_BASE)

    # Ensure the output directory exists
    ensure_directory(output_dir)

    # 1. Run MadGraph
    run_madgraph(process, work_dir, proc_idx, total, model=model_name)

    # 2. Extract momenta
    print_step(proc_idx, total, folder, "Extracting momenta from LHE ...")
    lhe_path = os.path.join(work_dir, "Events", "run_01",
                            "unweighted_events.lhe.gz")
    momenta = parse_lhe_momenta(lhe_path, process["pdg_ids_outgoing"])
    momenta_path = os.path.join(output_dir, "momenta.npy")
    np.save(momenta_path, momenta)
    num_events = momenta.shape[0]
    print_step(proc_idx, total, folder,
               f"Saved momenta.npy — shape {momenta.shape}")

    # 3. Render Feynman diagrams
    print_step(proc_idx, total, folder, "Rendering Feynman diagrams ...")
    diagrams_dir = os.path.join(output_dir, "diagrams")
    clean_directory(diagrams_dir)
    n_diag, virtuals = render_diagrams(process, mg_model, name_to_pdg,
                                       diagrams_dir)
    print_step(proc_idx, total, folder,
               f"Rendered {n_diag} diagram file(s)")

    # 3b. Generate edge-list strings
    print_step(proc_idx, total, folder, "Generating diagram edge-lists ...")
    n_edgelists = render_edgelists(process, mg_model, name_to_pdg,
                                   diagrams_dir)
    print_step(proc_idx, total, folder,
               f"Generated {n_edgelists} edge-list file(s)")

    # 3c. Produce complexity-aware downsized copies of the diagrams for
    #     vision-language model conditioning (cropped + resized to a
    #     token-budget grid). Writes a sibling folder per source subdir,
    #     e.g. diagrams/without_couplings_adaptive/. Uses the defaults
    #     from tools/downsize_diagrams.py (subdirs=["without_couplings"],
    #     output_suffix="adaptive"). Scoped to this process only.
    from tools.downsize_diagrams import collect_tasks, process_task
    print_step(proc_idx, total, folder, "Downsizing diagrams for VLM ...")
    tasks = collect_tasks(
        parton_dir=Path(BASE_DIR),
        subdirs=["without_couplings"],
        output_suffix="adaptive",
        processes=[folder],
    )
    for task in tasks:
        process_task(task, crop_margin=16, fixed_budget=None)
    print_step(proc_idx, total, folder,
               f"Downsized {len(tasks)} diagram file(s)")

    # 4. Write metadata
    write_metadata(process, num_events, output_dir, model=model_name,
                   virtuals=virtuals, name_to_mass=name_to_mass)
    print_step(proc_idx, total, folder, "Wrote metadata.json")

    print_step(proc_idx, total, folder, "Done.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="MadGraph process generation pipeline")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"MadGraph model to import (default: {DEFAULT_MODEL})")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of parallel workers (default: 1 = sequential)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip processes whose output already contains a "
                             "valid momenta.npy file")
    parser.add_argument("--cleanup", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Remove workspace directories after successful "
                             "completion (default: --cleanup)")
    parser.add_argument("--catalog-index", type=int, default=None,
                        help="Run only the catalog entry at this 0-based "
                             "index (used by Slurm array tasks).")
    parser.add_argument("--folder", default=None,
                        help="Run only the catalog entry whose 'folder' "
                             "field equals this value.")
    parser.add_argument("--skip-metadata-regen", action="store_true",
                        help="Skip regenerating the global metadata files "
                             "(particles.json/processes.json) at the end. "
                             "Use when many tasks run in parallel — run "
                             "generate_metadata.py once afterwards instead.")
    args = parser.parse_args()
    model = args.model
    n_workers = max(1, args.workers)

    # Resolve catalog path for the requested model
    if model not in CATALOG_PATHS:
        print(f"[ERROR] Unknown model '{model}'. "
              f"Available models: {', '.join(sorted(CATALOG_PATHS))}",
              file=sys.stderr)
        sys.exit(1)
    catalog_path = CATALOG_PATHS[model]

    print("=" * 70)
    print("  MadGraph Process Generation Pipeline")
    print(f"  Catalog : {catalog_path}")
    print(f"  MG5     : {MG5_BIN}")
    print(f"  Model   : {model}")
    print(f"  Param   : {SHARED_PARAM_CARDS[model]}")
    print(f"  Output  : {OUTPUT_BASE}/<folder>/")
    print(f"  Work    : {WORK_BASE}/<folder>/")
    print(f"  Workers : {n_workers}")
    print(f"  Skip    : {'yes' if args.skip_existing else 'no'}")
    print(f"  Cleanup : {'yes' if args.cleanup else 'no'}")
    print("=" * 70, "\n")

    # Load catalog
    with open(catalog_path) as f:
        catalog = json.load(f)

    total = len(catalog)
    print(f"Found {total} process(es) in catalog.\n")

    # Verify MadGraph binary exists
    if not os.path.isfile(MG5_BIN):
        print(f"[ERROR] MadGraph binary not found at {MG5_BIN}", file=sys.stderr)
        sys.exit(1)

    # Verify shared cards exist
    param_card = SHARED_PARAM_CARDS.get(model)
    if param_card is None:
        print(f"[ERROR] Unknown model '{model}'. Known models: {', '.join(SHARED_PARAM_CARDS)}", file=sys.stderr)
        sys.exit(1)
    for card in (param_card, SHARED_RUN_CARD):
        if not os.path.isfile(card):
            print(f"[ERROR] Card not found: {card}", file=sys.stderr)
            sys.exit(1)

    # Optional single-process filtering (used by Slurm array tasks).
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
        matches = [(i, p) for i, p in enumerate(catalog)
                   if p.get("folder") == args.folder]
        if not matches:
            print(f"[ERROR] --folder '{args.folder}' not in catalog.",
                  file=sys.stderr)
            sys.exit(1)
        idx_offset, only_proc = matches[0]
        catalog = [only_proc]
    else:
        idx_offset = 0

    # Filter out already-completed processes if --skip-existing
    if args.skip_existing:
        work_items = []
        skipped = 0
        for local_idx, process in enumerate(catalog):
            folder = process.get("folder", f"index_{idx_offset + local_idx}")
            if _has_valid_output(folder):
                skipped += 1
            else:
                work_items.append((idx_offset + local_idx, process))
        print(f"--skip-existing: {skipped} process(es) already complete, "
              f"{len(work_items)} remaining.\n")
    else:
        work_items = [(idx_offset + i, p) for i, p in enumerate(catalog)]

    if not work_items:
        print("Nothing to do — all processes already have valid output.")
        return

    t_start = time.time()
    failed = []

    # ---- Sequential path (--workers 1) ------------------------------------
    if n_workers == 1:
        # Load MadGraph model in the main process
        print(f"Loading MadGraph model '{model}' for diagram rendering ...")
        mg_model = import_ufo.import_model(model)
        name_to_pdg = _build_name_to_pdg(mg_model)
        name_to_mass = _build_name_to_mass(mg_model, SHARED_PARAM_CARDS[model])
        print(f"  Model loaded: {len(name_to_pdg)} particles mapped\n")

        for idx, process in work_items:
            try:
                process_one(process, idx, total, model_name=model,
                            mg_model=mg_model, name_to_pdg=name_to_pdg,
                            name_to_mass=name_to_mass)
                # Cleanup workspace directory if requested
                if args.cleanup:
                    folder = process.get("folder", f"index_{idx}")
                    work_dir = os.path.join(WORK_BASE, folder)
                    if os.path.isdir(work_dir):
                        shutil.rmtree(work_dir, ignore_errors=True)
                        print_step(idx, total, folder,
                                   "Cleaned up workspace directory.")
            except Exception as exc:
                folder = process.get("folder", f"index_{idx}")
                print(f"\n[ERROR] Process '{folder}' failed: {exc}\n",
                      file=sys.stderr)
                failed.append(folder)
                continue

    # ---- Parallel path (--workers > 1) ------------------------------------
    else:
        print(f"Loading MadGraph model '{model}' in {n_workers} worker "
              f"processes ...\n")

        # Prepare arguments for imap_unordered
        pool_args = [
            (process, idx, total, model, args.cleanup)
            for idx, process in work_items
        ]

        completed = 0
        n_failed = 0
        n_to_run = len(pool_args)

        with multiprocessing.Pool(
            processes=n_workers,
            initializer=_worker_init,
            initargs=(model,),
        ) as pool:
            for folder, success, error_msg in pool.imap_unordered(
                _worker_func, pool_args
            ):
                if success:
                    completed += 1
                else:
                    n_failed += 1
                    failed.append(folder)

                # Print summary every process completion
                remaining = n_to_run - completed - n_failed
                print(f"[{timestamp()}] [PROGRESS] "
                      f"completed={completed}  failed={n_failed}  "
                      f"remaining={remaining}  "
                      f"(of {n_to_run} to run, {total} total)",
                      flush=True)

    elapsed = time.time() - t_start
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)

    n_succeeded = len(work_items) - len(failed)

    print("\n" + "=" * 70)
    print(f"  Completed in {minutes}m {seconds}s")
    if args.skip_existing:
        print(f"  Skipped  : {total - len(work_items)} (already had valid output)")
    print(f"  Succeeded: {n_succeeded}/{len(work_items)} run this session")
    if failed:
        print(f"  Failed ({len(failed)}):")
        for f_name in failed:
            print(f"    - {f_name}")
    print("=" * 70)

    # 5. Regenerate global metadata (processes.json, particles.json)
    #    so that newly generated processes are always included.
    #    Skipped under --skip-metadata-regen: many parallel Slurm tasks
    #    would race on the same two files; run generate_metadata.py once
    #    after the array completes instead.
    if n_succeeded > 0 and not args.skip_metadata_regen:
        print("\nRegenerating global metadata ...")
        try:
            from generate_metadata import main as regenerate_metadata
            regenerate_metadata()
        except Exception as exc:
            print(f"[WARNING] Metadata regeneration failed: {exc}",
                  file=sys.stderr)

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
