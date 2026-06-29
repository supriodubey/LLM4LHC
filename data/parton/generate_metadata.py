#!/usr/bin/env python3
"""
generate_metadata.py
====================
Regenerate the global metadata files by scanning all per-process
``metadata.json`` files under ``processes/``.

Produces two files in ``metadata/``:

  - **particles.json** — vocabulary of every particle that appears in at
    least one process, with compact 0-based IDs in physics-based order.
  - **processes.json** — index of every process folder with compact
    0-based IDs.

Usage:
    python3 data/parton/generate_metadata.py
"""

import glob
import json
import os
import sys

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROCESSES_DIR = os.path.join(BASE_DIR, "processes")
METADATA_DIR = os.path.join(BASE_DIR, "metadata")

# ---------------------------------------------------------------------------
# Physics-based particle ordering (full SM set)
# ---------------------------------------------------------------------------
# The canonical order is:
#   quarks -> antiquarks -> leptons -> antileptons ->
#   neutrinos -> antineutrinos -> gauge bosons -> Higgs
#
# Only particles that actually appear in the scanned processes are included
# in the output, but the full list is kept here so that new particles are
# slotted into the correct position if new processes are added later.
PARTICLE_ORDER = [
    # Quarks
    "u", "d", "s", "c", "b", "t",
    # Antiquarks
    "u~", "d~", "s~", "c~", "b~", "t~",
    # Leptons
    "e-", "mu-", "ta-",
    # Antileptons
    "e+", "mu+", "ta+",
    # Neutrinos
    "ve", "vm", "vt",
    # Antineutrinos
    "ve~", "vm~", "vt~",
    # Gauge bosons
    "g", "a", "z", "w+", "w-",
    # Higgs
    "h",
]

# ---------------------------------------------------------------------------
# PDG IDs
# ---------------------------------------------------------------------------
PARTICLE_PDG_IDS = {
    "u": 2, "d": 1, "s": 3, "c": 4, "b": 5, "t": 6,
    "u~": -2, "d~": -1, "s~": -3, "c~": -4, "b~": -5, "t~": -6,
    "e-": 11, "mu-": 13, "ta-": 15,
    "e+": -11, "mu+": -13, "ta+": -15,
    "ve": 12, "vm": 14, "vt": 16,
    "ve~": -12, "vm~": -14, "vt~": -16,
    "g": 21, "a": 22, "z": 23, "w+": 24, "w-": -24,
    "h": 25,
}

# ---------------------------------------------------------------------------
# Particle masses (GeV) are NOT hard-coded here. They are read from the
# per-process metadata.json files, where generate_processes.py writes them
# using the MG5 model + param_card after the restriction (restrict_default.dat)
# has been applied. Using a static PDG table would silently mis-label species
# that the restriction zeroes out (c, e, mu under the default sm restriction).
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Antiparticle flag
# ---------------------------------------------------------------------------
# Antiparticles: all ~-suffixed names, e+, mu+, ta+, and w-.
ANTIPARTICLES = {
    "u~", "d~", "s~", "c~", "b~", "t~",
    "e+", "mu+", "ta+",
    "ve~", "vm~", "vt~",
    "w-",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_process_metadata(path: str) -> dict:
    """Load a single process metadata.json file."""
    with open(path) as f:
        return json.load(f)


def ensure_directory(path: str) -> None:
    """Create a directory (and parents) if it does not exist."""
    os.makedirs(path, exist_ok=True)


# ---------------------------------------------------------------------------
# Step 1 — Scan process directories and collect particle names
# ---------------------------------------------------------------------------

def scan_processes() -> tuple[list[dict], set[str], dict[str, float]]:
    """
    Scan all ``processes/*/metadata.json`` files.

    Returns
    -------
    process_metas : list[dict]
        List of dicts with keys ``"folder"`` (str) and ``"meta"`` (dict),
        sorted alphabetically by folder name.
    all_particles : set[str]
        Every unique particle name found across incoming, outgoing, and
        intermediates fields.
    masses : dict[str, float]
        Mass (GeV) per outgoing-particle name, taken from the per-process
        ``outgoing_masses_gev`` field. Only covers species that appear as
        outgoing in at least one process; others default to 0 via
        ``build_particle_vocab``.
    """
    pattern = os.path.join(PROCESSES_DIR, "*", "metadata.json")
    meta_paths = sorted(glob.glob(pattern))

    if not meta_paths:
        print("[ERROR] No metadata.json files found under "
              f"{PROCESSES_DIR}/*/", file=sys.stderr)
        sys.exit(1)

    process_metas = []
    all_particles: set[str] = set()
    masses: dict[str, float] = {}

    for mp in meta_paths:
        folder = os.path.basename(os.path.dirname(mp))
        meta = load_process_metadata(mp)
        process_metas.append({"folder": folder, "meta": meta})

        for field in ("incoming", "outgoing", "intermediates"):
            for name in meta.get(field, []):
                all_particles.add(name)

        # Collect per-name masses from outgoing_masses_gev. The list is
        # aligned 1:1 with meta["outgoing"]. Cross-check consistency across
        # processes: the same name must carry the same mass everywhere.
        out = meta.get("outgoing", [])
        m_list = meta.get("outgoing_masses_gev", [])
        if len(out) == len(m_list):
            for name, m in zip(out, m_list):
                if name in masses and masses[name] != m:
                    raise ValueError(
                        f"Inconsistent mass for '{name}': "
                        f"{masses[name]} vs {m} in {folder}/metadata.json"
                    )
                masses[name] = m

    # Sort alphabetically by folder name
    process_metas.sort(key=lambda x: x["folder"])

    return process_metas, all_particles, masses


# ---------------------------------------------------------------------------
# Step 2 — Build particle vocabulary
# ---------------------------------------------------------------------------

def build_particle_vocab(particle_names: set[str],
                          masses: dict[str, float]
                          ) -> tuple[list[dict], dict[str, int]]:
    """
    Build the particle vocabulary in physics-based order.

    ``masses`` is the ``{name -> mass_gev}`` table collected from the
    per-process ``outgoing_masses_gev`` fields (see ``scan_processes``).
    Particles that never appear as outgoing (e.g. gluons/photons that are
    only initial or intermediate here) fall back to 0 GeV, which is the
    correct value for every such species in the SM vocabulary.

    Returns
    -------
    particles : list[dict]
        List of particle entries with id, name, pdg_id, mass_gev,
        is_antiparticle.
    name_to_id : dict[str, int]
        Mapping from particle name to its compact 0-based ID.
    """
    # Filter PARTICLE_ORDER to only include particles that actually appear
    ordered = [p for p in PARTICLE_ORDER if p in particle_names]

    # Safety check: every scanned particle should be in PARTICLE_ORDER
    unknown = particle_names - set(PARTICLE_ORDER)
    if unknown:
        ordered.extend(sorted(unknown))

    # Verify all particles have a PDG ID mapping
    missing_pdg = [p for p in ordered if p not in PARTICLE_PDG_IDS]
    if missing_pdg:
        raise ValueError(
            f"Unknown particle(s) found in process metadata — "
            f"missing from PARTICLE_PDG_IDS: {missing_pdg}. "
            f"Please add them to the mappings in generate_metadata.py."
        )

    particles = []
    name_to_id = {}

    for idx, name in enumerate(ordered):
        entry = {
            "id": idx,
            "name": name,
            "pdg_id": PARTICLE_PDG_IDS[name],
            "mass_gev": masses.get(name, 0.0),
            "is_antiparticle": name in ANTIPARTICLES,
        }
        particles.append(entry)
        name_to_id[name] = idx

    return particles, name_to_id


# ---------------------------------------------------------------------------
# Step 3 — Build process index
# ---------------------------------------------------------------------------

def build_process_index(process_metas: list[dict]) -> list[dict]:
    """
    Build the process index mapping compact 0-based IDs to folder names.

    Returns
    -------
    processes : list[dict]
        List of process entries with id and folder.
    """
    processes = []

    for idx, entry in enumerate(process_metas):
        proc = {
            "id": idx,
            "folder": entry["folder"],
        }
        processes.append(proc)

    return processes


# ---------------------------------------------------------------------------
# Step 4 — Write output files
# ---------------------------------------------------------------------------

def write_json(data: dict, path: str) -> None:
    """Write a dict as JSON with 2-space indent and a trailing newline."""
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # 1. Scan
    process_metas, all_particles, masses = scan_processes()

    # 2. Build particle vocabulary
    particles, name_to_id = build_particle_vocab(all_particles, masses)

    # 3. Build process index
    processes = build_process_index(process_metas)

    # 4. Write output
    ensure_directory(METADATA_DIR)

    particles_out = {
        "num_particles": len(particles),
        "particles": particles,
    }
    write_json(particles_out, os.path.join(METADATA_DIR, "particles.json"))

    processes_out = {
        "num_processes": len(processes),
        "processes": processes,
    }
    write_json(processes_out, os.path.join(METADATA_DIR, "processes.json"))

    # 5. Summary
    print(f"Wrote {len(particles)} particles and {len(processes)} processes "
          f"to {METADATA_DIR}/")


if __name__ == "__main__":
    main()
