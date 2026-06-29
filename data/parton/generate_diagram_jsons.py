"""Generate diagram.json files for every process in the parton dataset.

Walks ``process_catalog_sm.json``, runs MadGraph on each
``madgraph_process``, and writes:

* one self-contained per-process file at
  ``processes/<folder>/diagrams.json`` (loadable as
  ``DiagramSet.from_json(..., num_processes=1)`` for inspection or
  per-process tooling), and
* one aggregate at ``diagrams_sm.json`` at the dataset root, loadable
  as ``DiagramSet.from_json(..., num_processes=<catalog length>)`` and
  ready to be pointed at by ``model.diagram_token.diagrams_path`` in a
  run config. ``proc_id`` in the aggregate matches the catalog row
  index.

Schema v4: edge labels are the raw ``particle_id`` from
``metadata/particles.json`` (signed PDG → unique id) and external nodes
split into incoming / outgoing types. The PDG → particle_id lookup is
fixed by the particles.json file (no per-run growth), so the multiprocess
workers no longer need a vocab-merge pass.

Usage:
    python data/parton/generate_diagram_jsons.py
    python data/parton/generate_diagram_jsons.py --limit 5         # quick sanity run
    python data/parton/generate_diagram_jsons.py --resume          # skip done procs
    python data/parton/generate_diagram_jsons.py --max-diagrams 8  # cap per process

Run from any CWD; paths are resolved relative to the dataset root
(default: the directory this script lives in).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from pathlib import Path
from typing import Optional

# Add the co-located tools/ dir so we can import Feynman_to_edgelist and
# Feynman_to_diagram_json regardless of the caller's working directory.
_TOOLS = Path(__file__).resolve().parent / "tools"
sys.path.insert(0, str(_TOOLS))

from Feynman_to_diagram_json.convert import (         # noqa: E402
    SCHEMA_VERSION,
    EXTERNAL_IN_TYPE_ID,
    EXTERNAL_OUT_TYPE_ID,
    VERTEX_TYPE_ID,
    NODE_TYPE_VOCAB_SIZE,
    build_meta_block,
    edges_to_adjacency,
    load_particle_id_lookup,
)
from Feynman_to_edgelist.edgelist import diagram_to_edgelist  # noqa: E402
from Feynman_to_edgelist.extract import _get_mg_interface     # noqa: E402

LOGGER = logging.getLogger("generate_diagram_jsons")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def _make_mg_session(model: str, mg_path: Optional[str]):
    """Build one MadGraph cmd interface and import the model once.

    Reused across every process so we don't pay the model-import cost
    1501× (saves ~hours over the full SM catalog).
    """
    cmd = _get_mg_interface(mg_path=mg_path)
    cmd.exec_cmd(f"import model {model}")
    return cmd


def _extract_amps(cmd, process_string: str) -> list[dict]:
    """Run ``generate`` and pull amplitudes off the shared cmd."""
    cmd.exec_cmd(f"generate {process_string}")
    results: list[dict] = []
    for amp in cmd._curr_amps:
        process = amp.get("process")
        model_obj = process.get("model")
        legs = process.get("legs")
        n_initial = len([l for l in legs if not l.get("state")])
        results.append({
            "diagrams": list(amp.get("diagrams")),
            "model": model_obj,
            "n_initial": n_initial,
        })
    return results


def _build_entry(
    process_string: str,
    amps: list[dict],
    *,
    particle_id_lookup: dict[int, int],
    max_diagrams: Optional[int],
    amplitude_index: int = 0,
) -> dict:
    """Build the per-process JSON entry from a list of amplitudes.

    ``particle_id_lookup`` is the fixed signed-PDG → particle_id dict
    loaded from particles.json; it is not mutated here.
    """
    if not amps:
        raise ValueError(f"no amplitudes for {process_string!r}")
    if amplitude_index >= len(amps):
        raise IndexError(
            f"amplitude_index={amplitude_index} out of range for "
            f"{process_string!r} ({len(amps)} amplitudes)"
        )
    amp = amps[amplitude_index]
    diagrams = amp["diagrams"]
    n_total = len(diagrams)
    if n_total == 0:
        raise ValueError(f"{process_string!r} amp {amplitude_index} has no diagrams")

    indices = list(range(n_total))
    if max_diagrams is not None and max_diagrams > 0:
        indices = indices[:max_diagrams]

    entries: list[dict] = []
    for d_idx in indices:
        edges = diagram_to_edgelist(diagrams[d_idx], amp["model"], amp["n_initial"])
        node_types, edge_tuples = edges_to_adjacency(edges, particle_id_lookup)
        entries.append({
            "node_types": node_types,
            "edges": edge_tuples,
        })
    return {
        "process_string": process_string,
        "n_diagrams": n_total,
        "diagram_indices": indices,
        "diagrams": entries,
    }


def _load_existing_per_process(
    processes_root: Path,
    catalog: list[dict],
    per_process_filename: str,
) -> dict[int, dict]:
    """Resume helper: load already-written per-process files.

    Existing files must be at the current :data:`SCHEMA_VERSION`; any
    older-schema file (or missing schema_version) raises to force a clean
    regen (the vocab and node-type semantics are schema-version-specific, so mixing
    is unsafe).
    """
    entries: dict[int, dict] = {}
    for proc_id, row in enumerate(catalog):
        folder = row["folder"]
        path = processes_root / folder / per_process_filename
        if not path.is_file():
            continue
        try:
            blob = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            LOGGER.warning(f"resume: {path} unreadable ({exc}); will regenerate")
            continue
        meta = blob.get("_meta", {})
        existing_version = meta.get("schema_version")
        if existing_version != SCHEMA_VERSION:
            raise SystemExit(
                f"resume: {path} has schema_version={existing_version!r}, "
                f"expected {SCHEMA_VERSION}. Delete the old per-process "
                f"files and rerun without --resume to regenerate at the "
                f"current schema."
            )
        entry = blob.get("0")
        if entry is None:
            LOGGER.warning(f"resume: {path} has no '0' entry; will regenerate")
            continue
        entries[proc_id] = entry
    return entries


def _write_per_process_file(
    path: Path,
    proc_id: int,
    entry: dict,
    particle_id_lookup: dict[int, int],
    *,
    particles_metadata_path: Path,
    catalog_row: dict,
) -> None:
    """Write a self-contained per-process file: one entry under key '0'
    plus the global ``_meta`` block.
    """
    blob = {
        "_meta": build_meta_block(
            particle_id_lookup,
            particles_metadata_path=particles_metadata_path,
            extra={
                "global_proc_id": proc_id,
                "catalog_folder": catalog_row["folder"],
                "catalog_process": catalog_row["madgraph_process"],
            },
        ),
        "0": entry,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(blob, indent=2))


def _process_chunk(args: tuple) -> dict:
    """Worker entry point: process a contiguous chunk of catalog rows.

    Opens its own MG session (model is imported once per worker, then every
    process in the chunk reuses the same cmd). Returns a dict::

        {
          "entries":         {proc_id -> entry dict (already at global vocab)},
          "failures":        [(proc_id, folder, repr(exc)), ...],
          "count_mismatches": [(proc_id, folder, got, want), ...],
          "elapsed_s":       float,
        }

    The PDG → particle_id lookup is supplied by the caller and identical
    across workers, so the per-process entries are at the canonical
    vocab by construction — no remap is needed. Per-process files are
    written by the parent (not here), which keeps the worker-side I/O
    deterministic.
    """
    chunk, kwargs = args
    worker_id = kwargs["worker_id"]
    model = kwargs["model"]
    mg_path = kwargs["mg_path"]
    coupling_suffix = kwargs["coupling_suffix"]
    max_diagrams = kwargs["max_diagrams"]
    expected_counts = kwargs["expected_counts"]
    particle_id_lookup = kwargs["particle_id_lookup"]

    # Each worker imports MG independently (the cmd is not picklable, so
    # we can't share one across workers — only across rows in this chunk).
    cmd = _make_mg_session(model, mg_path)

    entries: dict[int, dict] = {}
    failures: list[tuple[int, str, str]] = []
    count_mismatches: list[tuple[int, str, int, int]] = []

    t_start = time.monotonic()
    for proc_id, row in chunk:
        folder = row["folder"]
        process_string = row["madgraph_process"]
        gen_string = (
            f"{process_string} {coupling_suffix}".strip()
            if coupling_suffix
            else process_string
        )
        try:
            amps = _extract_amps(cmd, gen_string)
            entry = _build_entry(
                gen_string,
                amps,
                particle_id_lookup=particle_id_lookup,
                max_diagrams=max_diagrams,
            )
            entry["catalog_madgraph_process"] = process_string
        except Exception as exc:
            failures.append((proc_id, folder, repr(exc)))
            continue

        if process_string in expected_counts:
            got = entry["n_diagrams"]
            want = expected_counts[process_string]
            if got != want:
                count_mismatches.append((proc_id, folder, got, want))

        entries[proc_id] = entry

    return {
        "worker_id": worker_id,
        "entries": entries,
        "failures": failures,
        "count_mismatches": count_mismatches,
        "elapsed_s": time.monotonic() - t_start,
    }


def _chunk_catalog(catalog: list[dict], n_workers: int) -> list[list[tuple[int, dict]]]:
    """Split the catalog into ``n_workers`` round-robin chunks.

    Round-robin (vs contiguous) balances total work better when later
    catalog entries tend to be heavier — high-multiplicity processes
    have many more diagrams to enumerate.
    """
    chunks: list[list[tuple[int, dict]]] = [[] for _ in range(n_workers)]
    for proc_id, row in enumerate(catalog):
        chunks[proc_id % n_workers].append((proc_id, row))
    return chunks


def _write_aggregate(
    path: Path,
    entries: dict[int, dict],
    particle_id_lookup: dict[int, int],
    particles_metadata_path: Path,
    catalog: list[dict],
) -> None:
    """Write the aggregate JSON. Missing proc_ids raise."""
    missing = [i for i in range(len(catalog)) if i not in entries]
    if missing:
        raise RuntimeError(
            f"aggregate write blocked: {len(missing)} processes missing. "
            f"First few: {missing[:10]}. Rerun without --resume to regenerate "
            f"or pass --allow-incomplete-aggregate to write the partial file."
        )
    blob: dict = {
        "_meta": build_meta_block(
            particle_id_lookup,
            particles_metadata_path=particles_metadata_path,
        ),
    }
    for i in range(len(catalog)):
        blob[str(i)] = entries[i]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(blob, indent=2))


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root", type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory holding process_catalog_*.json and processes/ "
             "(default: directory of this script)",
    )
    parser.add_argument(
        "--catalog", type=str, default="process_catalog_sm.json",
        help="Catalog file name, relative to --dataset-root (default: process_catalog_sm.json)",
    )
    parser.add_argument(
        "--particles-metadata", type=str, default="metadata/particles.json",
        help=(
            "particles.json path, relative to --dataset-root "
            "(default: metadata/particles.json). Defines the fixed signed-PDG "
            "→ particle_id lookup used to label edges."
        ),
    )
    parser.add_argument(
        "--processes-dirname", type=str, default="processes",
        help="Per-process folders live under --dataset-root/<this>/ (default: processes)",
    )
    parser.add_argument(
        "--per-process-filename", type=str, default="diagrams.json",
        help="Per-process JSON filename (default: diagrams.json)",
    )
    parser.add_argument(
        "--output-aggregate", type=str, default="diagrams_sm.json",
        help="Aggregate file name, relative to --dataset-root (default: diagrams_sm.json)",
    )
    parser.add_argument(
        "--skip-per-process", action="store_true",
        help="Don't write per-process files, only the aggregate.",
    )
    parser.add_argument(
        "--skip-aggregate", action="store_true",
        help="Don't write the aggregate, only per-process files.",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip processes whose per-process file already exists; existing "
             "files must already be at the current schema version.",
    )
    parser.add_argument(
        "--allow-incomplete-aggregate", action="store_true",
        help="Write the aggregate even if some processes are missing "
             "(diagnostic only; the resulting file won't load via "
             "DiagramSet.from_json with the full num_processes).",
    )
    parser.add_argument(
        "--model", type=str, default="sm",
        help="MadGraph model (default: sm)",
    )
    parser.add_argument(
        "--mg-path", type=str, default=None,
        help="Path to MadGraph dir (default: tools/MG/ next to this script)",
    )
    parser.add_argument(
        "--max-diagrams", type=int, default=None,
        help="Cap diagrams per process (default: no cap)",
    )
    parser.add_argument(
        "--coupling-suffix", type=str, default="QCD<=99 QED<=99",
        help=(
            "MG coupling restriction appended to every madgraph_process "
            "string before generation. Default 'QCD<=99 QED<=99' recovers "
            "the full SM-channel diagram count (matches diagram_counts_sm.json). "
            "Pass '' to use MG's default (WEIGHTED<=2 — QCD diagrams only)."
        ),
    )
    parser.add_argument(
        "--validate-against", type=str, default="diagram_counts_sm.json",
        help=(
            "JSON file with [{process, n_diagrams}, ...] entries; the script "
            "warns if MG's diagram count for any process doesn't match. "
            "Pass '' to skip. Path relative to --dataset-root."
        ),
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Process only the first N catalog entries (for testing)",
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help=(
            "Parallel MG sessions. Each worker imports MG once and processes "
            "a round-robin slice of the catalog. Default 1 (sequential). "
            "Incompatible with --resume."
        ),
    )
    parser.add_argument(
        "--log-every", type=int, default=25,
        help="Print a progress line every N processes (default: 25; sequential mode only)",
    )
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore")

    root = args.dataset_root.resolve()
    catalog_path = root / args.catalog
    particles_metadata_path = root / args.particles_metadata
    processes_root = root / args.processes_dirname
    aggregate_path = root / args.output_aggregate

    if not catalog_path.is_file():
        raise SystemExit(f"catalog not found: {catalog_path}")
    if not particles_metadata_path.is_file():
        raise SystemExit(f"particles metadata not found: {particles_metadata_path}")
    if not processes_root.is_dir():
        raise SystemExit(f"processes dir not found: {processes_root}")

    catalog = json.loads(catalog_path.read_text())
    if args.limit is not None:
        catalog = catalog[: args.limit]
    LOGGER.info(f"catalog: {catalog_path} ({len(catalog)} processes)")

    particle_id_lookup = load_particle_id_lookup(particles_metadata_path)
    LOGGER.info(
        f"particles metadata: {particles_metadata_path} "
        f"({len(particle_id_lookup)} particles, edge_vocab="
        f"{len(particle_id_lookup)}, node_vocab={NODE_TYPE_VOCAB_SIZE}, "
        f"ext_in={EXTERNAL_IN_TYPE_ID} ext_out={EXTERNAL_OUT_TYPE_ID} "
        f"vertex={VERTEX_TYPE_ID})"
    )

    # Optional cross-check: load expected per-process diagram counts so we
    # can warn loudly when MG's count diverges (typically a missing
    # coupling restriction).
    expected_counts: dict[str, int] = {}
    if args.validate_against:
        validate_path = root / args.validate_against
        if validate_path.is_file():
            for row in json.loads(validate_path.read_text()):
                expected_counts[row["process"]] = int(row["n_diagrams"])
            LOGGER.info(
                f"validate-against: {validate_path} ({len(expected_counts)} expected counts)"
            )
        else:
            LOGGER.warning(f"validate-against file not found: {validate_path}; skipping")

    if args.workers > 1 and args.resume:
        raise SystemExit("--workers > 1 is incompatible with --resume")

    # Resume: seed entries from existing per-process files (sequential only).
    # Existing files at a stale schema_version raise, forcing a clean regen.
    entries: dict[int, dict] = {}
    if args.resume:
        entries = _load_existing_per_process(
            processes_root, catalog, args.per_process_filename,
        )
        LOGGER.info(f"resume: loaded {len(entries)} existing entries")

    mg_path = args.mg_path
    if mg_path is None:
        mg_path = str(_TOOLS / "MG")
    LOGGER.info(f"MG path: {mg_path}, model: {args.model}, workers: {args.workers}")

    failures: list[tuple[int, str, str]] = []
    count_mismatches: list[tuple[int, str, int, int]] = []
    t_start = time.monotonic()

    if args.workers > 1:
        # ----- Parallel path -----
        import multiprocessing as _mp
        chunks = _chunk_catalog(catalog, args.workers)
        pool_kwargs = {
            "model": args.model,
            "mg_path": mg_path,
            "coupling_suffix": args.coupling_suffix,
            "max_diagrams": args.max_diagrams,
            "expected_counts": expected_counts,
            "particle_id_lookup": particle_id_lookup,
        }
        tasks = [
            (chunks[i], {**pool_kwargs, "worker_id": i})
            for i in range(args.workers)
        ]
        LOGGER.info(
            f"dispatching {len(catalog)} processes across {args.workers} workers "
            f"(round-robin, chunk sizes {[len(c) for c in chunks]})"
        )
        ctx = _mp.get_context("spawn")
        with ctx.Pool(args.workers) as pool:
            results = pool.map(_process_chunk, tasks)

        # Vocab is global by construction (every worker uses the same
        # particles.json lookup), so entries are already canonical — no
        # remap pass. Just stitch worker outputs together.
        for r in results:
            entries.update(r["entries"])
            failures.extend(r["failures"])
            count_mismatches.extend(r["count_mismatches"])
            LOGGER.info(
                f"worker {r['worker_id']}: {len(r['entries'])} entries, "
                f"{len(r['failures'])} failures, {r['elapsed_s']:.1f}s"
            )

    else:
        # ----- Sequential path -----
        LOGGER.info("opening MG session")
        cmd = _make_mg_session(args.model, mg_path)
        LOGGER.info("MG session ready")

        n_done_this_run = 0
        for proc_id, row in enumerate(catalog):
            folder = row["folder"]
            process_string = row["madgraph_process"]
            per_process_path = processes_root / folder / args.per_process_filename

            if args.resume and proc_id in entries and per_process_path.is_file():
                continue

            gen_string = (
                f"{process_string} {args.coupling_suffix}".strip()
                if args.coupling_suffix
                else process_string
            )
            try:
                amps = _extract_amps(cmd, gen_string)
                entry = _build_entry(
                    gen_string,
                    amps,
                    particle_id_lookup=particle_id_lookup,
                    max_diagrams=args.max_diagrams,
                )
                entry["catalog_madgraph_process"] = process_string
            except Exception as exc:
                LOGGER.warning(
                    f"[{proc_id+1}/{len(catalog)}] {folder} ({gen_string!r}): "
                    f"FAILED — {type(exc).__name__}: {exc}"
                )
                failures.append((proc_id, folder, repr(exc)))
                continue

            if process_string in expected_counts:
                got = entry["n_diagrams"]
                want = expected_counts[process_string]
                if got != want:
                    count_mismatches.append((proc_id, folder, got, want))
                    LOGGER.warning(
                        f"[{proc_id+1}/{len(catalog)}] {folder}: MG gave {got} "
                        f"diagrams but diagram_counts says {want}. Coupling "
                        f"suffix={args.coupling_suffix!r} may be wrong."
                    )

            entries[proc_id] = entry

            n_done_this_run += 1
            if n_done_this_run % args.log_every == 0:
                elapsed = time.monotonic() - t_start
                rate = n_done_this_run / max(elapsed, 1e-9)
                eta_s = (len(catalog) - (proc_id + 1)) / max(rate, 1e-9)
                LOGGER.info(
                    f"[{proc_id+1}/{len(catalog)}] {folder}: "
                    f"{n_done_this_run} done this run, "
                    f"rate={rate:.2f} proc/s, ETA={eta_s/60:.1f} min"
                )

    LOGGER.info(
        f"generation done in {(time.monotonic() - t_start)/60:.1f} min: "
        f"{len(entries)}/{len(catalog)} processes, "
        f"{len(failures)} failures, {len(count_mismatches)} count mismatches"
    )

    if not args.skip_per_process:
        LOGGER.info("writing per-process files")
        for proc_id, row in enumerate(catalog):
            if proc_id not in entries:
                continue
            per_process_path = processes_root / row["folder"] / args.per_process_filename
            _write_per_process_file(
                per_process_path, proc_id, entries[proc_id], particle_id_lookup,
                particles_metadata_path=particles_metadata_path,
                catalog_row=row,
            )

    if not args.skip_aggregate:
        if failures and not args.allow_incomplete_aggregate:
            LOGGER.error(
                f"{len(failures)} processes failed; aggregate not written. "
                f"Pass --allow-incomplete-aggregate to write a partial file."
            )
        else:
            LOGGER.info(f"writing aggregate → {aggregate_path}")
            if args.allow_incomplete_aggregate:
                # Pack only the entries we have; emit a warning sidecar.
                blob: dict = {
                    "_meta": build_meta_block(
                        particle_id_lookup,
                        particles_metadata_path=particles_metadata_path,
                    ),
                }
                for i in sorted(entries):
                    blob[str(i)] = entries[i]
                aggregate_path.parent.mkdir(parents=True, exist_ok=True)
                aggregate_path.write_text(json.dumps(blob, indent=2))
                LOGGER.warning(
                    f"aggregate written with {len(entries)}/{len(catalog)} processes; "
                    f"DiagramSet.from_json(num_processes=...) will fail with the full count."
                )
            else:
                _write_aggregate(
                    aggregate_path, entries, particle_id_lookup,
                    particles_metadata_path, catalog,
                )

    if failures:
        LOGGER.warning(f"completed with {len(failures)} failures:")
        for proc_id, folder, exc in failures[:20]:
            LOGGER.warning(f"  proc {proc_id} ({folder}): {exc}")
        if len(failures) > 20:
            LOGGER.warning(f"  ... and {len(failures) - 20} more")
        return 1

    LOGGER.info(
        f"done: {len(entries)}/{len(catalog)} processes, "
        f"schema_version={SCHEMA_VERSION}, "
        f"edge_vocab={len(particle_id_lookup)}, "
        f"node_vocab={NODE_TYPE_VOCAB_SIZE}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
