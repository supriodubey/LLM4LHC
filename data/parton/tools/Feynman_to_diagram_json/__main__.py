"""Command-line interface for Feynman_to_diagram_json.

Aggregates every MadGraph diagram for each given process into a single
JSON file in the schema consumed by
``src.networks.diagram_encoder.DiagramSet.from_json``.

Default behaviour is to emit **all** diagrams MG produces per process.
``--diagram-index N`` keeps a single canonical diagram per process.
``--max-diagrams N`` caps how many are kept per process.

Usage examples
--------------
All diagrams (recommended)::

    python -m Feynman_to_diagram_json \\
        --process "e+ e- > mu+ mu-" \\
        --process "g g > t t~" \\
        --particles-metadata data/parton/metadata/particles.json \\
        --output diagrams.json

Single canonical diagram per process::

    python -m Feynman_to_diagram_json --processes-file procs.txt \\
        --particles-metadata data/parton/metadata/particles.json \\
        --output diagrams.json --diagram-index 0

Cap at three diagrams per process::

    python -m Feynman_to_diagram_json --processes-file procs.txt \\
        --particles-metadata data/parton/metadata/particles.json \\
        --output diagrams.json --max-diagrams 3
"""

import argparse
import sys
import warnings


def _read_processes_file(path: str) -> list[str]:
    out: list[str] = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            out.append(s)
    if not out:
        raise SystemExit(f"--processes-file {path} contains no processes")
    return out


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Extract MadGraph Feynman diagrams as a diagrams.json file "
            "compatible with DiagramSet.from_json."
        )
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--process", action="append", default=None,
        help=(
            'MadGraph process string, e.g. "e+ e- > mu+ mu-". '
            "Repeat the flag once per process; the order defines the "
            "proc_id assignment (first → proc_id_start, ...)."
        ),
    )
    src.add_argument(
        "--processes-file", type=str, default=None,
        help=(
            "Text file with one process string per line. Blank lines and "
            "lines starting with '#' are ignored."
        ),
    )

    parser.add_argument(
        "--particles-metadata", type=str, required=True,
        help=(
            "Path to particles.json (e.g. data/parton/metadata/particles.json). "
            "Defines the fixed PDG → particle_id lookup used to label edges."
        ),
    )
    parser.add_argument(
        "--output", "-o", type=str, required=True,
        help="Where to write the aggregated JSON.",
    )
    sel = parser.add_mutually_exclusive_group()
    sel.add_argument(
        "--diagram-index", type=int, default=None,
        help=(
            "Keep only the diagram at this index "
            "(single-diagram-per-process behaviour). Mutually exclusive with "
            "--max-diagrams."
        ),
    )
    sel.add_argument(
        "--max-diagrams", type=int, default=None,
        help=(
            "Keep at most this many diagrams per process (the first N MG "
            "produces). Default: no cap, emit all."
        ),
    )
    parser.add_argument(
        "--amplitude-index", type=int, default=0,
        help="Which amplitude to take from each process (default: 0).",
    )
    parser.add_argument(
        "--proc-id-start", type=int, default=0,
        help=(
            "Integer offset for the proc_id keys (default: 0). Useful when "
            "merging with an existing file."
        ),
    )
    parser.add_argument(
        "--model", type=str, default="sm",
        help="MadGraph model name (default: sm).",
    )
    parser.add_argument(
        "--mg-path", type=str, default=None,
        help=(
            "Path to the MadGraph directory (default: the MG/ symlink next "
            "to the tools/ folder, inherited from Feynman_to_edgelist)."
        ),
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true",
        help="Suppress per-process progress lines.",
    )
    args = parser.parse_args()

    warnings.filterwarnings("ignore")

    if args.processes_file is not None:
        processes = _read_processes_file(args.processes_file)
    else:
        processes = list(args.process)

    diagram_indices = [args.diagram_index] if args.diagram_index is not None else None

    if not args.quiet:
        if diagram_indices is not None:
            sel_msg = f"diagram_indices={diagram_indices}"
        elif args.max_diagrams is not None:
            sel_msg = f"max_diagrams={args.max_diagrams}"
        else:
            sel_msg = "all diagrams"
        print(
            f"Generating diagrams for {len(processes)} processes "
            f"({sel_msg}, model={args.model})"
        )

    from . import processes_to_diagram_json

    out = processes_to_diagram_json(
        processes,
        output_path=args.output,
        particles_metadata_path=args.particles_metadata,
        diagram_indices=diagram_indices,
        max_diagrams=args.max_diagrams,
        amplitude_index=args.amplitude_index,
        proc_id_start=args.proc_id_start,
        model=args.model,
        mg_path=args.mg_path,
        verbose=not args.quiet,
    )

    if not args.quiet:
        meta = out["_meta"]
        print(
            f"Done. schema_version={meta['schema_version']}, "
            f"edge_label_vocab_size={meta['edge_label_vocab_size']}, "
            f"node_type_vocab_size={meta['node_type_vocab_size']}, "
            f"num_particles={meta['num_particles']}"
        )


if __name__ == "__main__":
    sys.exit(main())
