"""Convert MadGraph edge lists into the diagram-JSON schema (v4) consumed by
``src.networks.diagram_encoder.DiagramSet.from_json``.

v4 schema — one process holds a list of diagrams, with raw
``particle_id`` edge labels (via ``particles.json``, no offset) and
direction-aware external node types. "No edge" is gated at the encoder
side via ``adj_mask``; edge labels themselves no longer reserve a
sentinel slot::

    {
      "_meta": {
        "schema_version":          4,
        "edge_label_vocab_size":   int,    # = num_particles (no reserved slot)
        "node_type_vocab_size":    4,      # {0=pad, 1=ext_in, 2=ext_out, 3=vertex}
        "external_in_type_id":     1,
        "external_out_type_id":    2,
        "vertex_type_id":          3,
        "num_particles":           int,    # = edge_label_vocab_size
        "particles_metadata_path": "...",  # informational
      },
      "<proc_id_int_as_str>": {
        "process_string": "...",          # informational; not parsed by the loader
        "n_diagrams": int,
        "diagram_indices": [int, ...],
        "diagrams": [
          {"node_types": [int, ...], "edges": [[i, j, lbl], ...]},
          ...
        ]
      },
      ...
    }

Each ``edge`` is ``[i, j, particle_id]`` where ``particle_id`` comes
**directly** from ``data/parton/metadata/particles.json`` (so quark /
antiquark, w+ / w-, etc. get distinct labels). External nodes are
split at the type level: incoming externals carry
``node_type = external_in_type_id`` (1), outgoing externals carry
``node_type = external_out_type_id`` (2), and internal vertices carry
``node_type = vertex_type_id`` (3).

The PDG → ``particle_id`` lookup is pre-built from ``particles.json`` and
shared across every process; node ordering inside one diagram is externals
(sorted by leg_number) then internal vertices (sorted by vtx index).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional, Union


SCHEMA_VERSION: int = 4

# Slot 0 is reserved as "pad" in the node-type vocabulary; real types start at 1.
EXTERNAL_IN_TYPE_ID:  int = 1
EXTERNAL_OUT_TYPE_ID: int = 2
VERTEX_TYPE_ID:       int = 3
NODE_TYPE_VOCAB_SIZE: int = 4   # {0: pad, 1: ext_in, 2: ext_out, 3: vertex}


def load_particle_id_lookup(particles_metadata_path: Union[str, Path]) -> dict[int, int]:
    """Load ``particles.json`` and return a ``{signed_pdg: particle_id}`` dict.

    The file lists every standard-model particle (and its antiparticle as
    a separate entry, with the opposite-sign ``pdg_id``) with a unique
    integer ``id`` in ``[0, num_particles)``. The returned lookup is the
    canonical, fixed PDG → label-source-of-truth for the diagram encoder.
    Edge labels are the raw ``particle_id`` value (no offset); "no edge"
    is gated at the encoder side via ``adj_mask``, not via a reserved
    label slot. Real edge labels therefore live in ``[0, num_particles)``.
    """
    path = Path(particles_metadata_path)
    with path.open() as f:
        blob = json.load(f)
    num_particles = int(blob["num_particles"])
    particles = blob["particles"]
    if len(particles) != num_particles:
        raise ValueError(
            f"{path}: num_particles={num_particles} but particles list has "
            f"{len(particles)} entries."
        )
    lookup: dict[int, int] = {}
    for entry in particles:
        pdg = int(entry["pdg_id"])
        pid = int(entry["id"])
        if pid < 0 or pid >= num_particles:
            raise ValueError(
                f"{path}: particle id={pid} ({entry.get('name')}) outside "
                f"[0, {num_particles})."
            )
        if pdg in lookup:
            raise ValueError(
                f"{path}: duplicate pdg_id={pdg} (particles {lookup[pdg]} "
                f"and {pid}); each signed PDG must map to one particle id."
            )
        lookup[pdg] = pid
    return lookup


def edges_to_adjacency(
    edges: list[dict],
    particle_id_lookup: dict[int, int],
) -> tuple[list[int], list[list[int]]]:
    """Convert a Feynman_to_edgelist edge list to ``(node_types, edges)``.

    Each external node's incoming/outgoing direction is determined from
    the connecting edge's ``type`` field (``"external_initial"`` →
    incoming → :data:`EXTERNAL_IN_TYPE_ID`; ``"external_final"`` →
    outgoing → :data:`EXTERNAL_OUT_TYPE_ID`). Internal vertices get
    :data:`VERTEX_TYPE_ID`.

    Edge labels are the raw ``particle_id_lookup[signed_pdg]`` value (no
    offset). An unknown signed PDG raises ``KeyError`` so a model-vocab
    mismatch can't pass silently.
    """
    # First pass: discover the set of external nodes (and their direction)
    # and the set of internal vertices, by scanning every edge.
    ext_dir: dict[tuple[str, int], int] = {}  # ("ext", leg_num) -> ext_type_id
    vtx_nodes: set[tuple[str, int]] = set()
    for e in edges:
        for endpoint in (e["from_node"], e["to_node"]):
            kind, _ = endpoint
            if kind == "ext":
                # The connecting edge's type fixes the direction. Each ext
                # node connects to exactly one edge (Feynman tree-level
                # invariant), so we'll see it exactly once here.
                etype = e["type"]
                if etype == "external_initial":
                    ext_dir[endpoint] = EXTERNAL_IN_TYPE_ID
                elif etype == "external_final":
                    ext_dir[endpoint] = EXTERNAL_OUT_TYPE_ID
                else:
                    raise ValueError(
                        f"external node {endpoint} attached to edge with "
                        f"type={etype!r}; expected 'external_initial' or "
                        f"'external_final'."
                    )
            elif kind == "vtx":
                vtx_nodes.add(endpoint)
            else:
                raise ValueError(
                    f"unknown node kind in edge: {endpoint!r} "
                    f"(expected 'ext' or 'vtx')."
                )

    ext_nodes_sorted = sorted(ext_dir.keys(), key=lambda n: n[1])
    vtx_nodes_sorted = sorted(vtx_nodes, key=lambda n: n[1])
    ordered = ext_nodes_sorted + vtx_nodes_sorted

    node_idx = {n: i for i, n in enumerate(ordered)}
    node_types: list[int] = []
    for n in ordered:
        if n[0] == "ext":
            node_types.append(ext_dir[n])
        else:
            node_types.append(VERTEX_TYPE_ID)

    edge_tuples: list[list[int]] = []
    for e in edges:
        i = node_idx[e["from_node"]]
        j = node_idx[e["to_node"]]
        pdg = int(e["particle_pdg"])
        if pdg not in particle_id_lookup:
            raise KeyError(
                f"edge particle_pdg={pdg} not in particles.json lookup "
                f"(known: {sorted(particle_id_lookup)[:10]}...). Refresh "
                f"data/parton/metadata/particles.json or the converter "
                f"lookup."
            )
        label = particle_id_lookup[pdg]
        edge_tuples.append([i, j, label])

    return node_types, edge_tuples


def process_to_diagram(
    process_string: str,
    *,
    particle_id_lookup: dict[int, int],
    diagram_indices: Optional[list[int]] = None,
    max_diagrams: Optional[int] = None,
    amplitude_index: int = 0,
    model: str = "sm",
    mg_path: Optional[str] = None,
) -> dict:
    """Generate diagrams for one process and convert them to JSON entries.

    ``diagram_indices``:
        * ``None`` (default) — emit every diagram MG produces for this
          amplitude, capped at ``max_diagrams`` if set.
        * explicit ``list[int]`` — emit only those indices (e.g. ``[0]``
          to mimic the historical single-diagram behaviour).

    Returns the per-process dict::

        {"process_string": ..., "n_diagrams": int,
         "diagram_indices": [int, ...],
         "diagrams": [{"node_types": [...], "edges": [...]}, ...]}
    """
    from Feynman_to_edgelist.extract import generate_diagrams
    from Feynman_to_edgelist.edgelist import diagram_to_edgelist

    amps = generate_diagrams(process_string, model=model, mg_path=mg_path)
    if not amps:
        raise ValueError(f"No amplitudes generated for process {process_string!r}")
    if amplitude_index >= len(amps):
        raise IndexError(
            f"amplitude_index={amplitude_index} out of range; "
            f"process {process_string!r} yielded {len(amps)} amplitudes"
        )
    amp = amps[amplitude_index]
    diagrams = amp["diagrams"]
    n_diagrams_total = len(diagrams)
    if n_diagrams_total == 0:
        raise ValueError(
            f"Amplitude {amplitude_index} for {process_string!r} has no diagrams"
        )

    if diagram_indices is None:
        indices = list(range(n_diagrams_total))
    else:
        indices = list(diagram_indices)
    if max_diagrams is not None and max_diagrams > 0:
        indices = indices[: max_diagrams]
    for d_idx in indices:
        if d_idx < 0 or d_idx >= n_diagrams_total:
            raise IndexError(
                f"diagram_index={d_idx} out of range; "
                f"process {process_string!r} has {n_diagrams_total} diagrams"
            )

    entries: list[dict] = []
    for d_idx in indices:
        diag = diagrams[d_idx]
        edges = diagram_to_edgelist(diag, amp["model"], amp["n_initial"])
        node_types, edge_tuples = edges_to_adjacency(edges, particle_id_lookup)
        entries.append({
            "node_types": node_types,
            "edges": edge_tuples,
        })

    return {
        "process_string": process_string,
        "n_diagrams": n_diagrams_total,
        "diagram_indices": indices,
        "diagrams": entries,
    }


def build_meta_block(
    particle_id_lookup: dict[int, int],
    *,
    particles_metadata_path: Optional[Union[str, Path]] = None,
    extra: Optional[dict] = None,
) -> dict:
    """Build the ``_meta`` block for the v4 schema.

    ``edge_label_vocab_size`` equals ``num_particles`` — labels are raw
    ``particle_id`` values (0..num_particles-1) with no reserved
    "no edge" slot ("no edge" is gated by ``adj_mask`` at the encoder).
    """
    num_particles = len(particle_id_lookup)
    meta = {
        "schema_version":          SCHEMA_VERSION,
        "edge_label_vocab_size":   num_particles,
        "node_type_vocab_size":    NODE_TYPE_VOCAB_SIZE,
        "external_in_type_id":     EXTERNAL_IN_TYPE_ID,
        "external_out_type_id":    EXTERNAL_OUT_TYPE_ID,
        "vertex_type_id":          VERTEX_TYPE_ID,
        "num_particles":           num_particles,
    }
    if particles_metadata_path is not None:
        meta["particles_metadata_path"] = str(particles_metadata_path)
    if extra:
        meta.update(extra)
    return meta


def processes_to_diagram_json(
    processes: Iterable[str],
    output_path: Union[str, Path],
    *,
    particles_metadata_path: Union[str, Path],
    diagram_indices: Optional[list[int]] = None,
    max_diagrams: Optional[int] = None,
    amplitude_index: int = 0,
    proc_id_start: int = 0,
    model: str = "sm",
    mg_path: Optional[str] = None,
    verbose: bool = False,
) -> dict:
    """Aggregate diagrams for many processes into one JSON file.

    ``particles_metadata_path`` points at ``data/parton/metadata/particles.json``
    (or equivalent). The PDG → particle_id lookup is loaded once and reused
    across every process — no global vocab grows, no remap needed.

    ``diagram_indices`` and ``max_diagrams`` apply uniformly to every
    process.

    Writes the file at ``output_path`` and returns the in-memory dict.
    """
    particle_id_lookup = load_particle_id_lookup(particles_metadata_path)

    out: dict[str, dict] = {}
    for k, proc_str in enumerate(processes):
        proc_id = proc_id_start + k
        entry = process_to_diagram(
            proc_str,
            particle_id_lookup=particle_id_lookup,
            diagram_indices=diagram_indices,
            max_diagrams=max_diagrams,
            amplitude_index=amplitude_index,
            model=model,
            mg_path=mg_path,
        )
        out[str(proc_id)] = entry
        if verbose:
            n_kept = len(entry["diagrams"])
            total = entry["n_diagrams"]
            indices = entry["diagram_indices"]
            head_nodes = len(entry["diagrams"][0]["node_types"]) if n_kept else 0
            print(
                f"  proc {proc_id}: {proc_str!r}  "
                f"({n_kept}/{total} diagrams, indices={indices}, "
                f"~{head_nodes} nodes per diagram)"
            )

    out["_meta"] = build_meta_block(
        particle_id_lookup,
        particles_metadata_path=particles_metadata_path,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, indent=2))
    if verbose:
        meta = out["_meta"]
        print(
            f"Wrote {output_path}: {len(out) - 1} processes, "
            f"edge_vocab={meta['edge_label_vocab_size']}, "
            f"node_vocab={meta['node_type_vocab_size']} "
            f"(num_particles={meta['num_particles']})"
        )
    return out
