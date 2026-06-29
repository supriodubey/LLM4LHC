"""Feynman_to_diagram_json: extract MadGraph Feynman diagrams and emit a
JSON file matching the schema consumed by
``src.networks.diagram_encoder.DiagramSet.from_json``.

Built on top of ``Feynman_to_edgelist``: that package handles the
MadGraph plumbing (process string → ``Diagram`` objects → typed edge list);
this package converts the typed edge list into the
``(node_types, edges)`` adjacency representation that
``DiagramEncoder`` consumes, with a fixed signed-PDG → integer-label
vocabulary sourced from ``data/parton/metadata/particles.json``.

Edge labels are ``particle_id + 1`` where ``particle_id`` is the unique
``id`` in ``particles.json`` for the *signed* PDG code — so a quark and
its antiquark, w+ and w-, etc. get distinct labels. Node types split
externals by direction: incoming externals use
:data:`EXTERNAL_IN_TYPE_ID`, outgoing externals use
:data:`EXTERNAL_OUT_TYPE_ID`, internal vertices use :data:`VERTEX_TYPE_ID`;
pad type 0 is reserved by the loader.
"""

from .convert import (
    SCHEMA_VERSION,
    EXTERNAL_IN_TYPE_ID,
    EXTERNAL_OUT_TYPE_ID,
    VERTEX_TYPE_ID,
    NODE_TYPE_VOCAB_SIZE,
    load_particle_id_lookup,
    edges_to_adjacency,
    process_to_diagram,
    build_meta_block,
    processes_to_diagram_json,
)
