"""Graph Transformer encoder for per-process Feynman-diagram conditioning.

A small Graph Transformer encodes one or more Feynman diagrams per process
(adjacency + edge labels + node types) and produces either a single
hidden-size vector per process ("pooled" mode) or one vector per diagram
("per_diagram" mode). Modes mirror :class:`OneHotVectorEmbedding`'s
forward contract so the encoder slots into the embedding stage of every
``EventGenerator`` subclass at the same kind of injection site.

Modes
-----
* ``pooled``: pools the per-diagram CLS readouts via attention with a
  shared learnable query (masked by the per-process diagram count).
  Forward injects one vector per event at the existing ``proc_pos_*``
  slot.
* ``per_diagram``: emits one vector per diagram and injects them at
  ``D_count(p)`` distinct positions per event. Those positions live at
  a new ``<|diagram|>`` special token inserted between ``<|event_start|>``
  and the momentum tokens in the prompt template. The downstream LLM
  self-attention does the pooling.
* ``pooled_external``: bypasses the GNN entirely. The encoder is a
  permutation-invariant set encoder over the process's external legs:
  each external is embedded as
  ``external_pdg_embed(particle_id) + external_dir_embed(direction)``
  with ``direction ∈ {incoming, outgoing}``, then attention-pooled with
  a shared learnable query into a single per-process vector. Injection
  site is ``proc_pos_*`` (same as ``pooled``).

Schema v4 (required)
--------------------
Diagram JSON files must carry ``_meta.schema_version == 4``. The schema
splits external nodes into incoming / outgoing types and uses raw
``particle_id`` edge labels (0..num_particles-1) sourced from
``data/parton/metadata/particles.json`` — no offset, no reserved
"no edge" slot. "No edge" is gated at the encoder side via
``adj_mask``, not via a sentinel label.

Older schemas (v1 / v2 / v3) no longer load; regenerate via
``data/parton/generate_diagram_jsons.py``.

Diagrams are held as **buffers** (non-trainable input data) so they
travel with the model on ``.to(device)`` and serialise into checkpoints
(non-persistently — they reload from disk at construction time on resume).

Lives in this generic module per the per-backbone implementation rule;
the wiring is duplicated on each ``EventGenerator`` subclass on purpose.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import torch
from torch import nn

LOGGER = logging.getLogger("JetLLM")


_REQUIRED_SCHEMA_VERSION = 4


def _require_v4_meta(path: Path, meta: dict) -> tuple[int, int, int, int, int]:
    """Validate a ``_meta`` block at schema v4 and return the canonical ints.

    Returns
    -------
    (edge_vocab, node_vocab, ext_in_id, ext_out_id, vertex_id)

    Under v4, ``edge_label_vocab_size == num_particles`` (no reserved
    "no edge" slot) and ``node_type_vocab_size >= 4`` (pad + ext_in +
    ext_out + vertex).
    """
    version = meta.get("schema_version")
    if version != _REQUIRED_SCHEMA_VERSION:
        raise ValueError(
            f"DiagramSet JSON at {path}: schema_version={version!r}, expected "
            f"{_REQUIRED_SCHEMA_VERSION}. Older schemas (v1/v2: single "
            f"`external_type_id`, unsigned-PDG `pdg_to_label`; v3: signed-PDG "
            f"label with +1 offset) no longer load — regenerate via "
            f"data/parton/generate_diagram_jsons.py."
        )
    edge_vocab = int(meta.get("edge_label_vocab_size", 0))
    node_vocab = int(meta.get("node_type_vocab_size", 0))
    if edge_vocab < 1 or node_vocab <= 1:
        raise ValueError(
            f"DiagramSet JSON at {path}: _meta.edge_label_vocab_size must be "
            f"≥ 1 and _meta.node_type_vocab_size must be ≥ 2 (slot 0 reserved). "
            f"Got edge={edge_vocab}, node={node_vocab}."
        )
    num_particles = meta.get("num_particles")
    if num_particles is not None and int(num_particles) != edge_vocab:
        raise ValueError(
            f"DiagramSet JSON at {path}: _meta.num_particles={num_particles} "
            f"!= _meta.edge_label_vocab_size={edge_vocab}. Under v4 these "
            f"must match (labels are raw particle_id with no reserved slot)."
        )
    for key in ("external_in_type_id", "external_out_type_id", "vertex_type_id"):
        if key not in meta:
            raise ValueError(
                f"DiagramSet JSON at {path}: _meta.{key} missing. Required by "
                f"schema v4 (in/out external split + explicit vertex type)."
            )
    ext_in_id = int(meta["external_in_type_id"])
    ext_out_id = int(meta["external_out_type_id"])
    vertex_id = int(meta["vertex_type_id"])
    ids = {ext_in_id, ext_out_id, vertex_id}
    if len(ids) != 3:
        raise ValueError(
            f"DiagramSet JSON at {path}: external_in_type_id={ext_in_id}, "
            f"external_out_type_id={ext_out_id}, vertex_type_id={vertex_id} "
            f"must be pairwise distinct."
        )
    for name, val in (
        ("external_in_type_id", ext_in_id),
        ("external_out_type_id", ext_out_id),
        ("vertex_type_id", vertex_id),
    ):
        if val < 1 or val >= node_vocab:
            raise ValueError(
                f"DiagramSet JSON at {path}: _meta.{name}={val} outside "
                f"valid range [1, {node_vocab})."
            )
    return edge_vocab, node_vocab, ext_in_id, ext_out_id, vertex_id


def _extract_external_pdg_and_direction(
    diagram: dict,
    ext_in_id: int,
    ext_out_id: int,
) -> tuple[list[int], list[int]]:
    """Return ``(pdg_labels, directions)`` for the external nodes of one diagram.

    External nodes are identified by ``node_types[i] in {ext_in_id, ext_out_id}``;
    each external has exactly one connecting edge whose label is its PDG
    label (under v4 this is the raw ``particle_id``; 0 is a valid value). The
    direction is read directly from the node type:
    ``ext_in_id → 1 (incoming)``, ``ext_out_id → 2 (outgoing)``.

    External order matches the diagram's ``node_types`` order, which the
    converter emits as MG leg-number ascending.
    """
    node_types = diagram["node_types"]
    edges = diagram["edges"]
    pdg_labels: list[int] = []
    directions: list[int] = []
    for i, t in enumerate(node_types):
        if t == ext_in_id:
            direction = 1
        elif t == ext_out_id:
            direction = 2
        else:
            continue
        matching = [e for e in edges if i in (int(e[0]), int(e[1]))]
        if len(matching) != 1:
            raise ValueError(
                f"external node {i} expected exactly 1 connecting edge, "
                f"found {len(matching)}: {matching}"
            )
        pdg_labels.append(int(matching[0][2]))
        directions.append(direction)
    if not pdg_labels:
        raise ValueError(
            f"diagram has no external nodes (looked for node_types in "
            f"{{{ext_in_id}, {ext_out_id}}})"
        )
    return pdg_labels, directions


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class DiagramSet:
    """One or more Feynman diagrams per process, padded to (D_max, N_max).

    All tensors have shape ``(P, D_max, ...)`` with leading dim ``P`` (number
    of processes) and ``D_max`` (max number of diagrams per process in this
    file). Pad diagrams are masked by ``diagram_mask``. Pad nodes within a
    diagram are masked by ``node_mask``.

    Vocabulary conventions (schema v4):
    * Edge labels are raw ``particle_id`` values in
      ``[0, edge_label_vocab_size)`` (= ``particles.json`` ``id``).
      "No edge" carries no special label — it is gated at the encoder
      via ``adj_mask``.
    * Node type ``0`` is reserved for pad; real types are
      ``external_in_type_id``, ``external_out_type_id``, ``vertex_type_id``
      (values supplied in ``_meta``; convention: 1, 2, 3).
    """
    adj_mask:      torch.Tensor  # (P, D_max, N_max, N_max) bool
    edge_labels:   torch.Tensor  # (P, D_max, N_max, N_max) int64, 0 = no edge
    node_types:    torch.Tensor  # (P, D_max, N_max)        int64, 0 = pad
    node_mask:     torch.Tensor  # (P, D_max, N_max)        bool
    external_mask: torch.Tensor  # (P, D_max, N_max)        bool, True = external (in or out)
    laplacian_pe:  torch.Tensor  # (P, D_max, N_max, pe_dim) float32
    diagram_mask:  torch.Tensor  # (P, D_max)               bool, True = real diagram
    diagram_count: torch.Tensor  # (P,)                     int64
    # Per-process external-particle summary (process-level, not per-diagram —
    # every diagram of one process shares the same externals + directions).
    # Derived from diagram 0 of each process: each external's PDG label is
    # the edge_label of its single connecting edge; the direction is read
    # from the external's node_type (ext_in → 1, ext_out → 2).
    external_pdg_per_proc:   torch.Tensor  # (P, N_ext_max) int64, raw particle_id; pad slots are 0 but masked via external_count_per_proc
    external_dir_per_proc:   torch.Tensor  # (P, N_ext_max) int64, 0 = pad, 1 = incoming, 2 = outgoing
    external_count_per_proc: torch.Tensor  # (P,)           int64
    edge_label_vocab_size: int
    node_type_vocab_size: int
    external_in_type_id:  int
    external_out_type_id: int
    vertex_type_id:       int

    @property
    def num_processes(self) -> int:
        return int(self.adj_mask.shape[0])

    @property
    def d_max(self) -> int:
        return int(self.adj_mask.shape[1])

    @property
    def n_max(self) -> int:
        return int(self.adj_mask.shape[2])

    @property
    def pe_dim(self) -> int:
        return int(self.laplacian_pe.shape[3])

    @classmethod
    def from_json(
        cls,
        path: Union[str, Path],
        num_processes: int,
        laplacian_pe_dim: int = 8,
    ) -> "DiagramSet":
        """Load a v4 aggregate JSON file.

        Schema::

            {
              "_meta": {
                "schema_version": 4,
                "edge_label_vocab_size": int,
                "node_type_vocab_size":  int,
                "external_in_type_id":   int,
                "external_out_type_id":  int,
                "vertex_type_id":        int,
                ...
              },
              "<proc_id_int_as_str>": {
                "process_string": "...",      # informational, not parsed here
                "diagrams": [
                  {"node_types": [...], "edges": [[i, j, label], ...]},
                  ...
                ]
              },
              ...
            }

        ``N_max`` is the global maximum across **all (process, diagram)**
        pairs in the file; ``D_max`` is the per-file maximum
        ``len(diagrams)`` across processes. Diagrams shorter than
        ``D_max`` or ``N_max`` are zero-padded; padded slots are masked
        out by ``diagram_mask`` / ``node_mask``.
        """
        path = Path(path)
        with path.open() as f:
            raw = json.load(f)
        meta = raw.pop("_meta", {})
        edge_vocab, node_vocab, ext_in_id, ext_out_id, vertex_id = _require_v4_meta(
            path, meta,
        )

        # Pre-compute global shape extents.
        per_proc: dict[int, list[dict]] = {}
        d_max = 0
        n_max = 0
        n_ext_max = 0
        for k, v in raw.items():
            pid = int(k)
            if "diagrams" not in v:
                raise ValueError(
                    f"DiagramSet JSON at {path}, proc {pid}: entry has no "
                    f"'diagrams' list. v1 single-diagram entries are no "
                    f"longer supported under schema v4."
                )
            diagrams = v["diagrams"]
            if len(diagrams) == 0:
                raise ValueError(
                    f"DiagramSet JSON at {path}, proc {pid}: 'diagrams' list is empty"
                )
            per_proc[pid] = diagrams
            d_max = max(d_max, len(diagrams))
            for d in diagrams:
                n_max = max(n_max, len(d["node_types"]))
            n_ext_diag0 = sum(
                1 for t in diagrams[0]["node_types"]
                if t in (ext_in_id, ext_out_id)
            )
            n_ext_max = max(n_ext_max, n_ext_diag0)

        missing = [p for p in range(num_processes) if p not in per_proc]
        if missing:
            raise ValueError(
                f"DiagramSet JSON at {path} missing processes {missing}; "
                f"have {sorted(per_proc.keys())}, need 0..{num_processes - 1}."
            )

        return cls._build(
            path=str(path),
            per_proc_entries=per_proc,
            num_processes=num_processes,
            d_max=d_max,
            n_max=n_max,
            n_ext_max=n_ext_max,
            laplacian_pe_dim=laplacian_pe_dim,
            edge_vocab=edge_vocab,
            node_vocab=node_vocab,
            ext_in_id=ext_in_id,
            ext_out_id=ext_out_id,
            vertex_id=vertex_id,
            log_source_descr=f"from {path}",
        )

    @classmethod
    def from_per_process_files(
        cls,
        file_paths: dict[int, Union[str, Path]],
        num_processes: int,
        laplacian_pe_dim: int = 8,
    ) -> "DiagramSet":
        """Load diagrams from one v4 JSON file per process, indexed by global ``proc_id``.

        Mirrors the image-loading pattern: each process's diagrams live in
        its own ``processes/<folder>/diagrams.json`` (written by
        ``data/parton/generate_diagram_jsons.py``). ``file_paths`` maps
        global ``proc_id`` → file path for **loaded** processes only. The
        encoder's buffer always has shape ``(num_processes, D_max, ...)``
        so it can be indexed by the global ``proc_idx`` field in batches;
        unloaded slots are zero-padded with one trivial pad-diagram and
        masked out by ``diagram_mask``.

        Each per-process file carries the complete v4 schema for one
        process (proc-id key ``"0"`` plus ``_meta`` with the global vocab
        — see :meth:`from_json`). All files must agree on
        ``edge_label_vocab_size``, ``node_type_vocab_size``, and the three
        ``*_type_id`` fields; conflicts raise.
        """
        if not file_paths:
            raise ValueError("from_per_process_files: file_paths is empty")

        per_proc_entries: dict[int, dict] = {}
        edge_vocab: Optional[int] = None
        node_vocab: Optional[int] = None
        ext_in_id: Optional[int] = None
        ext_out_id: Optional[int] = None
        vertex_id: Optional[int] = None
        meta_source: Optional[Path] = None
        d_max = 0
        n_max = 0
        n_ext_max = 0
        for pid, raw_path in file_paths.items():
            path = Path(raw_path)
            with path.open() as f:
                blob = json.load(f)
            meta = blob.get("_meta", {})
            ev, nv, ein, eout, vtx = _require_v4_meta(path, meta)
            if edge_vocab is None:
                edge_vocab, node_vocab, ext_in_id, ext_out_id, vertex_id, meta_source = (
                    ev, nv, ein, eout, vtx, path,
                )
            elif (ev, nv, ein, eout, vtx) != (edge_vocab, node_vocab, ext_in_id, ext_out_id, vertex_id):
                raise ValueError(
                    f"vocab / type-id mismatch between {path} (edge={ev}, "
                    f"node={nv}, ext_in={ein}, ext_out={eout}, vtx={vtx}) "
                    f"and {meta_source} (edge={edge_vocab}, node={node_vocab}, "
                    f"ext_in={ext_in_id}, ext_out={ext_out_id}, vtx={vertex_id}). "
                    f"All per-process files must share the global v4 metadata "
                    f"— regenerate them with data/parton/generate_diagram_jsons.py "
                    f"so the labels are consistent."
                )
            entry = blob.get("0")
            if entry is None or "diagrams" not in entry:
                raise ValueError(
                    f"{path}: expected entry under key '0' with 'diagrams' "
                    f"list; got keys {list(blob.keys())}"
                )
            per_proc_entries[int(pid)] = entry["diagrams"]
            d_max = max(d_max, len(entry["diagrams"]))
            for d in entry["diagrams"]:
                n_max = max(n_max, len(d["node_types"]))
            n_ext_diag0 = sum(
                1 for t in entry["diagrams"][0]["node_types"]
                if t in (ein, eout)
            )
            n_ext_max = max(n_ext_max, n_ext_diag0)

        if d_max == 0:
            raise ValueError("no diagrams found across the per-process files")
        assert (edge_vocab is not None and node_vocab is not None
                and ext_in_id is not None and ext_out_id is not None
                and vertex_id is not None)

        oob = [pid for pid in per_proc_entries if pid < 0 or pid >= num_processes]
        if oob:
            raise ValueError(
                f"per-process file proc_ids out of range [0, {num_processes}): "
                f"{sorted(oob)[:10]}"
            )

        return cls._build(
            path=f"<{len(per_proc_entries)} per-process files>",
            per_proc_entries=per_proc_entries,
            num_processes=num_processes,
            d_max=d_max,
            n_max=n_max,
            n_ext_max=n_ext_max,
            laplacian_pe_dim=laplacian_pe_dim,
            edge_vocab=edge_vocab,
            node_vocab=node_vocab,
            ext_in_id=ext_in_id,
            ext_out_id=ext_out_id,
            vertex_id=vertex_id,
            log_source_descr=(
                f"from {len(per_proc_entries)} per-process files "
                f"({num_processes - len(per_proc_entries)} unloaded proc_ids padded)"
            ),
        )

    @classmethod
    def _build(
        cls,
        *,
        path: str,
        per_proc_entries: dict[int, list[dict]],
        num_processes: int,
        d_max: int,
        n_max: int,
        n_ext_max: int,
        laplacian_pe_dim: int,
        edge_vocab: int,
        node_vocab: int,
        ext_in_id: int,
        ext_out_id: int,
        vertex_id: int,
        log_source_descr: str,
    ) -> "DiagramSet":
        """Allocate buffers + populate from a (proc_id → diagrams-list) map."""
        adj_mask      = torch.zeros((num_processes, d_max, n_max, n_max), dtype=torch.bool)
        edge_labels   = torch.zeros((num_processes, d_max, n_max, n_max), dtype=torch.long)
        node_types    = torch.zeros((num_processes, d_max, n_max),         dtype=torch.long)
        node_mask     = torch.zeros((num_processes, d_max, n_max),         dtype=torch.bool)
        laplacian_pe  = torch.zeros((num_processes, d_max, n_max, laplacian_pe_dim), dtype=torch.float32)
        diagram_mask  = torch.zeros((num_processes, d_max),                dtype=torch.bool)
        diagram_count = torch.zeros((num_processes,),                      dtype=torch.long)
        ext_dim = max(n_ext_max, 1)
        external_pdg_per_proc   = torch.zeros((num_processes, ext_dim), dtype=torch.long)
        external_dir_per_proc   = torch.zeros((num_processes, ext_dim), dtype=torch.long)
        external_count_per_proc = torch.zeros((num_processes,),         dtype=torch.long)

        valid_node_types = {ext_in_id, ext_out_id, vertex_id}
        for pid, diagrams in per_proc_entries.items():
            diagram_count[pid] = len(diagrams)
            for d_idx, d in enumerate(diagrams):
                diagram_mask[pid, d_idx] = True
                types = d["node_types"]
                edges = d["edges"]
                n = len(types)
                if n == 0:
                    raise ValueError(f"DiagramSet: proc {pid} diagram {d_idx} has no nodes")
                for t in types:
                    if t not in valid_node_types:
                        raise ValueError(
                            f"proc {pid} diagram {d_idx}: node type {t} not in "
                            f"valid set {{{ext_in_id}, {ext_out_id}, {vertex_id}}} "
                            f"(slot 0 reserved for pad)"
                        )
                tt = torch.tensor(types, dtype=torch.long)
                node_types[pid, d_idx, :n] = tt
                node_mask[pid, d_idx, :n] = True
                for edge in edges:
                    i, j, lbl = int(edge[0]), int(edge[1]), int(edge[2])
                    if not (0 <= i < n and 0 <= j < n):
                        raise ValueError(
                            f"proc {pid} diagram {d_idx}: edge ({i},{j}) "
                            f"out of node range [0, {n})"
                        )
                    if lbl < 0 or lbl >= edge_vocab:
                        raise ValueError(
                            f"proc {pid} diagram {d_idx}: edge label {lbl} "
                            f"outside [0, {edge_vocab}) (raw particle_id; "
                            f"'no edge' is gated by adj_mask, not by a label slot)"
                        )
                    adj_mask[pid, d_idx, i, j] = True
                    adj_mask[pid, d_idx, j, i] = True
                    edge_labels[pid, d_idx, i, j] = lbl
                    edge_labels[pid, d_idx, j, i] = lbl

                pe = _compute_laplacian_pe(
                    adj_mask[pid, d_idx, :n, :n].numpy(), laplacian_pe_dim
                )
                laplacian_pe[pid, d_idx, :n, :] = torch.from_numpy(pe).to(torch.float32)

            ext_pdgs, ext_dirs = _extract_external_pdg_and_direction(
                diagrams[0], ext_in_id=ext_in_id, ext_out_id=ext_out_id,
            )
            n_ext = len(ext_pdgs)
            external_count_per_proc[pid] = n_ext
            external_pdg_per_proc[pid, :n_ext] = torch.tensor(ext_pdgs, dtype=torch.long)
            external_dir_per_proc[pid, :n_ext] = torch.tensor(ext_dirs, dtype=torch.long)

        # external_mask = True where the node is a real external leg (in or out).
        external_mask = (
            (node_types == ext_in_id) | (node_types == ext_out_id)
        ) & node_mask

        LOGGER.info(
            f"Loaded DiagramSet {log_source_descr}: P={num_processes}, D_max={d_max}, "
            f"N_max={n_max}, N_ext_max={n_ext_max}, node_vocab={node_vocab}, "
            f"edge_vocab={edge_vocab}, pe_dim={laplacian_pe_dim}, "
            f"ext_in={ext_in_id} ext_out={ext_out_id} vertex={vertex_id}"
        )
        return cls(
            adj_mask=adj_mask, edge_labels=edge_labels,
            node_types=node_types, node_mask=node_mask,
            external_mask=external_mask,
            laplacian_pe=laplacian_pe,
            diagram_mask=diagram_mask, diagram_count=diagram_count,
            external_pdg_per_proc=external_pdg_per_proc,
            external_dir_per_proc=external_dir_per_proc,
            external_count_per_proc=external_count_per_proc,
            edge_label_vocab_size=edge_vocab,
            node_type_vocab_size=node_vocab,
            external_in_type_id=ext_in_id,
            external_out_type_id=ext_out_id,
            vertex_type_id=vertex_id,
        )


def _compute_laplacian_pe(adj: np.ndarray, k: int) -> np.ndarray:
    """Top-``k`` non-trivial eigenvectors of the normalized graph Laplacian.

    L = I - D^{-1/2} A D^{-1/2}. Drops the smallest eigenvector and returns
    the next ``k``, padded with zeros if the graph has fewer than ``k + 1``
    nodes. Sign-fixed so the largest-magnitude entry of each eigenvector
    is non-negative.
    """
    n = adj.shape[0]
    if n == 0:
        return np.zeros((0, k), dtype=np.float32)
    A = adj.astype(np.float32)
    deg = A.sum(axis=1)
    with np.errstate(divide="ignore"):
        d_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    L = np.eye(n, dtype=np.float32) - (d_inv_sqrt[:, None] * A * d_inv_sqrt[None, :])
    try:
        _eigvals, eigvecs = np.linalg.eigh(L)
    except np.linalg.LinAlgError:
        return np.zeros((n, k), dtype=np.float32)
    out = eigvecs[:, 1:k + 1]
    if out.shape[1] < k:
        pad = np.zeros((n, k - out.shape[1]), dtype=np.float32)
        out = np.concatenate([out, pad], axis=1)
    for c in range(out.shape[1]):
        v = out[:, c]
        if v.size > 0 and v[np.argmax(np.abs(v))] < 0:
            out[:, c] = -v
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

_VALID_MODES = ("pooled", "per_diagram", "pooled_external")
_VALID_EDGE_FEATURE_MODES = ("bias", "bias_kv")


class _GraphTransformerLayer(nn.Module):
    """Multi-head self-attention block over (1+N_max) nodes with edge bias."""
    def __init__(self, hidden_size: int, num_heads: int, dropout: float):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})"
            )
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size)
        self.out = nn.Linear(hidden_size, hidden_size)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, 4 * hidden_size),
            nn.GELU(),
            nn.Linear(4 * hidden_size, hidden_size),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,           # (B, M, H)   B = flattened (process × diagram) batch
        edge_bias: torch.Tensor,   # (B, num_heads, M, M)
        attn_mask: torch.Tensor,   # (B, M) bool, True = real node
        edge_key: torch.Tensor | None = None,    # (B, heads, M, M, head_dim) or None
        edge_value: torch.Tensor | None = None,  # (B, heads, M, M, head_dim) or None
    ) -> torch.Tensor:
        B, M, H = x.shape
        scale = 1.0 / math.sqrt(self.head_dim)
        x_n = self.norm1(x)
        qkv = self.qkv(x_n).reshape(B, M, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                              # (B, heads, M, head_dim)
        scores = (q @ k.transpose(-2, -1)) * scale
        scores = scores + edge_bias
        if edge_key is not None:
            # Edge label as a vector in the keys: query-dependent edge effect on
            # the attention logits (Shaw et al. 2018), scaled like the q·k term.
            scores = scores + torch.einsum("bhmd,bhmnd->bhmn", q, edge_key) * scale
        key_mask = (~attn_mask)[:, None, None, :]                     # (B, 1, 1, M)
        scores = scores.masked_fill(key_mask, float("-inf"))
        attn = scores.softmax(dim=-1)
        attn = self.drop(attn)
        out = attn @ v                                               # (B, heads, M, head_dim)
        if edge_value is not None:
            # Edge label as a vector in the values: the exchanged-particle
            # identity is aggregated into node content (the GINEConv analog).
            out = out + torch.einsum("bhmn,bhmnd->bhmd", attn, edge_value)
        out = out.transpose(1, 2).reshape(B, M, H)
        out = self.out(out)
        x = x + self.drop(out)
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class DiagramEncoder(nn.Module):
    """Per-process Feynman-diagram encoder.

    The same Graph Transformer backbone is shared by all modes; only the
    pooling/identity head and the CLS-row attention restriction differ:

    * ``mode="pooled"``          → :meth:`_encode_pooled` returns ``(K, H)``
      via attention pooling over diagrams with one shared learnable query
      (masked by ``diagram_mask``). Forward injects at ``proc_pos_*``.
    * ``mode="per_diagram"``     → :meth:`_encode_per_diagram_cls` returns
      ``(K, D_max, H)`` (identity head). Forward injects at
      ``(diag_pos_0, diag_pos_1)`` indexed by ``(idx, sub_idx)``.
    * ``mode="pooled_external"`` → bypasses the GNN entirely. Encodes
      each process as an attention-pooled set of
      ``(particle_id, incoming_or_outgoing)`` pairs (one entry per
      initial / final-state particle); no internal vertices, no
      propagators, no graph topology. Returns ``(K, H)``. Forward injects
      at ``proc_pos_*``.

    ``K`` is the number of unique proc-ids actually referenced by the
    batch — typically tiny next to the registry size ``P``.

    Empty-row safety: if any referenced ``pid`` has zero real diagrams
    (``pooled`` / ``per_diagram``) or zero external particles
    (``pooled_external``), the encoder raises loud rather than returning
    a silent zero vector. See the fail-loud config rule.
    """
    def __init__(
        self,
        diagrams: DiagramSet,
        hidden_size: int,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.0,
        mode: str = "pooled",
        edge_feature_mode: str = "bias",
    ) -> None:
        super().__init__()
        if mode not in _VALID_MODES:
            raise ValueError(
                f"DiagramEncoder mode={mode!r} not recognised. "
                f"Valid modes: {list(_VALID_MODES)}."
            )
        if edge_feature_mode not in _VALID_EDGE_FEATURE_MODES:
            raise ValueError(
                f"DiagramEncoder edge_feature_mode={edge_feature_mode!r} not "
                f"recognised. Valid: {list(_VALID_EDGE_FEATURE_MODES)}."
            )
        self.mode = mode
        self.edge_feature_mode = edge_feature_mode
        self.hidden_size = hidden_size
        self.num_processes = diagrams.num_processes
        self.d_max = diagrams.d_max
        self.n_max = diagrams.n_max
        self.pe_dim = diagrams.pe_dim
        self.num_heads = num_heads

        # Diagram inputs (non-trainable; persistent=False keeps state_dict clean —
        # diagrams reload from disk at construction time on resume).
        self.register_buffer("adj_mask",      diagrams.adj_mask,      persistent=False)
        self.register_buffer("edge_labels",   diagrams.edge_labels,   persistent=False)
        self.register_buffer("node_types",    diagrams.node_types,    persistent=False)
        self.register_buffer("node_mask",     diagrams.node_mask,     persistent=False)
        self.register_buffer("laplacian_pe",  diagrams.laplacian_pe,  persistent=False)
        self.register_buffer("diagram_mask",  diagrams.diagram_mask,  persistent=False)
        # Per-process external-particle summary for the pooled_external mode.
        self.register_buffer(
            "external_pdg_per_proc",   diagrams.external_pdg_per_proc,   persistent=False,
        )
        self.register_buffer(
            "external_dir_per_proc",   diagrams.external_dir_per_proc,   persistent=False,
        )
        self.register_buffer(
            "external_count_per_proc", diagrams.external_count_per_proc, persistent=False,
        )
        self.external_in_type_id  = int(diagrams.external_in_type_id)
        self.external_out_type_id = int(diagrams.external_out_type_id)
        self.vertex_type_id       = int(diagrams.vertex_type_id)

        # Trainable encoder (used by pooled / per_diagram modes; cheap to
        # always construct). Under v4 the edge-label vocab equals
        # num_particles (no reserved "no edge" slot); non-edges are
        # gated by ``adj_mask`` in :meth:`_encode_per_diagram_cls`.
        # node_type_embed keeps the reserved pad row 0 (for padded
        # nodes in shorter-than-N_max diagrams).
        self.node_type_embed = nn.Embedding(diagrams.node_type_vocab_size, hidden_size)
        self.pe_proj = nn.Linear(self.pe_dim, hidden_size)
        self.edge_label_bias = nn.Embedding(diagrams.edge_label_vocab_size, num_heads)
        # edge_feature_mode == "bias_kv": the edge label also enters the
        # attention keys and values as a full hidden-size vector (shared across
        # layers, like edge_label_bias). Zero-initialised so the K/V terms
        # contribute nothing at initialization — the edge-content signal is
        # learned from zero. The RNG state is snapshotted and restored around
        # the table creation so that constructing (and discarding via zero_)
        # these embeddings does NOT perturb the random draws of any
        # subsequently-initialised module: a "bias_kv" model's shared
        # parameters then init bit-identically to a "bias" model with the same
        # seed, so a "bias" vs "bias_kv" A/B differs only by the new mechanism.
        if edge_feature_mode == "bias_kv":
            rng_state = torch.get_rng_state()
            self.edge_key_embed = nn.Embedding(diagrams.edge_label_vocab_size, hidden_size)
            self.edge_val_embed = nn.Embedding(diagrams.edge_label_vocab_size, hidden_size)
            nn.init.zeros_(self.edge_key_embed.weight)
            nn.init.zeros_(self.edge_val_embed.weight)
            torch.set_rng_state(rng_state)
        self.cls_token = nn.Parameter(torch.zeros(hidden_size))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.layers = nn.ModuleList([
            _GraphTransformerLayer(hidden_size, num_heads, dropout)
            for _ in range(num_layers)
        ])
        self.norm_out = nn.LayerNorm(hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

        # Pooling head (used only in "pooled" mode; cheap to always carry).
        # Shared learnable query attends over the D-axis CLS readouts.
        self.pool_query = nn.Parameter(torch.zeros(hidden_size))
        nn.init.trunc_normal_(self.pool_query, std=0.02)

        # pooled_external mode: small set encoder over (particle_id, in/out)
        # per-process external particles. Independent from the GNN body.
        # PDG vocab = num_particles (no reserved pad row); pad slots in
        # ``external_pdg_per_proc`` are gated via ``external_count_per_proc``
        # at forward time. Direction vocab: {0=pad, 1=incoming, 2=outgoing}.
        self.external_pdg_embed = nn.Embedding(
            diagrams.edge_label_vocab_size, hidden_size,
        )
        self.external_dir_embed = nn.Embedding(3, hidden_size)
        with torch.no_grad():
            self.external_dir_embed.weight[0].zero_()        # pad row (dir-axis only)
        self.external_set_norm = nn.LayerNorm(hidden_size)
        self.external_pool_query = nn.Parameter(torch.zeros(hidden_size))
        nn.init.trunc_normal_(self.external_pool_query, std=0.02)
        self.external_out_proj = nn.Linear(hidden_size, hidden_size)

    # -------------------------------------------------------------------
    # Shared GNN body
    # -------------------------------------------------------------------
    def _encode_per_diagram_cls(self, pids: torch.Tensor) -> torch.Tensor:
        """Run the GNN over ``(K, D_max)`` diagrams in parallel.

        ``pids`` is a 1D tensor of process ids to encode (length ``K``).
        Returns CLS readouts of shape ``(K, D_max, H)``. Restricting to a
        sparse ``pids`` set rather than the full ``P`` keeps the encoder
        from doing pure-waste work on the (potentially thousands of)
        unloaded / unused proc-id slots, and avoids feeding all-zero
        padded inputs through LayerNorm — both pure memory and a
        defensible-against-numerical-edge-case property.
        """
        target_dtype = self.node_type_embed.weight.dtype
        K, D, N = int(pids.numel()), self.d_max, self.n_max
        M = N + 1
        B = K * D

        node_types   = self.node_types  [pids]                          # (K, D, N)
        node_mask    = self.node_mask   [pids]                          # (K, D, N)
        adj_mask     = self.adj_mask    [pids]                          # (K, D, N, N) bool
        edge_labels  = self.edge_labels [pids]                          # (K, D, N, N)
        laplacian_pe = self.laplacian_pe[pids]                          # (K, D, N, pe_dim)

        node_feats = self.node_type_embed(node_types)                   # (K, D, N, H)
        node_feats = node_feats + self.pe_proj(laplacian_pe.to(target_dtype))
        node_feats = node_feats * node_mask.unsqueeze(-1).to(target_dtype)
        node_feats = node_feats.reshape(B, N, self.hidden_size)

        cls = self.cls_token.to(target_dtype).expand(B, 1, self.hidden_size)
        x = torch.cat([cls, node_feats], dim=1)                         # (B, M, H)

        node_mask_flat = node_mask.reshape(B, N)
        attn_mask = torch.cat([
            torch.ones((B, 1), dtype=torch.bool, device=node_mask_flat.device),
            node_mask_flat,
        ], dim=1)                                                       # (B, M)

        # edge_labels stores raw particle_id; non-edge slots happen to be 0
        # (torch.zeros default in the buffer), which under v4 is the
        # particle_id for "u". We must NOT let those phantom labels
        # contribute to the bias, so multiply by adj_mask before the
        # heads-axis permute. Real-edge positions are gated by the
        # particle-specific embedding row as usual.
        edge_bias_nodes = self.edge_label_bias(edge_labels).to(target_dtype)  # (K, D, N, N, heads)
        edge_bias_nodes = edge_bias_nodes * adj_mask.unsqueeze(-1).to(target_dtype)
        edge_bias_nodes = edge_bias_nodes.permute(0, 1, 4, 2, 3).reshape(
            B, self.num_heads, N, N
        )
        edge_bias = x.new_zeros((B, self.num_heads, M, M))
        edge_bias[:, :, 1:, 1:] = edge_bias_nodes

        # edge_feature_mode == "bias_kv": the edge label also enters the keys
        # and values as a full vector. Same adj_mask gating as the scalar bias
        # (phantom particle-id-0 non-edges zeroed) and the same [1:, 1:] offset
        # so the CLS row/col carry no edge (they stay zero). Shared across all
        # layers. head_dim axis is split out per head.
        edge_key = edge_value = None
        if self.edge_feature_mode == "bias_kv":
            adj_g = adj_mask.unsqueeze(-1).to(target_dtype)             # (K, D, N, N, 1)
            head_dim = self.hidden_size // self.num_heads

            def _edge_kv(embed):
                feats = embed(edge_labels).to(target_dtype)            # (K, D, N, N, H)
                feats = feats * adj_g
                feats = feats.reshape(K, D, N, N, self.num_heads, head_dim)
                feats = feats.permute(0, 1, 4, 2, 3, 5).reshape(
                    B, self.num_heads, N, N, head_dim
                )
                full = x.new_zeros((B, self.num_heads, M, M, head_dim))
                full[:, :, 1:, 1:, :] = feats
                return full

            edge_key = _edge_kv(self.edge_key_embed)
            edge_value = _edge_kv(self.edge_val_embed)

        for layer in self.layers:
            x = layer(
                x, edge_bias=edge_bias, attn_mask=attn_mask,
                edge_key=edge_key, edge_value=edge_value,
            )

        cls_out = self.norm_out(x[:, 0, :])                             # (B, H)
        cls_out = self.out_proj(cls_out)
        return cls_out.reshape(K, D, self.hidden_size)

    # -------------------------------------------------------------------
    # Mode-specific heads
    # -------------------------------------------------------------------
    def _encode_pooled(self, pids: torch.Tensor) -> torch.Tensor:
        """Attention-pool the per-diagram CLS readouts to ``(K, H)``.

        Raises if any referenced ``pid`` has zero real diagrams
        (``diagram_mask[pid].any() == False``) — that would otherwise
        produce a silent zero vector via an all-``-inf`` softmax, and is
        almost always a misconfigured run (missing per-process
        ``diagrams.json`` for a loaded process).
        """
        diagram_mask = self.diagram_mask[pids]                          # (K, D)
        empty_rows = (~diagram_mask.any(dim=-1)).nonzero(as_tuple=False).flatten()
        if empty_rows.numel() > 0:
            bad = pids[empty_rows].tolist()
            raise ValueError(
                f"DiagramEncoder(mode='pooled'): proc_ids {bad} have zero "
                f"diagrams loaded — every pid referenced by the batch must "
                f"have at least one entry in the DiagramSet. Check that "
                f"data/parton/processes/<folder>/diagrams.json exists for "
                f"every loaded process."
            )
        per_diag = self._encode_per_diagram_cls(pids)                   # (K, D, H)
        target_dtype = per_diag.dtype
        logits = (per_diag * self.pool_query.to(target_dtype)).sum(dim=-1)
        logits = logits / math.sqrt(self.hidden_size)                   # (K, D)
        logits = logits.masked_fill(~diagram_mask, float("-inf"))
        weights = logits.softmax(dim=-1).unsqueeze(-1)                  # (K, D, 1)
        return (per_diag * weights).sum(dim=1)                          # (K, H)

    def _encode_pooled_external(self, pids: torch.Tensor) -> torch.Tensor:
        """Attention-pool the per-process external-particle set to ``(K, H)``.

        Each external is embedded as
        ``external_pdg_embed(particle_id) + external_dir_embed(direction)``,
        where ``direction`` is 1=incoming or 2=outgoing. The encoder has
        no access to internal vertices, propagators, or graph topology.

        Raises if any referenced ``pid`` has zero externals (would
        otherwise yield a silent zero via all-``-inf`` softmax — almost
        always a misconfigured run against a synthetic-empty DiagramSet
        or a missing per-process diagrams file).
        """
        target_dtype = self.external_pdg_embed.weight.dtype
        ext_pdg  = self.external_pdg_per_proc[pids]                     # (K, N_ext_max)
        ext_dir  = self.external_dir_per_proc[pids]                     # (K, N_ext_max)
        # Under v4 the PDG label is the raw particle_id (0 = "u" is a
        # legitimate value), so ``ext_pdg != 0`` is no longer a valid
        # pad detector. Derive the mask from the per-proc count instead;
        # the converter packs real externals into slots [0:count].
        ext_counts = self.external_count_per_proc[pids]                 # (K,)
        N_ext_max = ext_pdg.shape[1]
        positions = torch.arange(N_ext_max, device=ext_pdg.device)      # (N_ext_max,)
        ext_mask = positions.unsqueeze(0) < ext_counts.unsqueeze(1)     # (K, N_ext_max) bool

        empty_rows = (~ext_mask.any(dim=-1)).nonzero(as_tuple=False).flatten()
        if empty_rows.numel() > 0:
            bad = pids[empty_rows].tolist()
            raise ValueError(
                f"DiagramEncoder(mode='pooled_external'): proc_ids {bad} "
                f"have zero externals — every pid referenced by the batch "
                f"must have at least one external_pdg_per_proc entry. Check "
                f"that data/parton/processes/<folder>/diagrams.json exists "
                f"and the converter ran at schema v4."
            )

        feat = self.external_pdg_embed(ext_pdg).to(target_dtype)
        feat = feat + self.external_dir_embed(ext_dir).to(target_dtype)
        feat = feat * ext_mask.unsqueeze(-1).to(target_dtype)           # (K, N, H)

        logits = (feat * self.external_pool_query.to(target_dtype)).sum(dim=-1)
        logits = logits / math.sqrt(self.hidden_size)                   # (K, N)
        logits = logits.masked_fill(~ext_mask, float("-inf"))
        weights = logits.softmax(dim=-1).unsqueeze(-1)                  # (K, N, 1)
        pooled = (feat * weights).sum(dim=1)                            # (K, H)
        return self.external_out_proj(self.external_set_norm(pooled))   # (K, H)

    # -------------------------------------------------------------------
    # Public forward (dispatches by mode)
    # -------------------------------------------------------------------
    def forward(
        self,
        inputs_embeds: torch.Tensor,
        idx: Optional[torch.Tensor] = None,
        positions: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        sub_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Add the diagram contribution to ``inputs_embeds`` at ``positions``.

        No-op when ``idx`` or ``positions`` is ``None`` / empty.

        In ``pooled`` mode: ``idx`` is ``proc_idx``; ``sub_idx`` is ignored.
        In ``per_diagram`` mode: ``idx`` is ``diag_proc_idx``; ``sub_idx``
        is ``diag_subidx`` (which diagram within the process, 0..D_max-1).
        Both arrays must be the same length as ``positions[0]``.

        The GNN is run only on the unique proc-ids actually referenced by
        ``idx``. With a full registry of ~1500 procs but only a handful
        loaded per run, this turns a ``P*D_max`` forward into a
        ``K*D_max`` one (``K`` = number of unique procs in the batch) —
        the activation memory and FLOPs scale with what the batch needs,
        not with the registry size.
        """
        if positions is None or idx is None:
            return inputs_embeds
        if positions[0] is None or positions[0].numel() == 0:
            return inputs_embeds

        unique_pids, inverse = torch.unique(idx, return_inverse=True)
        if self.mode == "pooled":
            encoded = self._encode_pooled(unique_pids)                  # (K, H)
            embd = encoded[inverse]                                     # (n_slots, H)
        elif self.mode == "pooled_external":
            encoded = self._encode_pooled_external(unique_pids)         # (K, H)
            embd = encoded[inverse]                                     # (n_slots, H)
        elif self.mode == "per_diagram":
            if sub_idx is None:
                raise ValueError(
                    "DiagramEncoder(mode='per_diagram').forward requires sub_idx "
                    "(diag_subidx, which diagram within the process); got None."
                )
            # Empty-row guard mirrors _encode_pooled — without it a per_diagram
            # batch that references a pid with no diagrams would silently read
            # zero-padded CLS readouts.
            diag_mask_subset = self.diagram_mask[unique_pids]            # (K, D_max)
            empty_rows = (~diag_mask_subset.any(dim=-1)).nonzero(as_tuple=False).flatten()
            if empty_rows.numel() > 0:
                bad = unique_pids[empty_rows].tolist()
                raise ValueError(
                    f"DiagramEncoder(mode='per_diagram'): proc_ids {bad} have "
                    f"zero diagrams loaded — check that "
                    f"data/parton/processes/<folder>/diagrams.json exists for "
                    f"every loaded process."
                )
            encoded = self._encode_per_diagram_cls(unique_pids)         # (K, D_max, H)
            embd = encoded[inverse, sub_idx]                            # (n_slots, H)
        else:
            raise ValueError(
                f"DiagramEncoder.forward: unhandled mode={self.mode!r}; "
                f"valid modes are {list(_VALID_MODES)}."
            )

        embd = embd.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        return inputs_embeds.index_put(positions, embd, accumulate=True)
