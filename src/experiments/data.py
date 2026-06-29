"""
Base data-management class for the JetLLM framework.

This module defines ``BaseData``, the abstract base class responsible for:

    - Loading raw physics event data from disk
    - Preprocessing (coordinate transforms, normalization)
    - Creating PyTorch DataLoaders for training, validation, and testing
    - Reverting preprocessing so evaluation can work on physical four-momenta
    - Injecting generated (sampled) events for comparison with truth data

It also provides ``EventConcatDataset``, a lightweight concatenation wrapper
that merges per-process datasets into a single PyTorch Dataset while keeping
track of which sub-dataset each sample belongs to.

Concrete subclasses (e.g. ``PartonData``) implement the abstract methods for
their specific data format and preprocessing pipeline.
"""

from __future__ import annotations

import gc
import math

from typing import Optional

import torch
from omegaconf import OmegaConf
import bisect
from torch.utils.data import Dataset, DataLoader

from src.utils.logger import LOGGER

from src.experiments.dataset import BaseDataset
from src.utils.coordinates import BaseCoordinates

class BaseData:
    """Abstract base class for loading, preprocessing, and serving physics event data.

    The data lifecycle follows this pattern:
        1. ``load_and_preprocess`` -- read raw data, apply coordinate transforms
        2. ``setup_normalization`` / ``normalize`` -- compute and apply normalization
        3. ``create_dataloaders`` -- wrap data in PyTorch DataLoaders for training
        4. (after training) ``recover_raw_data`` -- revert to physical four-momenta
        5. ``add_generated_data`` -- inject model-sampled events for evaluation

    Data is stored in two dicts:
        - ``self.raw``  : four-momentum representation (physical units)
        - ``self.prepd`` : preprocessed representation (normalized, transformed)

    Each dict maps a split name ('trn', 'val', 'tst', 'gen') to a list of
    tensors, one per physics process.
    """

    def __init__(
        self,
        cfg: OmegaConf,
        coordinates: BaseCoordinates,
        dtype: torch.dtype,
    ):
        self.cfg = cfg
        self.coordinates = coordinates
        self.dtype = dtype

        self.datasets: list[BaseDataset] = []  # One BaseDataset per physics process

        # raw[split][iproc] = four-momenta tensor; prepd[split][iproc] = preprocessed tensor
        self.raw: dict[str, list] = {}
        self.prepd: dict[str, list] = {}

        self.is_fourmomentum = False   # True after data has been converted back to four-momenta
        self.normalized = False        # True while normalization is applied

        self.train_loader: Optional[DataLoader] = None
        self.val_loader: Optional[DataLoader] = None

        # Number of independent (noise, t) draws per event emitted by the
        # collate for full-phase multi-noise CFM. Read live by the collate;
        # mutated by the experiment at phase transitions. Default 1 keeps the
        # legacy single-draw (xt, t, cfm_labels) emission path.
        self.full_noise_repeats: int = 1

    @torch.no_grad()
    def load_and_preprocess(self, **kwargs):
        """Load raw data from disk and apply coordinate transforms.
        Must be implemented by subclasses."""
        raise NotImplementedError()

    @torch.no_grad()
    def setup_normalization(self):
        """Compute normalization statistics (mean, std) from training data.
        Must be implemented by subclasses."""
        raise NotImplementedError()

    @torch.no_grad()
    def normalize(self):
        """Apply normalization to all data splits using precomputed statistics.
        Must be implemented by subclasses."""
        raise NotImplementedError()

    @torch.no_grad()
    def revert_normalization(self):
        """Undo normalization, restoring data to coordinate-transformed (but
        un-normalized) representation.  Must be implemented by subclasses."""
        raise NotImplementedError()

    @torch.no_grad()
    def to_fourmomenta(self):
        """Convert preprocessed data back to physical four-momenta (E, px, py, pz).
        Must be implemented by subclasses."""
        raise NotImplementedError()

    @torch.no_grad()
    def add_generated_data(self, gen_data: list[torch.FloatTensor]):
        """Inject model-generated samples, denormalize them, and convert to
        four-momenta so they can be compared with truth data.
        Must be implemented by subclasses."""
        raise NotImplementedError

    @torch.no_grad()
    def recover_raw_data(self):
        """Revert all stored data to raw four-momenta numpy arrays for evaluation
        and plotting.  Must be implemented by subclasses."""
        raise NotImplementedError()

    def init_static_data(self, **kwargs):
        """Initialize any static (non-event) data needed by the model, such as
        process-conditional tokens or attention masks.
        Must be implemented by subclasses."""
        raise NotImplementedError()
    
    def _get_concat_train_dataset(self) -> EventConcatDataset:
        return EventConcatDataset([
            ds for ds in (ds.get_train_dataset() for ds in self.datasets
                          if not getattr(ds, 'is_finetune_excluded', False))
            if len(ds) > 0
        ])

    def _get_concat_val_dataset(self) -> EventConcatDataset:
        return EventConcatDataset([
            ds for ds in (ds.get_val_dataset() for ds in self.datasets
                          if not getattr(ds, 'is_finetune_excluded', False))
            if len(ds) > 0
        ])

    def _get_concat_test_dataset(self) -> EventConcatDataset:
        """Concatenate all per-process test datasets into one."""
        return EventConcatDataset([ds for ds in (ds.get_test_dataset() for ds in self.datasets) if len(ds) > 0])

    def _get_collate_fct(self, **kwargs):
        """Return a collate function for the DataLoader.
        Must be implemented by subclasses (e.g. to handle flat-packing)."""
        raise NotImplementedError()

    def create_dataloaders(self, **kwargs):
        """Build train and validation DataLoaders from the preprocessed datasets.
        Must be implemented by subclasses."""
        raise NotImplementedError()

    # ------------------------------------------------------------------
    # Prefix-KV cache helpers (used by the replacement fast path).
    #
    # All three methods only touch ``self.datasets`` (each entry's
    # ``static_data`` template) and ``self._get_collate_fct`` — both of
    # which every concrete data class implements — so the helpers live
    # here on the base and are inherited by every concrete data class
    # (e.g. ``PartonData``).
    # ------------------------------------------------------------------

    def dataset_by_proc_id(self, proc_id: int) -> "BaseDataset":
        """Return the loaded dataset whose ``proc_id`` matches.

        ``proc_id`` is the canonical, registry-assigned process identifier
        carried on every batch as ``batch["proc_idx"]`` (see
        ``gen_static_data.py``). Use this in preference to
        ``self.datasets[iproc]`` whenever an identifier crosses a function
        boundary — positional indices into ``self.datasets`` agree with
        ``cfg.data.procs.items()`` order today, but the moment any caller
        passes through a filtered list (e.g. ``_get_concat_val_dataset``)
        the position no longer means the same thing.

        Raises ``ValueError`` when no loaded dataset has the requested id.
        """
        for ds in self.datasets:
            if int(getattr(ds, "proc_id", -1)) == int(proc_id):
                return ds
        known = sorted(int(ds.proc_id) for ds in self.datasets if getattr(ds, "proc_id", None) is not None)
        raise ValueError(
            f"dataset_by_proc_id: no loaded dataset has proc_id={int(proc_id)}. "
            f"Known proc_ids: {known}."
        )

    def proc_id_to_iproc(self, proc_id: int) -> int:
        """Translate a global ``proc_id`` to a position in ``self.datasets``.

        Only intended for indexing into legacy lockstep lists kept in the
        same order as ``self.datasets`` (e.g. ``self.means``, ``self.stds``,
        ``self.raw[split]``, ``self.prepd[split]``, ``exp.classifiers``).
        Translate once at the top of the function that needs positional
        access; do not propagate the resulting ``iproc`` across function
        boundaries.

        Raises ``ValueError`` when no loaded dataset has the requested id.
        """
        for iproc, ds in enumerate(self.datasets):
            if int(getattr(ds, "proc_id", -1)) == int(proc_id):
                return iproc
        known = sorted(int(ds.proc_id) for ds in self.datasets if getattr(ds, "proc_id", None) is not None)
        raise ValueError(
            f"proc_id_to_iproc: no loaded dataset has proc_id={int(proc_id)}. "
            f"Known proc_ids: {known}."
        )

    def active_proc_ids(self) -> list[int]:
        """Return the ``proc_id`` of every loaded dataset, in datasets order.

        This is the canonical identifier list for this run. Iterate it in
        sample/eval/plot loops instead of ``enumerate(cfg.data.procs)``;
        positional ``iproc`` then never crosses a function boundary.
        """
        return [int(ds.proc_id) for ds in self.datasets if getattr(ds, "proc_id", None) is not None]

    def get_proc_id_to_name(self) -> dict[int, str]:
        """Return ``{proc_id: human_readable_name}`` for every loaded dataset.

        Used to label per-process logger files (``logs/processes/{name}.log``)
        with a name that matches the one used elsewhere in the framework
        (``cfg.data.procs`` keys at training time, ``proc_str`` for parton).
        Falls back to the ``cfg.data.procs`` key in enumeration order, then
        to ``str(proc_id)`` if nothing else is available.
        """
        out: dict[int, str] = {}
        try:
            proc_keys = list(self.cfg.data.procs.keys())
        except Exception:
            proc_keys = []
        for iproc, ds in enumerate(self.datasets):
            proc_id = getattr(ds, "proc_id", None)
            if proc_id is None:
                continue
            proc_id = int(proc_id)
            # Prefer the cfg key (e.g. "bb_bb") over ``proc_str`` (verbose
            # human-readable, often contains spaces/brackets) so the per-
            # process log filename stays short and stable.
            name = (
                proc_keys[iproc] if iproc < len(proc_keys) else None
            ) or getattr(ds, "proc_str", None)
            out[proc_id] = str(name) if name is not None else str(proc_id)
        return out

    def get_prefix_lengths_per_process(
        self,
        special_token: str = "event_start",
        *,
        model: torch.nn.Module | None = None,
    ) -> dict[int, int]:
        """Return ``{proc_idx: safe_prefix_len}`` for each per-process static input.

        Two classes of constraints bound the cut:

        **Always-on (physical)**: the suffix forward must read hidden
        states at every ``pred_pos_1`` and embed momenta at every
        ``momenta_pos_1``. So the cut is at most
        ``min(pred_pos_1.min(), momenta_pos_1.min())``.

        **Trainability-derived** (when ``model`` is supplied): for
        every upstream module M whose parameters are trainable in the
        current phase, the cached prefix K/V is only valid up to M's
        earliest injection position — cache entries past that point
        go stale the instant the optimizer moves M's weights. So the
        cut is additionally bounded by
        ``min(first_touch(M) for M trainable upstream)``.

        The final cut is the min over both. When ``model`` is ``None``
        (back-compat), only the always-on constraints apply.

        Raises ``RuntimeError`` when:

        - an upstream module that spans the full sequence (transformer
          layers / rotary / ``embed_tokens`` / ViT) is trainable;
        - the computed ``safe_prefix_len`` is 0 for any process.

        ``special_token`` is kept as a parameter for back-compat but no
        longer determines the cut.
        """
        from src.utils.logger import LOGGER as _LG
        from src.utils.logger import get_component_logger as _get_proc_log

        trainable = None
        if model is not None:
            from src.utils.helpers import (
                upstream_trainable_modules,
                _UPSTREAM_MODULE_TO_POS_KEY,
            )
            trainable = upstream_trainable_modules(model)
            if trainable["force_zero"]:
                raise RuntimeError(
                    "prefix KV cache requires all always-on-sequence "
                    "upstream modules to be frozen, but these have "
                    f"requires_grad=True: {trainable['force_zero']}. "
                    "Either freeze them or set use_prefix_kv_cache=false."
                )

        # *_pos_1 keys that are NOT per-special-token — used to isolate
        # the dynamic special_token_embds first_touch scan.
        _BUILTIN_POS_KEYS = frozenset({
            "pred_pos_1", "momenta_pos_1", "proc_pos_1", "type_pos_1",
        })

        proc_id_to_name = self.get_proc_id_to_name()
        out: dict[int, int] = {}
        for ds in self.datasets:
            # Key on the dataset's *globally unique* proc_id, not the
            # local enumerate() index. The trainer looks up the cache
            # using the ``proc_idx`` field carried in each batch, which
            # is the dataset's ``self.proc_id`` — those two numberings
            # are not always the same (parton-level processes use a
            # registry-assigned ID).
            proc_id = getattr(ds, "proc_id", None)
            if proc_id is None:
                continue
            sd = getattr(ds, "static_data", None)
            if sd is None:
                continue
            data = getattr(sd, "data", sd)
            if not isinstance(data, dict):
                continue

            candidates: list[int] = []
            reasons: list[str] = []
            for key in ("pred_pos_1", "momenta_pos_1"):
                pos1 = data.get(key)
                if torch.is_tensor(pos1) and pos1.numel() > 0:
                    candidates.append(int(pos1.min().item()))
                    reasons.append(key)

            # Trainability-derived candidates: each trainable custom
            # upstream module M contributes its earliest injection
            # position. Without this pass the cache goes stale on step
            # 1 for any upstream-trainable module that writes inside
            # the always-on cut.
            if trainable is not None:
                from src.utils.helpers import _UPSTREAM_MODULE_TO_POS_KEY
                for mod_name in trainable["custom"]:
                    pos_key = _UPSTREAM_MODULE_TO_POS_KEY[mod_name]
                    # diagram_encoder: per_diagram mode injects at
                    # diag_pos_1 (before event_start); pooled mode
                    # co-locates at proc_pos_1. The dict's default is
                    # proc_pos_1; override here when the model is in
                    # per_diagram mode so the cache cut lands before
                    # the first <|diagram|> slot.
                    if mod_name == "diagram_encoder":
                        diag_enc = getattr(model, "diagram_encoder", None)
                        if diag_enc is not None and getattr(diag_enc, "mode", None) == "per_diagram":
                            pos_key = "diag_pos_1"
                    if pos_key is None:
                        # special_token_embds: one injection per
                        # special token, so first_touch is the min
                        # over every non-builtin *_pos_1 key.
                        for k, v in data.items():
                            if (
                                k.endswith("_pos_1")
                                and k not in _BUILTIN_POS_KEYS
                                and torch.is_tensor(v)
                                and v.numel() > 0
                            ):
                                candidates.append(int(v.min().item()))
                                reasons.append(f"{mod_name}:{k}")
                    else:
                        pos1 = data.get(pos_key)
                        if torch.is_tensor(pos1) and pos1.numel() > 0:
                            candidates.append(int(pos1.min().item()))
                            reasons.append(f"{mod_name}:{pos_key}")

            if not candidates:
                continue
            seq_len = data.get("input_ids").numel() if torch.is_tensor(data.get("input_ids")) else -1
            cand_min = int(min(candidates))
            winner = reasons[candidates.index(cand_min)]
            proc_name = proc_id_to_name.get(int(proc_id))
            log = _get_proc_log("process", proc_name) if proc_name else _LG
            log.info(
                f"[prefix_lens] proc_id={int(proc_id)} seq_len={seq_len} "
                f"safe_prefix_len={cand_min} (forced_by={winner}) "
                f"candidates={list(zip(reasons, candidates))}"
            )
            if cand_min == 0 and trainable is not None:
                raise RuntimeError(
                    f"prefix KV cache safe_prefix_len=0 for proc_id="
                    f"{int(proc_id)} ({proc_name}); forced by {winner}. "
                    "Either freeze that upstream module, move its "
                    "injection positions past position 0, or set "
                    "use_prefix_kv_cache=false."
                )
            out[int(proc_id)] = cand_min
        return out

    def get_prefix_kwargs_per_process(
        self, model, prefix_lens: dict[int, int]
    ) -> dict[int, dict[str, torch.Tensor]]:
        """Return ``{proc_id: kwargs}`` where ``kwargs`` is the complete set
        of tensors needed to populate this backbone's prefix-KV cache.

        Delegates construction to ``model.build_prefix_kwargs``: the model
        forward is the only authority on what its prefix phase requires
        (special-token / process / type embedding positions, images,
        etc.). Callers (``experiment._build_prefix_kv_cache_for_head``
        and ``_setup_prefix_kv_cache_phase``) feed this dict straight to
        ``build_prefix_kv_cache`` so the cache is populated with every
        position-indexed embedding the model injects in the prefix
        region.
        """
        out: dict[int, dict[str, torch.Tensor]] = {}
        for ds in self.datasets:
            proc_id = getattr(ds, "proc_id", None)
            if proc_id is None:
                continue
            proc_id = int(proc_id)
            if proc_id not in prefix_lens:
                continue
            sd = getattr(ds, "static_data", None)
            if sd is None:
                continue
            data = getattr(sd, "data", sd)
            if not isinstance(data, dict):
                continue
            out[proc_id] = model.build_prefix_kwargs(data, int(prefix_lens[proc_id]))
        return out

    def _get_collate_fct_suffix_only(
        self,
        *,
        pad_token_id: int,
        special_tokens_id: dict,
        vector_embd_config,
        rotation_augmentation: bool,
        pad_sequence: bool,
        prefix_kv_cache,
        **kwargs,
    ):
        """Build a collate that emits **suffix-only packed-varlen** tensors
        plus three lightweight markers the main process uses to attach
        the per-layer prefix KV tensors needed by
        :func:`_prefix_packed_flash_attention_forward`.

        During a prefix-cached phase each dataset's ``static_data`` is
        a :class:`SuffixStaticData` — pre-sliced, pre-filtered, pre-
        renumbered to the suffix region (swapped in at phase-enter by
        :meth:`BaseExperiment._install_suffix_only_loaders`). The base
        collate therefore operates on suffix-only samples directly and
        emits a ``(1, ΣS_i)`` packed batch. This wrapper only needs to:

        1. Read each event's ``proc_id`` (scalar, injected by
           ``DatasetWrapper``) and validate it against the cache (early
           failure on misconfigured ``cfg.data.procs``).
        2. Derive ``suffix_lens_per_event`` from the base collate's
           ``cu_seqlens`` (the base batch is already suffix-shaped, so
           ``S_i = L_i``).
        3. Drop the full-seq ``cu_seqlens`` / ``max_seqlen`` so the
           attention dispatcher routes through the prefix-cache branch.
        4. Emit ``proc_idx_per_event_for_prefix`` /
           ``suffix_lens_per_event_for_prefix`` /
           ``single_process_for_prefix`` markers (<1 KB / batch). The
           main-side helper
           :func:`src.networks.prefix_kv_cache.attach_prefix_kv_to_batch`
           resolves these into the prefix K/V plus asymmetric
           ``cu_seqlens_q`` / ``cu_seqlens_k`` metadata before H2D, so
           the heavy prefix tensors never enter worker→main IPC.

        No ``_slice_packed`` / ``_adjust_positions`` / ``_apply_keep``
        machinery lives here anymore — those responsibilities moved
        to :meth:`SuffixStaticData.from_full` at phase-enter.
        """
        base_collate = self._get_collate_fct(
            pad_token_id=pad_token_id,
            special_tokens_id=special_tokens_id,
            vector_embd_config=vector_embd_config,
            rotation_augmentation=rotation_augmentation,
            pad_sequence=False,  # padding would change per-sample suffix lengths
            **kwargs,
        )

        prefix_lens_map = prefix_kv_cache.prefix_lens

        @torch.no_grad()
        def collate_fn(samples):
            B = len(samples)
            batch = base_collate(samples)

            # Single-process detection mirrors the base collate's
            # identity check (see ``partonlevel/data.py``). All
            # samples in a single-proc batch share the same
            # ``static_data.data`` dict by reference, so any key that
            # came from static_data has a shared object id. We check
            # ``input_ids`` as a representative.
            s0 = samples[0]
            s0_ids = s0["input_ids"]
            single_process = True
            for i in range(1, B):
                if samples[i]["input_ids"] is not s0_ids:
                    single_process = False
                    break

            # Per-event proc_id. ``DatasetWrapper`` injects a scalar
            # ``proc_id`` into every sample so the suffix-only collate
            # can look up the prefix length even when the SuffixStatic
            # ``proc_idx`` tensor is empty (all proc_pos landed in the
            # prefix).
            proc_idx_per_event: list[int] = []
            for s in samples:
                pid = s.get("proc_id")
                if pid is None:
                    raise RuntimeError(
                        "suffix-only collate requires per-sample 'proc_id' "
                        "(set by DatasetWrapper from the owning "
                        "BaseDataset.proc_id)."
                    )
                proc_idx_per_event.append(int(pid))

            # Early-failure check: every proc_id present in the batch
            # must have a cache entry. The actual prefix-tensor lookup
            # happens in the main process (see
            # :func:`src.networks.prefix_kv_cache.attach_prefix_kv_to_batch`),
            # but validating in the worker surfaces misconfigured
            # cfg.data.procs at the first batch instead of at the first
            # GPU forward.
            for p in proc_idx_per_event:
                if p not in prefix_lens_map:
                    raise KeyError(
                        f"prefix_kv_cache has no entry for proc_id={p}; "
                        f"known procs: {sorted(prefix_lens_map.keys())}"
                    )

            # Suffix lengths come straight from the (already suffix-
            # shaped) base batch's cu_seqlens.
            cu_seqlens_full = batch["cu_seqlens"]      # (B+1,) int32
            seq_lens_full = (cu_seqlens_full[1:] - cu_seqlens_full[:-1]).tolist()
            suffix_lens_per_event = [int(L) for L in seq_lens_full]
            for i, S in enumerate(suffix_lens_per_event):
                if S <= 0:
                    raise RuntimeError(
                        f"sample {i}: non-positive suffix length (S={S}, "
                        f"proc_id={proc_idx_per_event[i]}). A SuffixStaticData "
                        "with zero suffix tokens — check the prefix cut."
                    )

            # Carry over everything the suffix forward consumes. The
            # base collate already emits every field in the correct
            # suffix-shaped layout — we only need to strip the full-
            # seq packed-varlen metadata (``cu_seqlens``, ``max_seqlen``)
            # and append the prefix-cache metadata below.
            output = dict(batch)
            output.pop("cu_seqlens", None)
            output.pop("max_seqlen", None)
            # ``cache_position`` alias stays — the model forward uses
            # it to thread RoPE position IDs through the suffix
            # attention, same as today.
            output["cache_position"] = output.get("position_ids")

            # Emit lightweight markers instead of the prefix K/V
            # tensors. The main process resolves these against the
            # already-pinned cache via
            # :func:`src.networks.prefix_kv_cache.attach_prefix_kv_to_batch`,
            # so the heavy ~80 MB prefix tensors never enter worker→main
            # IPC (no /dev/shm copy, no pin-memory thread copy).
            output["proc_idx_per_event_for_prefix"] = torch.tensor(
                proc_idx_per_event, dtype=torch.long,
            )
            output["suffix_lens_per_event_for_prefix"] = torch.tensor(
                suffix_lens_per_event, dtype=torch.long,
            )
            output["single_process_for_prefix"] = torch.tensor(
                single_process, dtype=torch.bool,
            )

            return output

        return collate_fn

    def swap_in_suffix_static_data(
        self,
        prefix_kv_cache,
        special_tokens_id: dict,
    ) -> None:
        """Replace each dataset's ``static_data`` with a
        :class:`SuffixStaticData` derived from the cached prefix
        length. Stashes the original :class:`StaticData` on the
        dataset as ``_full_static_data`` for later restoration.

        Idempotent: a dataset that already has ``_full_static_data``
        set keeps the original stash (never overwritten with a
        Suffix copy) so a double-install can't mask the Full data.
        Datasets whose ``proc_id`` isn't in ``prefix_kv_cache`` are
        left alone.
        """
        from src.data.static_data import SuffixStaticData
        for ds in self.datasets:
            proc_id = getattr(ds, "proc_id", None)
            if proc_id is None:
                continue
            safe_len = prefix_kv_cache.prefix_lens.get(int(proc_id))
            if safe_len is None:
                continue
            if not hasattr(ds, "_full_static_data"):
                ds._full_static_data = ds.static_data
            ds.static_data = SuffixStaticData.from_full(
                ds._full_static_data,
                safe_prefix_len=int(safe_len),
                special_tokens_id=special_tokens_id,
            )

    def restore_full_static_data(self) -> None:
        """Restore each dataset's full ``static_data`` after a
        suffix-only loader / cache-build pass.

        Idempotent: datasets without a stashed Full are left alone.
        Must be called before any subsequent ``create_dataloaders``
        — :meth:`create_dataloaders` in the PartonData subclass
        asserts that no :class:`SuffixStaticData` survives into a
        non-PKV path.
        """
        for ds in self.datasets:
            full = getattr(ds, "_full_static_data", None)
            if full is not None:
                ds.static_data = full
                del ds._full_static_data

    def evict_prefix_only_static(self) -> None:
        """Drop prefix-only fields from every stashed Full static-data.

        During a prefix-cached phase the suffix-only collate / loader
        never reads ``image`` / ``image_grid`` / ``image_mask`` (these
        are baked into the prefix KV cache once at phase enter). The
        Full stash on each dataset still holds them only so
        :meth:`restore_full_static_data` can put them back later — at
        ~1500 procs that's ~30–50 GB of resident host RAM doing
        nothing. This helper releases that footprint by deleting the
        prefix-only keys from each ``ds._full_static_data.data`` and
        recording exactly which keys were removed on
        ``ds._evicted_prefix_only_keys`` so
        :meth:`rehydrate_prefix_only_static` knows which keys to put
        back (datasets that never had a given key, e.g. text-only
        runs, are correctly skipped during rehydrate).

        Idempotent. No-op on datasets without a Full stash (i.e. not
        currently in a prefix-cached phase).
        """
        from src.data.static_data import _PREFIX_ONLY_KEYS
        for ds in self.datasets:
            full = getattr(ds, "_full_static_data", None)
            if full is None:
                continue
            evicted = getattr(ds, "_evicted_prefix_only_keys", None)
            if evicted is None:
                evicted = set()
                ds._evicted_prefix_only_keys = evicted
            for k in _PREFIX_ONLY_KEYS:
                if k in full.data:
                    full.data.pop(k)
                    evicted.add(k)

    def rehydrate_prefix_only_static(self) -> None:
        """Re-populate prefix-only fields on every stashed Full
        static-data, undoing :meth:`evict_prefix_only_static`.

        Only datasets that were actually evicted (tracked via
        ``ds._evicted_prefix_only_keys``) trigger the per-class
        hook. Datasets that never had a prefix-only key (e.g.
        text-only configs without ``use_image_input``) are left
        alone — their Full stash never contained those keys to
        begin with.

        Generic orchestration only; the actual reload recipe lives on
        :meth:`_rehydrate_static_for`, which subclasses override per
        backend (e.g. :class:`PartonData` re-runs the image
        preprocessor for Qwen3-VL). The default hook raises if a
        dataset has evicted keys but no implementation — fail-loud
        per the fail-loud config rule.

        Idempotent: clears ``_evicted_prefix_only_keys`` on success
        so a second call is a no-op.
        """
        for ds in self.datasets:
            full = getattr(ds, "_full_static_data", None)
            if full is None:
                continue
            evicted = getattr(ds, "_evicted_prefix_only_keys", None)
            if not evicted:
                continue
            self._rehydrate_static_for(ds)
            ds._evicted_prefix_only_keys = set()

    def _rehydrate_static_for(self, ds) -> None:
        """Per-backend hook to repopulate the prefix-only keys on
        ``ds._full_static_data.data``. Default raises — subclasses must
        override when their backend uses any prefix-only field.
        """
        evicted = getattr(ds, "_evicted_prefix_only_keys", set())
        raise NotImplementedError(
            f"{type(self).__name__} does not implement _rehydrate_static_for "
            f"but dataset proc_id={getattr(ds, 'proc_id', '?')} has evicted "
            f"prefix-only keys {sorted(evicted)}. Override the hook on the "
            "subclass."
        )

    def del_data_loaders(self) -> None:
        """Delete train and validation DataLoaders to free memory."""
        # Explicitly shut down DataLoader workers if any are still alive
        for attr in ("train_loader", "val_loader"):
            loader = getattr(self, attr, None)
            if loader is None:
                continue
            iterator = getattr(loader, "_iterator", None)
            shutdown = getattr(iterator, "_shutdown_workers", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception:
                    pass
        self.train_loader = None
        self.val_loader = None

        gc.collect()
        LOGGER.info("Data loaders cleaned up")

    def build_cached_loader(
        self,
        *,
        train_cache: dict[str, torch.Tensor],
        val_cache: dict[str, torch.Tensor],
        batch_size: int,
        device: str = "cuda",
        loader_mode: str = "iterator",
        head_noise_repeats: int = 1,
    ) -> None:
        """Replace train/val loaders with iterators over cached tensors.

        Used for cached head-only training phases. The cache is produced by
        :meth:`Trainer.build_backbone_cache` and carries exactly two keys
        (``momentum_states``, ``cfm_target``). The cached loader draws
        fresh ``(noise, t, xt, cfm_labels)`` on GPU per batch via a
        ``postprocess_fn`` closure attached to the iterator — so head
        training sees the same backbone outputs but a fresh CFM
        stochasticity draw every step.

        ``head_noise_repeats > 1`` replicates ``momentum_states`` and
        ``cfm_target`` k-fold along dim 0 before drawing ``(t, noise)``,
        so the head sees ``k`` independent CFM samples per event sharing
        one backbone output — cheap variance reduction for the head
        since there's no backbone compute in this phase.

        Two iterator backends are available:

        * ``iterator`` (default) — :class:`CachedBatchIterator`, an
          in-process double-buffered iterator that bypasses
          ``DataLoader`` entirely. Lowest overhead.
        * ``dataloader`` — wraps the cache in a :class:`CachedTensorDataset`
          and feeds it through a regular ``DataLoader`` (useful when DDP
          sharding via ``DistributedSampler`` is desired). The
          postprocess closure is attached via a collate wrapper here.
        """
        from src.utils.datasets import CachedTensorDataset, CachedBatchIterator

        bs = int(batch_size)
        mode = loader_mode.strip().lower()
        k = max(1, int(head_noise_repeats))
        coords = self.coordinates

        def cfm_resample(batch: dict) -> dict:
            """Draw fresh (noise, t) on GPU and optionally replicate k-fold."""
            target = batch.pop("cfm_target")
            if k > 1:
                # Replicate cached tensors along the particle axis. Each
                # of the k copies will get its own (noise, t) draw below,
                # so the head sees k independent CFM samples per event.
                batch["momentum_states"] = batch["momentum_states"].repeat(k, 1)
                target = target.repeat(k, 1)
            N, state_dim = target.size(0), target.size(-1)
            noise = coords.get_base_samples_pt(
                (1, N, state_dim), target.device, target.dtype
            ).squeeze(0)
            t = torch.rand(N, 1, device=target.device, dtype=target.dtype)
            xt, cfm_labels = coords.get_straight_trajectory_pt(noise, target, t)
            batch["xt"] = xt
            batch["t"] = t
            batch["cfm_labels"] = cfm_labels
            return batch

        if mode in {"iterator", "iter", "cached_iterator"}:
            self.train_loader = CachedBatchIterator(
                train_cache, bs, device=device, shuffle=True,
                postprocess_fn=cfm_resample,
            )
            self.val_loader = CachedBatchIterator(
                val_cache, bs, device=device, shuffle=False,
                postprocess_fn=cfm_resample,
            )
        elif mode in {"dataloader", "loader"}:
            def _collate_and_postprocess(items):
                # Stack the per-sample dicts into a batch, then run the
                # same postprocess closure used by the iterator path.
                keys = list(items[0].keys())
                batch = {k_: torch.stack([it[k_] for it in items], dim=0) for k_ in keys}
                # DataLoader workers deliver CPU tensors; draw on the same
                # device as the rest of the training pipeline (typically
                # CUDA) to match the iterator path.
                batch = {
                    k_: v.to(device, non_blocking=False) if torch.is_tensor(v) else v
                    for k_, v in batch.items()
                }
                return cfm_resample(batch)

            self.train_loader = DataLoader(
                CachedTensorDataset(train_cache),
                batch_size=bs, shuffle=True, drop_last=True, num_workers=0,
                collate_fn=_collate_and_postprocess,
            )
            self.val_loader = DataLoader(
                CachedTensorDataset(val_cache),
                batch_size=bs, shuffle=False, drop_last=True, num_workers=0,
                collate_fn=_collate_and_postprocess,
            )
        else:
            raise ValueError(
                f"Unknown cached loader_mode '{loader_mode}'. "
                "Expected one of: 'iterator', 'dataloader'"
            )

        LOGGER.info(
            f"Created cached loaders (mode={mode}): "
            f"train_batches={len(self.train_loader)}, val_batches={len(self.val_loader)}, "
            f"batch_size={bs}, head_noise_repeats={k}"
        )


class EventConcatDataset(Dataset):
    """Concatenates multiple per-process PyTorch Datasets into one.

    This is similar to ``torch.utils.data.ConcatDataset`` but keeps cumulative
    sizes as a plain list and uses ``bisect`` for O(log N) index lookup to
    determine which sub-dataset a global index belongs to.
    """

    def __init__(self, datasets):
        self.datasets = list(datasets)
        # Build cumulative size array for bisect-based index lookup
        self.cumulative_sizes = []
        total = 0
        for ds in self.datasets:
            total += len(ds)
            self.cumulative_sizes.append(total)

    def __len__(self):
        return self.cumulative_sizes[-1] if self.cumulative_sizes else 0

    def __getitem__(self, idx):
        # Find which sub-dataset this global index falls into
        ds_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        prev = 0 if ds_idx == 0 else self.cumulative_sizes[ds_idx - 1]
        sample_idx = idx - prev  # Local index within the sub-dataset

        sample = self.datasets[ds_idx][sample_idx]
        return { **sample }

    def __getitems__(self, indices: list[int]):
        """Batched fetch — PyTorch's ``_MapDatasetFetcher`` prefers
        this over the per-sample ``__getitem__`` loop when present.

        Fast path: when every index lands in the same sub-dataset
        (the invariant enforced by
        :class:`src.utils.sampler.MultiDatasetBatchSampler` whenever
        ``one_process_per_batch=True``), delegate straight to that
        sub-dataset's ``__getitems__`` — a single call, no regrouping.

        Generic path: group indices by sub-dataset via ``bisect`` and
        call each sub-dataset's ``__getitems__`` once, then stitch the
        results back into the caller's requested order. Strictly
        cheaper than B individual ``__getitem__`` calls because the
        Python-level loop collapses to ``#sub-datasets`` iterations.
        """
        n = len(indices)
        if n == 0:
            return []

        # Resolve every index to (sub_dataset_idx, local_idx) in one pass.
        cum = self.cumulative_sizes
        ds_of: list[int] = []
        local_of: list[int] = []
        for idx in indices:
            ds_idx = bisect.bisect_right(cum, idx)
            prev = 0 if ds_idx == 0 else cum[ds_idx - 1]
            ds_of.append(ds_idx)
            local_of.append(idx - prev)

        # Fast path — single sub-dataset.
        first_ds = ds_of[0]
        if all(d == first_ds for d in ds_of):
            sub = self.datasets[first_ds]
            if hasattr(sub, "__getitems__"):
                return sub.__getitems__(local_of)
            return [sub[i] for i in local_of]

        # Generic path — bucketize by sub-dataset.
        buckets: dict[int, list[int]] = {}
        positions: dict[int, list[int]] = {}
        for out_pos, (d, li) in enumerate(zip(ds_of, local_of)):
            buckets.setdefault(d, []).append(li)
            positions.setdefault(d, []).append(out_pos)

        out: list = [None] * n
        for d, locals_ in buckets.items():
            sub = self.datasets[d]
            if hasattr(sub, "__getitems__"):
                samples = sub.__getitems__(locals_)
            else:
                samples = [sub[i] for i in locals_]
            for pos, s in zip(positions[d], samples):
                out[pos] = s
        return out
