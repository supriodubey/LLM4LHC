"""
PyTorch dataset for multi-process parton-level event generation.

Each PartonDataset wraps one .npy file for a single physics process (e.g. pp -> e+e-,
pp -> ttbar, etc.). All outgoing particles are treated uniformly (they are all
"hard" partons).

Notable properties:
  - Has a globally unique proc_id (integer) for process embedding lookup, assigned
    from the global process registry rather than sequentially
  - Has per-particle type_idx from the global particle type registry (e.g. electron=0,
    muon=1, photon=2, ...) rather than sequential indices
  - Supports process exclusion from training (for generalization studies)
  - Supports embedding finetuning splits (small train/val for excluded processes)
  - Stores the process string (e.g. "p p > e+ e- mu+ mu-") for prompt conditioning
"""

from typing import Optional, List

import numpy as np
import torch

from omegaconf import OmegaConf

from src.experiments.dataset import BaseDataset, DatasetPlottingConfig
from src.utils.coordinates import BaseCoordinates
from src.utils.logger import LOGGER, get_component_logger


class PartonDataset(BaseDataset):
    """Dataset for a single physics process in a multi-process parton-level experiment.

    Each instance holds the four-momentum data for one process, along with metadata
    needed for the model's embedding lookups and evaluation.

    Attributes:
        proc_id: Globally unique process ID (from processes.json registry) used for
                 the process embedding table lookup in the model
        type_idx: List of global particle type IDs for each outgoing particle position,
                  e.g. [0, 0, 1, 1] for e+e-mu+mu- if electron=0 and muon=1
        proc_str: Human-readable process string (e.g. "p p > e+ e-") used for
                  logging, plotting, and optionally as the user prompt
        is_finetune_excluded: Whether this process was excluded from main training
                              and will undergo embedding finetuning instead
    """

    def __init__(
        self,
        coordinates: BaseCoordinates,
        data_path: str,
        on_shell_masses: List[float],
        proc_id: int,
        type_idx: List[int],
        proc_str: str,
        madgraph_process: str,
        mass_value: Optional[float] = None,
        dtype: torch.dtype = torch.float32,
        plotting_config: Optional[DatasetPlottingConfig] = None,
    ):
        super().__init__(
            coordinates=coordinates,
            data_path=data_path,
            on_shell_masses=on_shell_masses,
            dtype=dtype,
            plotting_config=plotting_config,
        )

        self.proc_id = proc_id        # Global process embedding index
        self.type_idx = type_idx       # Global particle type indices per position
        self.proc_str = proc_str       # In->[Interm]->Out form, e.g. "b b > [g, a, z, h] > b b"
        self.madgraph_process = madgraph_process  # In->Out form, e.g. "b b > b b"
        # Scalar physics parameter consumed by the optional MassAdapter (e.g.
        # Z-boson pole mass in GeV parsed from the process metadata). ``None`` when
        # the adapter is disabled.
        self.mass_value: Optional[float] = mass_value
        self.is_finetune_excluded: bool = False  # Set to True for excluded processes

    @torch.no_grad()
    def load(self, cfg: OmegaConf, exclude_from_training: bool = False, finetune_split: Optional[List[float]] = None):
        """Load four-momentum data from .npy, convert coordinates, and split.

        Handles three splitting modes:
          1. Normal: split into train/val/test according to cfg.data.train_test_val
          2. Excluded (no finetuning): all data goes to test, empty train/val
          3. Excluded (with finetuning): small train/val from finetune_split, rest is test

        Args:
            cfg: Hydra config with data.subsample and data.train_test_val settings
            exclude_from_training: If True, this process is held out from main training
            finetune_split: Optional [train_frac, val_frac] for the finetune regime
        """
        raw = np.load(self.data_path, allow_pickle=True).astype(np.float64)
        # Use the cfg folder key (parent dir of momenta.npy, e.g. "bb_bb")
        # rather than ``proc_str`` (verbose human-readable) so log filenames
        # stay consistent with the rest of the framework.
        import os as _os
        proc_key = _os.path.basename(_os.path.dirname(self.data_path)) if self.data_path else None
        proc_log = (
            get_component_logger("process", proc_key)
            if proc_key
            else LOGGER
        )
        proc_log.info(f"Loaded data with shape {raw.shape} from {self.data_path}")

        if cfg.data.subsample is not None:
            assert cfg.data.subsample <= raw.shape[0]
            proc_log.info(
                f"Reducing the size of the dataset from {raw.shape[0]:,} to {cfg.data.subsample:,}"
            )
            raw = raw[: cfg.data.subsample]

        # Support both flat (N, P*4) and shaped (N, P, 4) formats
        if len(raw.shape) == 2:
            raw = raw.reshape(raw.shape[0], raw.shape[1] // 4, 4)

        self.n_momenta = raw.shape[1]

        # Truncate per-particle metadata to match actual particle count
        if self.on_shell_masses is not None:
            self.on_shell_masses = list(self.on_shell_masses[: self.n_momenta])

        # Convert (E, px, py, pz) to model coordinate representation
        raw = self.fourmomenta_to_x(raw)

        n_data = raw.shape[0]

        # When ``data.dynamic_subsample`` is set (and we are NOT in the
        # exclude_from_training / finetune branches), the partition uses
        # ``cap = dynamic_subsample`` as the unit:
        #
        #   val_events  = raw[60k:80k]     # fixed, same as data.subsample=100k
        #   test_events = raw[80k:100k]    # fixed, same as data.subsample=100k
        #   train_pool  = raw[:60k] + raw[100k:]   # ~560k for a 600k .npy
        #
        # The MultiDatasetBatchSampler then caps per-epoch sampling on
        # train_pool at ``int(cap * train_test_val[0])`` (= 60k) — wired
        # in ``partonlevel.data.create_dataloaders`` and
        # ``BaseExperiment._install_suffix_only_loaders``.
        #
        # Net effect: val + test events bit-identical to what hard
        # ``data.subsample = cap`` would produce (so val/test losses are
        # directly comparable across the two paths), while training sees
        # a different random 60k events drawn from a much larger pool
        # each epoch.
        _dyn_cap = (cfg.data.get("dynamic_subsample", None)
                    if cfg.data.subsample is None else None)
        # Held-out finetune procs share the dynamic_subsample partition with
        # in-training procs — same fixed val/test slice positions so the BDT
        # and test_MSE comparisons across both populations stay meaningful.
        # Held-out-without-finetune still keeps the "all events to test" path.
        use_dynamic = (
            _dyn_cap is not None
            and (not exclude_from_training or finetune_split is not None)
        )
        # data.n_train (finetune data-efficiency): fixed train subset with a
        # fixed eval carve-out, shared across all n_train levels and arms.
        # Gated — active only when ``data.n_train`` is set; otherwise the
        # branches below run byte-identically to before (backward-compatible).
        if cfg.data.get("n_train", None) is not None:
            self._load_fixed_subset(cfg, raw, n_data, exclude_from_training, proc_log)
        elif use_dynamic:
            cap = int(_dyn_cap)
            # Held-out finetune: use ``finetune_split`` if provided (today the
            # caller mirrors ``cfg.data.train_test_val`` into it), otherwise
            # fall back to ``cfg.data.train_test_val`` for full consistency.
            ratios = (finetune_split
                      if (exclude_from_training and finetune_split is not None)
                      else cfg.data.train_test_val)
            n_train_in_cap = int(cap * ratios[0])
            n_val_in_cap   = int(cap * ratios[1])
            n_test_in_cap  = int(cap * ratios[2])
            if cap > n_data:
                raise ValueError(
                    f"dynamic_subsample={cap:,} exceeds dataset size "
                    f"({n_data:,}) for {self.data_path}."
                )
            # Fixed val/test slices, identical to hard-subsample placement.
            self.val_events  = torch.from_numpy(
                raw[n_train_in_cap : n_train_in_cap + n_val_in_cap]
            ).to(self.dtype)
            self.test_events = torch.from_numpy(
                raw[n_train_in_cap + n_val_in_cap : cap]
            ).to(self.dtype)
            # Train pool: production-train slice + tail beyond the cap.
            train_pool = np.concatenate([raw[:n_train_in_cap], raw[cap:]], axis=0)
            self.train_events = torch.from_numpy(train_pool).to(self.dtype)
            if exclude_from_training:
                self.is_finetune_excluded = True
            proc_log.info(
                f"Dynamic subsample: cap={cap:,} → val={n_val_in_cap:,} fixed, "
                f"test={n_test_in_cap:,} fixed, train_pool={train_pool.shape[0]:,} "
                f"(per-epoch sampler draws {n_train_in_cap:,} from this pool)"
                + (" [finetune-excluded]" if exclude_from_training else "")
            )
        elif exclude_from_training and finetune_split is not None:
            # Held-out WITH finetuning under hard ``subsample`` — the use_dynamic
            # branch above only fires when ``dynamic_subsample`` is set, so embft
            # used to be impossible under hard subsample (the proc fell through to
            # the pure-exclusion branch with train_events=0). Reserve a finetune
            # train/val/test split from ``finetune_split`` so embft has data. Main
            # training still excludes this proc via ``is_finetune_excluded``
            # (src/experiments/data.py:_get_concat_train_dataset filters it out),
            # so it stays held out — embft only touches this proc's overlay. ``raw``
            # is already truncated to ``subsample``, so the val/test slice positions
            # coincide with the dynamic_subsample path.
            n_tr = int(n_data * finetune_split[0])
            n_vl = int(n_data * finetune_split[1])
            self.train_events = torch.from_numpy(raw[:n_tr]).to(self.dtype)
            self.val_events = torch.from_numpy(raw[n_tr:n_tr + n_vl]).to(self.dtype)
            self.test_events = torch.from_numpy(raw[n_tr + n_vl:]).to(self.dtype)
            self.is_finetune_excluded = True
            proc_log.info(
                f"Held-out with finetuning (hard subsample): train={n_tr:,}, "
                f"val={n_vl:,}, test={n_data - n_tr - n_vl:,} [embft]"
            )
        elif exclude_from_training:
            # Pure exclusion (no finetune): everything goes to test
            self.train_events = torch.zeros(0, self.n_momenta, raw.shape[-1], dtype=self.dtype)
            self.val_events = torch.zeros(0, self.n_momenta, raw.shape[-1], dtype=self.dtype)
            self.test_events = torch.from_numpy(raw).to(self.dtype)
            proc_log.info(f"Process excluded from training: all {n_data} events go to test")
        else:
            # Standard train/val/test split
            train_test_val = cfg.data.train_test_val
            _n_train = int(n_data * train_test_val[0])
            _n_val = int(n_data * train_test_val[-1])

            self.train_events = torch.from_numpy(raw[:_n_train]).to(self.dtype)
            self.val_events = torch.from_numpy(raw[_n_train : _n_train + _n_val]).to(self.dtype)
            self.test_events = torch.from_numpy(raw[_n_train + _n_val :]).to(self.dtype)

    def _load_fixed_subset(self, cfg, raw, n_data, exclude_from_training, proc_log):
        """Fixed test slice + scaling train/val subsample (finetune data-efficiency).

        Active only when ``data.n_train`` is set (gated in :meth:`load`). A fixed
        ``data.n_test`` slice ``raw[:n_test]`` is reserved as the **test set** —
        the SAME events for every ``n_train`` level and every arm, so all runs on a
        process are scored against one identical test distribution. The remaining
        pool ``raw[n_test:]`` supplies train + val, which **both scale** with the
        data budget: ``train = pool[:n_train]`` (nested prefixes across levels) and
        ``val = pool[n_train : n_train + n_val]`` with
        ``n_val = round(n_train * val_ratio / train_ratio)`` (ratios from
        ``data.train_test_val``). ``n_train == -1`` splits the whole pool train/val
        by that ratio (the "full" point). Train/val are the SAME events every epoch
        (static sampler, no per-epoch resampling).

        Fail-loud (per fail-loud-on-config): incompatible with ``data.subsample`` /
        ``data.dynamic_subsample``, requires a trainable (non-excluded) process,
        and rejects an out-of-range ``n_train`` / ``n_test``.
        """
        n_train = int(cfg.data.n_train)
        if cfg.data.subsample is not None or cfg.data.get("dynamic_subsample", None) is not None:
            raise ValueError(
                "data.n_train is mutually exclusive with data.subsample and "
                "data.dynamic_subsample; set both to null when using n_train."
            )
        if exclude_from_training:
            raise ValueError(
                "data.n_train requires a trainable process, but this one is "
                "excluded (exclude_from_training / exclude_from_training_file). "
                "Finetune trains ON the held-out process — drop it from the "
                "exclusion list."
            )
        n_test = int(cfg.data.get("n_test", 20000))
        if n_test >= n_data:
            raise ValueError(
                f"data.n_test={n_test:,} must be < dataset size ({n_data:,}) "
                f"for {self.data_path}."
            )
        r = cfg.data.train_test_val
        train_ratio, val_ratio = float(r[0]), float(r[1])
        # Fixed test slice (same events for every n_train); the rest is the
        # train + val pool, both of which scale with the data budget.
        test = raw[:n_test]
        pool = raw[n_test:]
        pool_size = int(pool.shape[0])
        if n_train == -1:
            n_tr = int(pool_size * train_ratio / (train_ratio + val_ratio))
            n_vl = pool_size - n_tr
        elif n_train <= 0:
            raise ValueError(
                f"data.n_train must be a positive int or -1 (full pool); got {n_train}."
            )
        else:
            n_tr = n_train
            n_vl = int(round(n_train * val_ratio / train_ratio))
            if n_tr + n_vl > pool_size:
                raise ValueError(
                    f"data.n_train={n_tr:,} + val={n_vl:,} exceeds the train+val "
                    f"pool ({pool_size:,} = raw[{n_test}:]) for {self.data_path}."
                )
        self.test_events = torch.from_numpy(test).to(self.dtype)
        self.train_events = torch.from_numpy(pool[:n_tr]).to(self.dtype)
        self.val_events = torch.from_numpy(pool[n_tr : n_tr + n_vl]).to(self.dtype)
        proc_log.info(
            f"Fixed-test subset (data.n_train={n_train}): test={n_test:,} "
            f"(raw[:{n_test}], fixed), train={n_tr:,}, val={n_vl:,} "
            f"(from pool={pool_size:,})"
        )

    @torch.no_grad()
    def to_fourmomenta(self):
        """Convert from model coordinates back to (E, px, py, pz) four-momenta.

        Skips empty splits (e.g. excluded processes with no train/val data)
        to avoid errors in the coordinate inverse transform.
        """
        assert isinstance(self.train_events, torch.Tensor)
        assert isinstance(self.val_events, torch.Tensor)
        assert isinstance(self.test_events, torch.Tensor)

        self.train_events = self.train_events.numpy()
        self.val_events = self.val_events.numpy()
        self.test_events = self.test_events.numpy()

        # Only apply inverse transform to non-empty splits
        self.train_events = self.x_to_fourmomenta(self.train_events) if self.train_events.shape[0] > 0 else self.train_events
        self.val_events = self.x_to_fourmomenta(self.val_events) if self.val_events.shape[0] > 0 else self.val_events
        self.test_events = self.x_to_fourmomenta(self.test_events) if self.test_events.shape[0] > 0 else self.test_events

        for name, arr in [("train", self.train_events), ("val", self.val_events), ("test", self.test_events)]:
            if arr.shape[0] > 0:
                assert np.isfinite(arr).all(), f"{name}_events has non-finite values"

    @torch.no_grad()
    def add_generated_data(self, gen_data: torch.FloatTensor):
        self.gen_data = gen_data.numpy()
        self.gen_data = self.x_to_fourmomenta(self.gen_data)
        assert np.isfinite(self.gen_data).all()

    def init_static_data(
        self,
        func,
        processor,
        special_tokens_id,
        vector_embd_config,
        pad_sequence,
        minimalistic_chat_template,
        user_prompt,
        strip_last_event_token,
        image=None,
        image_grid=None,
        diagram_count: Optional[int] = None,
    ):
        """Precompute the static (event-independent) portion of the LLM input.

        Builds the static (event-independent) LLM input, and additionally supports:
          - Image inputs (Feynman diagram pixel values and grid metadata)
          - Process-specific user prompts (the proc_str for this process)
          - Global particle type indices (type_idx from the particle registry)
        """
        # Route the verbose prompt/input_ids dump to logs/processes/{proc}.log
        # rather than the main out.log. proc_key matches the convention used
        # by ``load()``: folder name of the .npy file.
        import os as _os
        proc_key = _os.path.basename(_os.path.dirname(self.data_path)) if self.data_path else None
        proc_log = get_component_logger("process", proc_key) if proc_key else LOGGER

        kwargs = dict(
            processor=processor,
            special_tokens_id=special_tokens_id,
            event_length=self.n_momenta,
            vector_embd_config=vector_embd_config,
            proc_id=self.proc_id,
            type_idx=self.type_idx,
            mass_value=self.mass_value,
            pad_sequence=pad_sequence,
            minimalistic_chat_template=minimalistic_chat_template,
            user_prompt=user_prompt,
            strip_last_event_token=strip_last_event_token,
            logger=proc_log,
        )
        if image is not None:
            kwargs["image"] = image
            kwargs["image_grid"] = image_grid
        if diagram_count is not None:
            kwargs["diagram_count"] = diagram_count
        self.static_data = func(**kwargs)
