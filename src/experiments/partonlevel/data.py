"""
Data loading, normalization, and batching for multi-process parton-level experiments.

This module handles hundreds of physics processes simultaneously. Notable
properties:

  1. **Uniform normalization**: Instead of per-particle-position statistics, a single
     global mean/std is computed across ALL particles and ALL processes (excluding
     finetune-excluded ones). This ensures that the same particle type is normalized
     identically regardless of which process it appears in.

  2. **Process exclusion**: Some processes can be excluded from training (and from
     normalization computation) for interpolation/extrapolation studies.

  3. **Image input support**: Can load Feynman diagram images (PNG/JPG) for each
     process to provide visual conditioning to vision-language models (e.g. Qwen3-VL).

  4. **3-vector prediction**: Optionally predicts only (pT, eta, phi), with the mass
     component determined by on-shell constraints rather than generated.

  5. **Single-process dataloaders**: Supports creating isolated dataloaders for one
     process at a time (used during embedding finetuning).

The collate function constructs the packed-sequence + CFM training data and
additionally handles image pixel values and grid metadata.
"""

import math

import numpy as np
import torch

import os

from omegaconf import OmegaConf

from torch.utils.data import DataLoader
from src.experiments.data import BaseData
from src.utils.coordinates import BaseCoordinates
from src.experiments.partonlevel.dataset import PartonDataset
from src.experiments.dataset import DatasetPlottingConfig
from src.utils.transforms import normalize as tr_normalize
from src.utils.transforms import revert_normalization as tr_revert_normalization
from src.utils.sampler import MultiDatasetBatchSampler, resolve_sampler_order_and_group
from src.models.base_config import VectorEmbeddingConfig

from hydra.utils import instantiate as hydra_instantiate
from src.utils.logger import LOGGER, get_component_logger
from src.utils.misc import get_rank, get_world_size

from typing import Optional

from PIL import Image


class PartonData(BaseData):
    """Data manager for multi-process parton-level experiments.

    Manages a collection of PartonDataset instances (one per physics process),
    with uniform normalization across all processes and particles. This ensures
    that a given particle type (e.g. electron) has identical normalization
    statistics regardless of which process it appears in.
    """

    def __init__(
        self,
        cfg: OmegaConf,
        coordinates: BaseCoordinates,
        dtype: torch.dtype,
    ):
        super().__init__(
            cfg=cfg,
            coordinates=coordinates,
            dtype=dtype,
        )

        self.strip_last_event_token = bool(self.cfg.strip_last_event_token)
        # Whether to predict only 3 components (pT, eta, phi) instead of 4
        self.predict_3vector = bool(self.cfg.get("predict_3vector", False))

        # Global normalization statistics broadcast to each dataset
        self.means: list[torch.FloatTensor] = []
        self.stds: list[torch.FloatTensor] = []

    @torch.no_grad()
    def load_and_preprocess(
        self,
        processes_meta: dict,
        exclude_from_training: list[str],
        finetune_split: Optional[list] = None,
    ):
        """Load .npy data for all processes, apply coordinate transforms, and normalize.

        For each process:
          1. Creates a PartonDataset with process-specific metadata (masses, particle IDs)
          2. Loads the .npy file and splits into train/val/test
          3. Excluded processes get either all data in test (no finetuning) or a small
             train/val split (for embedding finetuning)
        After all datasets are loaded, uniform normalization is computed and applied.

        Args:
            processes_meta: Dict mapping folder name to process metadata
            exclude_from_training: List of process folders to exclude from training
            finetune_split: Optional [train_frac, val_frac] for excluded processes
        """
        for proc_folder, proc_v in self.cfg.data.procs.items():
            data_path = proc_v["data_path"]
            meta = processes_meta[proc_folder]

            assert os.path.exists(data_path), f"data_path {data_path} does not exist"
            get_component_logger("process", proc_folder).info(
                f"Loading data for process '{proc_folder}' ({meta['proc_str']}) from {data_path}."
            )

            dataset = PartonDataset(
                coordinates=self.coordinates,
                data_path=data_path,
                on_shell_masses=meta["on_shell_masses"],
                proc_id=meta["proc_id"],
                type_idx=meta["outgoing_ids"],
                proc_str=meta["proc_str"],
                madgraph_process=meta["madgraph_process"],
                mass_value=meta.get("mass_value"),
                plotting_config=DatasetPlottingConfig(
                    plot_title=meta["proc_str"],
                    obs_names_index=meta["outgoing_names"],
                    virtual_components=meta.get("virtual_components", []),
                    virtual_names=meta.get("virtual_names", []),
                ),
            )
            is_excluded = proc_folder in exclude_from_training
            dataset.load(
                self.cfg,
                exclude_from_training=is_excluded,
                finetune_split=finetune_split if is_excluded else None,
            )
            self.datasets.append(dataset)

        self.setup_normalization()
        self.normalize()

    @torch.no_grad()
    def setup_normalization(self):
        """Compute a single global mean/std across all processes and particle positions.

        Rather than per-particle-position statistics, this computes one set of
        statistics from ALL momenta pooled together. This is crucial
        for multi-process training because:
          - The same particle type should have the same normalization in every process
          - Different processes have different numbers of particles
          - The model needs a consistent feature space across all processes

        Finetune-excluded datasets are excluded from the statistics computation
        to ensure normalization is independent of which processes are held out.

        Persistence: ``<cfg.run_dir>/normalization.pt`` is consulted first.
        If present, ``global_mean``/``global_std`` are loaded from it and the
        pooling computation is skipped. Otherwise the pooling runs as before
        and the result is saved to that path. The sidecar protects warm-resumes
        from silent stat drift when ``cfg.data.*`` changes between runs (no
        fingerprint check — the user is expected to delete the file when they
        want a fresh recompute). See
        the dynamic-subsample known issue
        sibling discussions about deterministic-data-flow assumptions.
        """
        import os
        assert not self.normalized, "The data is already normalized"
        LOGGER.info("Setting up uniform normalization across all particles and processes")

        norm_path = os.path.join(self.cfg.run_dir, "normalization.pt")
        if os.path.exists(norm_path):
            payload = torch.load(norm_path, weights_only=False, map_location="cpu")
            global_mean = payload["global_mean"]
            global_std = payload["global_std"]
            LOGGER.info(
                f"[normalization] loaded global_mean={global_mean} "
                f"global_std={global_std} from {norm_path}"
            )
        else:
            # Pool all training momenta across all datasets and all particles.
            # Finetune-excluded datasets are excluded to keep normalization identical
            # to runs without embed_finetuning.
            all_train_momenta = []
            for ds in self.datasets:
                if getattr(ds, 'is_finetune_excluded', False):
                    continue
                if ds.train_events.shape[0] > 0:
                    # Reshape (n_events, n_particles, 4) -> (n_events * n_particles, 4)
                    all_train_momenta.append(ds.train_events.reshape(-1, ds.train_events.shape[-1]))

            if len(all_train_momenta) > 0:
                all_train_momenta = torch.cat(all_train_momenta, dim=0)
                global_std, global_mean = torch.std_mean(all_train_momenta, dim=0)
                # Replace zero std with 1.0 to avoid NaN
                global_std[global_std == 0] = 1.0
            else:
                dim = self.datasets[0].train_events.shape[-1] if self.datasets else 4
                global_mean = torch.zeros(dim)
                global_std = torch.ones(dim)

            # Skip normalization for angle columns (preserve periodicity for CFM).
            # Applied before saving so the on-disk values already carry the
            # override; the post-load codepath does not need to re-apply.
            for idx in self.coordinates.angle_indices:
                global_mean[idx] = 0.0
                global_std[idx] = 1.0

            torch.save(
                {"global_mean": global_mean, "global_std": global_std},
                norm_path,
            )
            LOGGER.info(
                f"[normalization] computed and saved global_mean={global_mean} "
                f"global_std={global_std} to {norm_path}"
            )

        LOGGER.info(f"Global mean: {global_mean}")
        LOGGER.info(f"Global std: {global_std}")

        # Broadcast to (n_particles, 4) per dataset
        for ds in self.datasets:
            n_particles = ds.n_momenta
            mean = global_mean.unsqueeze(0).expand(n_particles, -1).clone()
            std = global_std.unsqueeze(0).expand(n_particles, -1).clone()
            self.means.append(mean)
            self.stds.append(std)

        LOGGER.info("Normalization is set up")

    @torch.no_grad()
    def normalize(self):
        assert not self.normalized, "The data is already normalized"
        LOGGER.info("Normalizing the data")

        for ds, mean, std in zip(self.datasets, self.means, self.stds):
            if ds.train_events.shape[0] > 0:
                ds.train_events = tr_normalize(ds.train_events, mean, std)
            if ds.val_events.shape[0] > 0:
                ds.val_events = tr_normalize(ds.val_events, mean, std)
            if ds.test_events.shape[0] > 0:
                ds.test_events = tr_normalize(ds.test_events, mean, std)

        self.normalized = True
        LOGGER.info("The data is normalized")

    @torch.no_grad()
    def revert_normalization(self):
        assert self.normalized, "The data is not normalized"
        LOGGER.info("Reverting the data normalization")

        for ds, mean, std in zip(self.datasets, self.means, self.stds):
            if ds.train_events.shape[0] > 0:
                ds.train_events = tr_revert_normalization(ds.train_events, mean, std)
            if ds.val_events.shape[0] > 0:
                ds.val_events = tr_revert_normalization(ds.val_events, mean, std)
            if ds.test_events.shape[0] > 0:
                ds.test_events = tr_revert_normalization(ds.test_events, mean, std)

        self.normalized = False
        LOGGER.info("The data normalization has been reverted")

    @torch.no_grad()
    def to_fourmomenta(self):
        LOGGER.info("Converting the data back to fourmomenta")

        if self.normalized:
            self.revert_normalization()

        for ds in self.datasets:
            ds.to_fourmomenta()

        self.is_fourmomentum = True
        LOGGER.info("The data has been converted to fourmomenta")

    @torch.no_grad()
    def recover_raw_data(self):
        """Save normalized data as prepd, then convert datasets to fourmomenta and save as raw."""
        split_map = {"trn": "train_events", "val": "val_events", "tst": "test_events"}

        for split, attr in split_map.items():
            self.prepd[split] = [getattr(ds, attr).clone() for ds in self.datasets]

        self.to_fourmomenta()

        for split, attr in split_map.items():
            self.raw[split] = [
                torch.from_numpy(getattr(ds, attr)) if isinstance(getattr(ds, attr), np.ndarray)
                else getattr(ds, attr)
                for ds in self.datasets
            ]

    @torch.no_grad()
    def add_generated_data(self, gen_data: list[torch.FloatTensor | None]):
        # ``gen_data`` is positionally aligned with ``self.datasets``; entries
        # for procs that were excluded via ``evaluation.exclude_processes``
        # arrive as ``None``. Mirror the alignment in ``prepd["gen"]`` /
        # ``raw["gen"]`` so downstream iproc-indexed lookups stay correct,
        # and let each ``None`` propagate (consumers gate on ``_skip_proc_k``
        # before reading these lists).
        assert len(gen_data) == len(self.datasets)
        LOGGER.info("Adding generated samples to the data")

        self.prepd["gen"] = [g.clone() if g is not None else None for g in gen_data]

        self.raw["gen"] = []
        for ds, _gen_data, mean, std in zip(self.datasets, gen_data, self.means, self.stds):
            if _gen_data is None:
                self.raw["gen"].append(None)
                continue
            _gen_data = tr_revert_normalization(_gen_data, mean, std)
            ds.add_generated_data(_gen_data)
            self.raw["gen"].append(torch.from_numpy(ds.gen_data))

        LOGGER.info("The generated samples were added to the data")

    @torch.no_grad()
    def denorm_one_gen(self, iproc: int, gen_prepd: torch.FloatTensor) -> torch.Tensor:
        """Denormalize one process's generated (normalized) samples to raw fourmomenta.

        This is the per-dataset body of ``add_generated_data`` for a single
        process: revert global normalization with this proc's ``(mean, std)``
        then run the dataset's coordinate inverse. Returns the raw fourmomenta
        tensor; the caller assigns it into ``raw["gen"][iproc]`` (and the prepd
        clone into ``prepd["gen"][iproc]``). Used by the per-proc sampling loop
        in ``evaluation.py`` so each process can be generated, denormalized, and
        saved independently (crash-resumable), instead of one batch denorm.
        """
        ds = self.datasets[iproc]
        _gen = tr_revert_normalization(gen_prepd, self.means[iproc], self.stds[iproc])
        ds.add_generated_data(_gen)
        return torch.from_numpy(ds.gen_data)

    def _get_collate_fct(
        self,
        pad_token_id: int,
        special_tokens_id: dict,
        vector_embd_config: VectorEmbeddingConfig,
        rotation_augmentation: bool,
        pad_sequence: bool,
        **kwargs
    ):
        """Build a collate function for the multi-process DataLoader.

        The collate function additionally handles:
          - 3-vector prediction mode (strips mass component from CFM targets)
          - Image inputs (Feynman diagram pixel values for vision-language models)

        The per-sample ``image_mask`` is already precomputed in static data
        (see ``StaticDataQwen3VL.gen_static_inputs``); the collate simply
        packs it alongside ``input_ids`` / ``position_ids``.
        """
        predict_3vector = self.predict_3vector
        strip_last_event_token = self.strip_last_event_token
        coordinates = self.coordinates
        full_noise_repeats = int(getattr(self, "full_noise_repeats", 1))

        @torch.no_grad()
        def collate_fn(samples):
            """Collate with a single-process fast path.

            Per-batch CPU work in DataLoader workers dominates after the
            trainer-side ``.item()``-sync fixes. The legacy implementation
            did ``[s[k] for s in samples] + torch.cat`` for every static
            key — B-fold redundant whenever all samples come from the same
            process (always true for val/test/suffix-only loaders, and the
            default under ``training.one_process_per_batch=true``).

            Structure:
              1. Collect event tensors and run the per-event rotation
                 augmentation — always per-sample.
              2. O(B) identity check on ``samples[i]["input_ids"]``. When
                 every sample shares the same static reference, take the
                 fast path (``.repeat`` + broadcast-add). Otherwise fall
                 through to the generic path — today's list-comp + cat
                 structure with two vectorised rewrites: running-sum
                 ``cu_seqlens`` fill, and ``repeat_interleave``-based
                 ``*_pos_1`` offsets. Output is bitwise-identical between
                 the two branches.
              3. CFM draws, image-input collection, and output-dict
                 assembly are shared between both branches.
            """
            B = len(samples)

            events = [s["event"] for s in samples]

            # Identity-based single-process guard. Every static key is the
            # same Python object iff every sample comes from the same
            # PartonDataset instance (DatasetWrapper dict-spreads the
            # shared static_data.data dict by reference). Checked BEFORE
            # the rotation-augmentation branch so we can vectorize the
            # per-event phi shift when shapes align.
            s0 = samples[0]
            s0_ids = s0["input_ids"]
            single_process = True
            for i in range(1, B):
                if samples[i]["input_ids"] is not s0_ids:
                    single_process = False
                    break

            if rotation_augmentation:
                # Physics invariant: one independent delta_phi per
                # event; all N particles of that event receive the
                # SAME shift (global azimuthal invariance). Different
                # events get independently drawn shifts.
                delta_phis = 2.0 * torch.pi * torch.rand(B, dtype=events[0].dtype)
                if single_process:
                    # Under single_process=True, every event has the
                    # same N (SuffixStaticData + sampler guarantee).
                    # Stack, apply the shift in one vectorized call,
                    # unbind back to the list so the rest of the
                    # collate consumes `events` unchanged.
                    stacked = torch.stack(events, dim=0)  # (B, N, d)
                    coordinates.phi_augmentation(stacked, delta_phis[:, None])
                    events = list(stacked.unbind(0))
                else:
                    for i in range(B):
                        coordinates.phi_augmentation(events[i], delta_phis[i])

            if single_process:
                T = s0_ids.numel()
                packed_seq_length = B * T
                if pad_sequence:
                    padded_seq_length = math.ceil(packed_seq_length / 8) * 8
                    pad_tokens = padded_seq_length - packed_seq_length
                else:
                    pad_tokens = 0

                cu_seqlens = torch.arange(B + 1, dtype=torch.int32) * T
                if pad_tokens > 0:
                    # Match legacy: the tail pad goes onto the last sample.
                    cu_seqlens[-1] = packed_seq_length + pad_tokens
                    max_seqlen = T + pad_tokens
                else:
                    max_seqlen = T

                input_ids_flat = s0_ids.repeat(B)
                position_ids_flat = s0["position_ids"].repeat(B)
                if pad_tokens > 0:
                    input_ids_flat = torch.cat([
                        input_ids_flat,
                        torch.tensor(
                            [pad_token_id] * pad_tokens,
                            dtype=input_ids_flat.dtype,
                        ),
                    ])
                    # Legacy extends position_ids with contiguous positions
                    # following the last sample's final pos id.
                    position_ids_flat = torch.cat([
                        position_ids_flat,
                        torch.arange(pad_tokens) + position_ids_flat[-1] + 1,
                    ])
                input_ids = input_ids_flat.unsqueeze(0)
                position_ids = position_ids_flat.unsqueeze(0)

                if strip_last_event_token:
                    momenta = torch.cat([ev[:-1] for ev in events]).unsqueeze(0)
                else:
                    momenta = torch.cat(events).unsqueeze(0)

                # Broadcast-add offsets: (1, n) + (B, 1) → (B, n) → flat.
                # cu_seqlens[:B] carries the per-sample start offset (the
                # last entry's potential pad bump is irrelevant here — the
                # legacy path also only uses cu_seqlens[0..B-1] for *_pos_1).
                batch_offsets_i64 = cu_seqlens[:B].to(torch.int64).unsqueeze(1)

                def _tile_pos_1_fast(template):
                    if template.numel() == 0:
                        return template.clone()
                    added = template.to(torch.int64).unsqueeze(0) + batch_offsets_i64
                    return added.reshape(-1).to(template.dtype)

                def _tile_scalar(template):
                    return template.repeat(B)

                special_tokens_pos = {}
                for tok in special_tokens_id.keys():
                    special_tokens_pos[tok + "_pos_0"] = _tile_scalar(s0[tok + "_pos_0"])
                    special_tokens_pos[tok + "_pos_1"] = _tile_pos_1_fast(s0[tok + "_pos_1"])

                momenta_pos_0 = _tile_scalar(s0["momenta_pos_0"])
                momenta_pos_1 = _tile_pos_1_fast(s0["momenta_pos_1"])

                pred_pos_0 = _tile_scalar(s0["pred_pos_0"])
                pred_pos_1 = _tile_pos_1_fast(s0["pred_pos_1"])

                if vector_embd_config.use_vector_embedding:
                    proc_pos_0 = _tile_scalar(s0["proc_pos_0"])
                    proc_pos_1 = _tile_pos_1_fast(s0["proc_pos_1"])
                    proc_idx = _tile_scalar(s0["proc_idx"])
                    type_pos_0 = _tile_scalar(s0["type_pos_0"])
                    type_pos_1 = _tile_pos_1_fast(s0["type_pos_1"])
                    type_idx = _tile_scalar(s0["type_idx"])

                # Diagram-token per_diagram mode: same broadcast pattern.
                has_diag = "diag_pos_0" in s0
                if has_diag:
                    diag_pos_0 = _tile_scalar(s0["diag_pos_0"])
                    diag_pos_1 = _tile_pos_1_fast(s0["diag_pos_1"])
                    diag_subidx = _tile_scalar(s0["diag_subidx"])
                    diag_proc_idx = _tile_scalar(s0["diag_proc_idx"])

                has_mass_values = "mass_values" in s0
                mass_values = _tile_scalar(s0["mass_values"]) if has_mass_values else None

                physics_mask_template = s0.get("physics_position_mask")
                if physics_mask_template is not None:
                    physics_mask_flat = physics_mask_template.repeat(B)
                    if pad_tokens > 0:
                        physics_mask_flat = torch.cat([
                            physics_mask_flat,
                            torch.zeros(
                                pad_tokens,
                                dtype=physics_mask_template.dtype,
                                device=physics_mask_template.device,
                            ),
                        ])
                    physics_position_mask = physics_mask_flat.unsqueeze(0)
                else:
                    physics_position_mask = None

            else:
                # Generic path — today's list-comp + torch.cat structure,
                # but with two vectorising rewrites that are bitwise-equal.
                input_ids_list = [s["input_ids"] for s in samples]

                special_tokens_pos = {}
                for tok in special_tokens_id.keys():
                    special_tokens_pos[tok + "_pos_0"] = [s[tok + "_pos_0"] for s in samples]
                    special_tokens_pos[tok + "_pos_1"] = [s[tok + "_pos_1"] for s in samples]

                momenta_pos_0_list = [s["momenta_pos_0"] for s in samples]
                momenta_pos_1_list = [s["momenta_pos_1"] for s in samples]

                if vector_embd_config.use_vector_embedding:
                    proc_pos_0_list = [s["proc_pos_0"] for s in samples]
                    proc_pos_1_list = [s["proc_pos_1"] for s in samples]
                    proc_idx_list = [s["proc_idx"] for s in samples]
                    type_pos_0_list = [s["type_pos_0"] for s in samples]
                    type_pos_1_list = [s["type_pos_1"] for s in samples]
                    type_idx_list = [s["type_idx"] for s in samples]

                # Diagram-token per_diagram mode: collect per-sample lists when
                # the field is present everywhere (mirrors mass_values guard).
                has_diag = all("diag_pos_0" in s for s in samples)
                if has_diag:
                    diag_pos_0_list = [s["diag_pos_0"] for s in samples]
                    diag_pos_1_list = [s["diag_pos_1"] for s in samples]
                    diag_subidx_list = [s["diag_subidx"] for s in samples]
                    diag_proc_idx_list = [s["diag_proc_idx"] for s in samples]

                has_mass_values = all("mass_values" in s for s in samples)
                mass_values_list = [s["mass_values"] for s in samples] if has_mass_values else None

                pred_pos_0_list = [s["pred_pos_0"] for s in samples]
                pred_pos_1_list = [s["pred_pos_1"] for s in samples]

                position_ids_list = [s["position_ids"] for s in samples]

                seq_lens = [t.numel() for t in input_ids_list]
                packed_seq_length = sum(seq_lens)
                if pad_sequence:
                    padded_seq_length = math.ceil(packed_seq_length / 8) * 8
                    pad_tokens = padded_seq_length - packed_seq_length
                    input_ids_list[-1] = torch.cat([
                        input_ids_list[-1],
                        torch.tensor(
                            [pad_token_id] * pad_tokens,
                            dtype=input_ids_list[-1].dtype,
                        ),
                    ])
                    seq_lens[-1] = input_ids_list[-1].numel()
                    position_ids_list[-1] = torch.cat([
                        position_ids_list[-1],
                        torch.arange(pad_tokens) + position_ids_list[-1][-1] + 1,
                    ])

                # Running-sum cu_seqlens fill — avoids the
                # torch.tensor(seq_lens) + cumsum CPU round-trip.
                cu_seqlens = torch.zeros(B + 1, dtype=torch.int32)
                acc = 0
                for i, L in enumerate(seq_lens):
                    acc += L
                    cu_seqlens[i + 1] = acc
                max_seqlen = max(seq_lens)

                input_ids = torch.cat(input_ids_list).unsqueeze(0)
                if strip_last_event_token:
                    momenta = torch.cat([ev[:-1] for ev in events]).unsqueeze(0)
                else:
                    momenta = torch.cat(events).unsqueeze(0)

                # Vectorised *_pos_1 offset: cat + repeat_interleave + add.
                # Equivalent to
                #   torch.cat([p + cu_seqlens[i] for i, p in enumerate(lst)])
                # but collapses B Python iterations into ~4 torch ops.
                cu_seqlens_i64 = cu_seqlens[:B].to(torch.int64)

                def _tile_pos_1_generic(per_sample_list):
                    flat = torch.cat(per_sample_list)
                    if flat.numel() == 0:
                        return flat
                    n_per_i = torch.tensor(
                        [p.numel() for p in per_sample_list],
                        dtype=torch.int64,
                    )
                    offsets = torch.repeat_interleave(cu_seqlens_i64, n_per_i).to(flat.dtype)
                    return flat + offsets

                for tok in special_tokens_id.keys():
                    pos_1_list = special_tokens_pos[tok + "_pos_1"]
                    special_tokens_pos[tok + "_pos_0"] = torch.cat(special_tokens_pos[tok + "_pos_0"])
                    special_tokens_pos[tok + "_pos_1"] = _tile_pos_1_generic(pos_1_list)

                momenta_pos_0 = torch.cat(momenta_pos_0_list)
                momenta_pos_1 = _tile_pos_1_generic(momenta_pos_1_list)

                if vector_embd_config.use_vector_embedding:
                    proc_pos_0 = torch.cat(proc_pos_0_list)
                    proc_pos_1 = _tile_pos_1_generic(proc_pos_1_list)
                    proc_idx = torch.cat(proc_idx_list)
                    type_pos_0 = torch.cat(type_pos_0_list)
                    type_pos_1 = _tile_pos_1_generic(type_pos_1_list)
                    type_idx = torch.cat(type_idx_list)

                if has_diag:
                    diag_pos_0 = torch.cat(diag_pos_0_list)
                    diag_pos_1 = _tile_pos_1_generic(diag_pos_1_list)
                    diag_subidx = torch.cat(diag_subidx_list)
                    diag_proc_idx = torch.cat(diag_proc_idx_list)

                if has_mass_values:
                    mass_values = torch.cat(mass_values_list)
                else:
                    mass_values = None

                pred_pos_0 = torch.cat(pred_pos_0_list)
                pred_pos_1 = _tile_pos_1_generic(pred_pos_1_list)

                position_ids = torch.cat(position_ids_list).unsqueeze(0)

                physics_masks_per_sample = [s.get("physics_position_mask") for s in samples]
                if all(m is not None for m in physics_masks_per_sample):
                    if physics_masks_per_sample[-1].numel() != input_ids.shape[-1] - sum(m.numel() for m in physics_masks_per_sample[:-1]):
                        pad_len = input_ids.shape[-1] - sum(m.numel() for m in physics_masks_per_sample)
                        if pad_len > 0:
                            last = physics_masks_per_sample[-1]
                            physics_masks_per_sample[-1] = torch.cat(
                                [last, torch.zeros(pad_len, dtype=last.dtype, device=last.device)]
                            )
                    physics_position_mask = torch.cat(physics_masks_per_sample).unsqueeze(0)
                else:
                    physics_position_mask = None

            # --- Shared: CFM draws, image inputs, output dict ---
            cfm_target_full = torch.cat(events)
            if predict_3vector:
                cfm_target = cfm_target_full[..., :3]
            else:
                cfm_target = cfm_target_full

            N = cfm_target.size(0)
            state_dim = cfm_target.size(-1)
            noise = coordinates.get_base_samples_pt(
                (1, N, state_dim), cfm_target.device, cfm_target.dtype
            ).squeeze(0)
            t = torch.rand(N, 1, dtype=cfm_target.dtype)
            xt, cfm_labels = coordinates.get_straight_trajectory_pt(noise, cfm_target, t)

            if full_noise_repeats > 1:
                xts, ts, labels_list = [xt], [t], [cfm_labels]
                for _ in range(full_noise_repeats - 1):
                    noise_i = coordinates.get_base_samples_pt(
                        (1, N, state_dim), cfm_target.device, cfm_target.dtype
                    ).squeeze(0)
                    t_i = torch.rand(N, 1, dtype=cfm_target.dtype)
                    xt_i, labels_i = coordinates.get_straight_trajectory_pt(noise_i, cfm_target, t_i)
                    xts.append(xt_i); ts.append(t_i); labels_list.append(labels_i)
                xt_stack = torch.stack(xts, dim=0)
                t_stack = torch.stack(ts, dim=0)
                cfm_labels_stack = torch.stack(labels_list, dim=0)
            else:
                xt_stack = None
                t_stack = None
                cfm_labels_stack = None

            img_list = [s.get("image", None) for s in samples]
            if all(x is not None for x in img_list):
                pixel_values = torch.cat(img_list, dim=0)
            else:
                pixel_values = None

            img_grid_list = [s.get("image_grid", None) for s in samples]
            if all(x is not None for x in img_grid_list):
                image_grid_thw = torch.cat(img_grid_list, dim=0)
            else:
                image_grid_thw = None

            if pixel_values is not None:
                image_masks_per_sample = [s.get("image_mask") for s in samples]
                if all(m is not None for m in image_masks_per_sample):
                    total_len = input_ids.shape[-1]
                    summed = sum(m.numel() for m in image_masks_per_sample)
                    if summed < total_len:
                        pad_len = total_len - summed
                        last = image_masks_per_sample[-1]
                        image_masks_per_sample[-1] = torch.cat(
                            [last, torch.zeros(pad_len, dtype=last.dtype, device=last.device)]
                        )
                    image_mask = torch.cat(image_masks_per_sample).unsqueeze(0)
                else:
                    image_mask = None
            else:
                image_mask = None

            # Mandatory keys — always emitted.
            output = {
                "input_ids": input_ids,
                "position_ids": position_ids,
                "cache_position": position_ids,
                "cu_seqlens": cu_seqlens,
                "max_seqlen": max_seqlen,
                "momenta": momenta,
                "momenta_pos_0": momenta_pos_0,
                "momenta_pos_1": momenta_pos_1,
                "cfm_labels": cfm_labels,
                "xt": xt,
                "t": t,
                "cfm_target": cfm_target,
                "pred_pos_0": pred_pos_0,
                "pred_pos_1": pred_pos_1,
                **special_tokens_pos,
            }
            # Optional keys — emitted only when the value is non-None.
            # Skipping None here saves ``_to_device_batch`` an iter
            # over dead entries and, for VL image fields in non-VL
            # runs (or suffix-only batches under PKV), avoids carrying
            # ``None`` values through the whole batch dict lifecycle.
            _optional = {
                "pixel_values": pixel_values,
                "image_grid_thw": image_grid_thw,
                "image_mask": image_mask,
            }
            for k, v in _optional.items():
                if v is not None:
                    output[k] = v
            if xt_stack is not None:
                output["xt_stack"] = xt_stack
                output["t_stack"] = t_stack
                output["cfm_labels_stack"] = cfm_labels_stack
            if physics_position_mask is not None:
                output["physics_position_mask"] = physics_position_mask
                # Derive replacement-routing indices once per batch.
                # ``physics_indices`` selects True positions in the
                # flattened ``(ΣT,)`` packed layout; ``prefix_indices``
                # selects the complement. Both partition ``[0, ΣT)`` and
                # are consumed by ``ReplacementWrapper.forward`` via the
                # side-channel attributes installed by the trainer.
                # See plan: collate-side precomputation, zero CPU work
                # in the model forward.
                _flat = physics_position_mask.view(-1)
                output["physics_indices"] = (
                    _flat.nonzero(as_tuple=True)[0].to(torch.int64)
                )
                output["prefix_indices"] = (
                    (~_flat).nonzero(as_tuple=True)[0].to(torch.int64)
                )
            if vector_embd_config.use_vector_embedding:
                output["proc_idx"] = proc_idx
                output["proc_pos_0"] = proc_pos_0
                output["proc_pos_1"] = proc_pos_1
                output["type_idx"] = type_idx
                output["type_pos_0"] = type_pos_0
                output["type_pos_1"] = type_pos_1
            if has_diag:
                output["diag_pos_0"] = diag_pos_0
                output["diag_pos_1"] = diag_pos_1
                output["diag_subidx"] = diag_subidx
                output["diag_proc_idx"] = diag_proc_idx
            if has_mass_values:
                output["mass_values"] = mass_values
            return output

        return collate_fn

    def _load_images(
        self,
        image_paths: list[str],
        llm_dir: str,
        log,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Load and preprocess one or more images for Qwen3-VL.

        ``log`` is the per-process child logger from
        ``get_component_logger("process", proc_folder)`` — every diagram
        loaded emits one or two INFO lines, which would otherwise bloat the
        main out.log.

        Returns pixel_values concatenated along the patch dim and
        image_grid_thw stacked with shape (num_images, 3).
        """
        from transformers import AutoImageProcessor

        img_preprocessor = AutoImageProcessor.from_pretrained(llm_dir)
        all_pixel_values = []
        all_grids = []
        for path in image_paths:
            log.info(f"Loading image from {path} for Qwen3-VL")
            assert os.path.exists(path), f"image_path {path} does not exist"
            image = Image.open(path).convert("RGB")
            image_inputs = img_preprocessor(images=image, return_tensors="pt")
            all_pixel_values.append(image_inputs["pixel_values"])
            all_grids.append(image_inputs["image_grid_thw"].squeeze())
            log.info(f"Loaded image with shape {image_inputs['pixel_values'].shape} from {path}")

        pixel_values = torch.cat(all_pixel_values, dim=0)
        image_grid = torch.stack(all_grids, dim=0)  # (num_images, 3)
        log.info(f"Total images: {len(image_paths)}, pixel_values: {pixel_values.shape}, grids: {image_grid.shape}")
        return pixel_values, image_grid

    def init_static_data(
        self,
        processor,
        special_tokens_id,
        vector_embd_config,
        llm_dir: Optional[str] = None,
        diagram_count_per_proc: Optional[list] = None,
    ):
        """Precompute static input data for each process dataset.

        For each process, builds the tokenized prompt template and position maps.
        Optionally loads Feynman diagram images for vision-language conditioning.

        When use_usr_prompt is True, the process string (e.g. "p p > e+ e- mu+ mu-")
        is included in the user prompt, providing textual process identification.
        When use_image_input is True, Feynman diagram PNGs are loaded and preprocessed
        for the vision encoder.
        """
        self.processor = processor
        self.special_tokens_id = special_tokens_id
        self.vector_embd_config = vector_embd_config
        # Stash llm_dir so :meth:`_rehydrate_static_for` can re-run the
        # image preprocessor after a prefix-cached phase has evicted
        # the per-process pixel_values to free host RAM. Captured here
        # rather than read from cfg because the model dir comes from
        # the model side, not from cfg directly.
        self._llm_dir_for_images = llm_dir

        use_usr_prompt = self.cfg.get("use_usr_prompt", False)
        use_image_input = self.cfg.get("use_image_input", False)
        use_diagram_text = self.cfg.get("use_diagram_text", False)
        proc_str_format = self.cfg.get("proc_str_format", "in_interm_out")
        _accepted_formats = ("in_interm_out", "in_out")
        if proc_str_format not in _accepted_formats:
            raise ValueError(
                f"proc_str_format={proc_str_format!r} not accepted. "
                f"Accepted: {list(_accepted_formats)}."
            )

        for i_ds, ds in enumerate(self.datasets):
            ds: PartonDataset
            # Per-process child logger; routes image-load and template-dump
            # chatter into logs/processes/{proc_folder}.log instead of out.log.
            proc_folder = list(self.cfg.data.procs.keys())[i_ds]
            proc_log = get_component_logger("process", proc_folder)

            # When using user prompt, pick the In->[Interm]->Out form
            # (ds.proc_str, default) or the In->Out form (ds.madgraph_process).
            if not use_usr_prompt:
                user_prompt = ""
            elif proc_str_format == "in_out":
                user_prompt = ds.madgraph_process
            else:
                user_prompt = ds.proc_str

            # Append diagram text representations to the user prompt
            if use_diagram_text:
                text_paths = self.cfg.data.procs[proc_folder].get("diagram_text_paths", None)
                assert text_paths is not None and len(text_paths) > 0, (
                    f"use_diagram_text=True but no text diagrams found for process '{proc_folder}'"
                )
                diagram_texts = []
                for path in text_paths:
                    with open(path) as f:
                        diagram_texts.append(f.read().strip())
                user_prompt = user_prompt + "\n" + "\n".join(diagram_texts)

            # Load images if configured
            image = None
            image_grid = None
            if use_image_input:
                image_paths = self.cfg.data.procs[proc_folder].get("image_paths", None)
                assert image_paths is not None and len(image_paths) > 0, (
                    f"use_image_input=True but no images found for process '{proc_folder}'"
                )
                assert llm_dir is not None, (
                    "llm_dir is required when use_image_input=True"
                )
                image_paths = list(image_paths)  # OmegaConf ListConfig -> list
                image, image_grid = self._load_images(image_paths, llm_dir, log=proc_log)

            # Per_diagram mode: hand each dataset its own diagram count so
            # gen_static_inputs can insert the right number of <|diagram|>
            # slots in the prompt template. Indexed by the process's
            # ``proc_id`` (which matches the DiagramSet's leading axis).
            diag_count = None
            if diagram_count_per_proc is not None and ds.proc_id is not None:
                diag_count = int(diagram_count_per_proc[ds.proc_id])

            ds.init_static_data(
                func=hydra_instantiate(self.cfg.data.static_data_func),
                processor=processor,
                special_tokens_id=special_tokens_id,
                vector_embd_config=vector_embd_config,
                pad_sequence=self.cfg.pad_sequence,
                minimalistic_chat_template=self.cfg.minimalistic_chat_template,
                user_prompt=user_prompt,
                strip_last_event_token=self.cfg.strip_last_event_token,
                image=image,
                image_grid=image_grid,
                diagram_count=diag_count,
            )

    def _rehydrate_static_for(self, ds) -> None:
        """Re-load Feynman-diagram images for one dataset.

        Reverses :meth:`BaseData.evict_prefix_only_static` for the
        Qwen3-VL backbone: re-runs the image preprocessor (the slow
        part — ~30 min for ~1500 procs at 13–36 diagrams each) and
        recomputes ``image_mask`` from the cached ``input_ids``
        template (formula matches
        :meth:`StaticDataQwen3VL.gen_static_inputs`). Writes the three
        prefix-only keys back into ``ds._full_static_data.data`` so a
        subsequent :meth:`restore_full_static_data` sees an intact
        Full stash.
        """
        full = getattr(ds, "_full_static_data", None)
        if full is None:
            return  # not a prefix-cached dataset; nothing to do

        if not self.cfg.get("use_image_input", False):
            from src.data.static_data import _PREFIX_ONLY_KEYS
            missing = [k for k in _PREFIX_ONLY_KEYS if k not in full.data]
            raise RuntimeError(
                f"PartonData._rehydrate_static_for: ds proc_id="
                f"{getattr(ds, 'proc_id', '?')} is missing prefix-only "
                f"keys {missing} but use_image_input=False — eviction "
                "should not have removed them."
            )

        # Look up this dataset's proc_folder via index parity with
        # cfg.data.procs (same construction as init_static_data).
        i_ds = self.datasets.index(ds)
        proc_folder = list(self.cfg.data.procs.keys())[i_ds]
        proc_log = get_component_logger("process", proc_folder)

        image_paths = self.cfg.data.procs[proc_folder].get("image_paths", None)
        if image_paths is None or len(image_paths) == 0:
            raise RuntimeError(
                f"_rehydrate_static_for: proc_folder={proc_folder!r} has "
                f"no image_paths in cfg.data.procs (use_image_input=True)."
            )
        image_paths = list(image_paths)

        llm_dir = getattr(self, "_llm_dir_for_images", None)
        if llm_dir is None:
            raise RuntimeError(
                "_rehydrate_static_for: self._llm_dir_for_images is unset; "
                "init_static_data must have been called with llm_dir before "
                "evict/rehydrate are used."
            )

        image, image_grid = self._load_images(image_paths, llm_dir, log=proc_log)

        # Recompute image_mask from the cached input_ids; same formula
        # as StaticDataQwen3VL.gen_static_inputs (gen_static_data.py).
        input_ids = full.data.get("input_ids")
        if input_ids is None:
            raise RuntimeError(
                f"_rehydrate_static_for: ds proc_id="
                f"{getattr(ds, 'proc_id', '?')} has no 'input_ids' in "
                "_full_static_data — cannot rebuild image_mask."
            )
        image_token_str = getattr(
            self.processor.tokenizer, "image_token", "<|image_pad|>",
        )
        image_token_id = self.processor.tokenizer.convert_tokens_to_ids(
            image_token_str
        )
        image_mask = (input_ids == image_token_id)

        full.data["image"] = image
        full.data["image_grid"] = image_grid
        full.data["image_mask"] = image_mask

    def _make_dataloader(
        self,
        dataset,
        sampler: MultiDatasetBatchSampler,
        collate_fn,
    ) -> DataLoader:
        num_workers = self.cfg.dataloader.num_workers
        return DataLoader(
            dataset,
            batch_sampler=sampler,
            collate_fn=collate_fn,
            num_workers=num_workers,
            pin_memory=self.cfg.dataloader.pin_memory,
            persistent_workers=self.cfg.dataloader.persistent_workers and num_workers > 0,
            prefetch_factor=self.cfg.dataloader.prefetch_factor if num_workers > 0 else None,
            multiprocessing_context="fork" if num_workers > 0 else None,
        )

    def create_dataloaders(self):
        """Create train and validation DataLoaders for multi-process training.

        Each batch contains events from a single process (required because different
        processes have different numbers of outgoing particles and thus different
        sequence lengths). Training batches are interleaved across processes.
        """
        # Guard against SuffixStaticData leaking from a prior prefix-
        # cached phase into a non-PKV phase. _teardown_phase_loaders
        # and restore_full_static_data are the intended restoration
        # points; if either was skipped the rebuilt loaders would bind
        # to pre-sliced static data and emit malformed batches.
        from src.data.static_data import SuffixStaticData
        for ds in self.datasets:
            if isinstance(ds.static_data, SuffixStaticData):
                raise RuntimeError(
                    f"dataset {getattr(ds, 'proc_id', '?')} still holds "
                    "SuffixStaticData when create_dataloaders was called. "
                    "A prior prefix-cached phase did not restore Full "
                    "static data — see _teardown_phase_loaders and "
                    "restore_full_static_data."
                )

        pad_token_id = self.processor.tokenizer.pad_token_id

        dyn_sub = self.cfg.data.get("dynamic_subsample", None)
        if self.cfg.data.subsample is not None and dyn_sub is not None:
            raise ValueError(
                "data.subsample and data.dynamic_subsample are mutually exclusive; "
                "set at most one (or leave both null to use the full dataset)."
            )

        train_ds = self._get_concat_train_dataset()
        val_ds = self._get_concat_val_dataset()

        # DDP: distribute batches across ranks
        ddp = self.cfg.backend.ddp
        rank = get_rank() if ddp else 0
        world_size = get_world_size() if ddp else 1

        train_order, train_group_size = resolve_sampler_order_and_group(
            one_process_per_batch=self.cfg.training.one_process_per_batch,
            batch_process_order=self.cfg.training.batch_process_order,
            same_process_grad_accum=self.cfg.training.same_process_grad_accum,
            gradient_accumulation_steps=self.cfg.training.gradient_accumulation_steps,
        )
        # Per-epoch train sampling cap.  ``dyn_sub`` (== ``cap``) is the
        # whole-partition unit; the train sampler should only see the
        # train fraction of it.  Without this multiplication, the per-
        # epoch train cap would silently equal the full ``cap``, which
        # over-trains (and is inconsistent with the val/test fixed
        # slices set up in ``partonlevel/dataset.py``).
        max_train_per_proc = (
            int(dyn_sub * self.cfg.data.train_test_val[0]) if dyn_sub is not None else None
        )
        train_sampler = MultiDatasetBatchSampler(
            dataset_lengths=[len(ds) for ds in train_ds.datasets],
            shuffle=True,
            batch_size=self.cfg.training.batch_size,
            drop_last=True,
            one_process_per_batch=self.cfg.training.one_process_per_batch,
            batch_process_order=train_order,
            group_size=train_group_size,
            rank=rank,
            world_size=world_size,
            max_per_dataset_per_epoch=max_train_per_proc,
        )
        if dyn_sub is not None:
            LOGGER.info(
                f"Dynamic subsample: cap={dyn_sub} per process; per-epoch "
                f"train sampler draws {max_train_per_proc} events per process "
                f"(train ratio {self.cfg.data.train_test_val[0]}). "
                f"val/test partitions are fixed slices (see dataset.py)."
            )
        # Val loader: hardcoded sequential/group_size=1 so downstream
        # per-process attribution in `_compute_test_mse` stays valid.
        val_sampler = MultiDatasetBatchSampler(
            dataset_lengths=[len(ds) for ds in val_ds.datasets],
            shuffle=False,
            batch_size=self.cfg.training.val_batch_size,
            drop_last=True,
            one_process_per_batch=True,
            batch_process_order="sequential",
            rank=rank,
            world_size=world_size,
        )

        collate_kwargs = dict(
            pad_token_id=pad_token_id,
            special_tokens_id=self.special_tokens_id,
            vector_embd_config=self.vector_embd_config,
            pad_sequence=self.cfg.pad_sequence,
        )

        train_collate = self._get_collate_fct(rotation_augmentation=True, **collate_kwargs)
        val_collate = self._get_collate_fct(rotation_augmentation=False, **collate_kwargs)

        self.train_loader = self._make_dataloader(train_ds, train_sampler, train_collate)
        self.val_loader = self._make_dataloader(val_ds, val_sampler, val_collate)

        # Canonical proc_id list per loader: the filtered dataset list this
        # loader actually iterates. Consumers (Trainer._validate,
        # _compute_test_mse) use this to size aggregators and key
        # per-process metrics — so a hold-out process filtered out by
        # _get_concat_*_dataset cannot appear as a metric key.
        self.train_loader.active_proc_ids = [int(d._proc_id_cached) for d in train_ds.datasets]
        self.val_loader.active_proc_ids = [int(d._proc_id_cached) for d in val_ds.datasets]

        LOGGER.info(f"Created train loader with {len(self.train_loader)} batches")
        LOGGER.info(f"Created val loader with {len(self.val_loader)} batches")

    def create_single_process_dataloaders(
        self,
        ds: PartonDataset,
        batch_size: int,
        val_batch_size: int,
    ) -> tuple[DataLoader, Optional[DataLoader]]:
        """Create isolated train/val DataLoaders for a single process.

        Used during embedding finetuning: trains only the process embedding vector
        for an excluded process, so only that process's data is needed.
        """
        from src.experiments.data import EventConcatDataset

        pad_token_id = self.processor.tokenizer.pad_token_id
        train_sub = ds.get_train_dataset()
        val_sub   = ds.get_val_dataset()

        train_ds = EventConcatDataset([train_sub])
        val_ds   = EventConcatDataset([val_sub]) if len(val_sub) > 0 else None

        collate_kwargs = dict(
            pad_token_id=pad_token_id,
            special_tokens_id=self.special_tokens_id,
            vector_embd_config=self.vector_embd_config,
            pad_sequence=self.cfg.pad_sequence,
        )
        # Mirror create_dataloaders' per-epoch cap so the finetune sampler
        # draws ``int(dyn_sub * train_test_val[0])`` events per epoch from
        # the (held-out) proc's train_pool — same pattern as main training.
        dyn_sub = self.cfg.data.get("dynamic_subsample", None)
        max_per_proc = (
            int(dyn_sub * self.cfg.data.train_test_val[0])
            if dyn_sub is not None else None
        )
        train_loader = self._make_dataloader(
            train_ds,
            MultiDatasetBatchSampler(
                dataset_lengths=[len(train_ds)],
                shuffle=True,
                batch_size=batch_size,
                drop_last=True,
                one_process_per_batch=True,
                batch_process_order="interleaved",
                max_per_dataset_per_epoch=max_per_proc,
            ),
            self._get_collate_fct(rotation_augmentation=True, **collate_kwargs),
        )
        train_loader.active_proc_ids = [int(ds.proc_id)]
        val_loader = None
        if val_ds is not None:
            val_loader = self._make_dataloader(
                val_ds,
                MultiDatasetBatchSampler(
                    dataset_lengths=[len(val_ds)],
                    shuffle=False,
                    batch_size=val_batch_size,
                    drop_last=True,
                    one_process_per_batch=True,
                    batch_process_order="sequential",
                ),
                self._get_collate_fct(rotation_augmentation=False, **collate_kwargs),
            )
            val_loader.active_proc_ids = [int(ds.proc_id)]
        return train_loader, val_loader

    def create_test_loader(self) -> torch.utils.data.DataLoader:
        pad_token_id = self.processor.tokenizer.pad_token_id
        test_ds = self._get_concat_test_dataset()
        # DDP-aware: each rank gets 1/world_size of every process's events.
        # Mirrors the train/val sampler setup in ``create_dataloaders``.
        # Single-rank behavior is unchanged because the sampler defaults to
        # rank=0, world_size=1.
        ddp = self.cfg.backend.ddp
        rank = get_rank() if ddp else 0
        world_size = get_world_size() if ddp else 1
        test_sampler = MultiDatasetBatchSampler(
            dataset_lengths=[len(ds) for ds in test_ds.datasets],
            shuffle=False,
            batch_size=self.cfg.training.val_batch_size,
            drop_last=True,
            one_process_per_batch=True,
            batch_process_order="sequential",
            rank=rank,
            world_size=world_size,
        )
        collate_kwargs = dict(
            pad_token_id=pad_token_id,
            special_tokens_id=self.special_tokens_id,
            vector_embd_config=self.vector_embd_config,
            pad_sequence=self.cfg.pad_sequence,
        )
        test_collate = self._get_collate_fct(rotation_augmentation=False, **collate_kwargs)
        loader = self._make_dataloader(test_ds, test_sampler, test_collate)
        loader.active_proc_ids = [int(d._proc_id_cached) for d in test_ds.datasets]
        return loader

    def create_test_loader_suffix_only(
        self, prefix_kv_cache
    ) -> torch.utils.data.DataLoader:
        """Test loader that emits suffix-only packed-varlen batches plus
        per-layer prefix KV tensors, for use with a precomputed prefix
        cache.

        Mirrors :meth:`create_test_loader` but swaps the collate for
        :meth:`BaseData._get_collate_fct_suffix_only`, which strips the
        first ``prefix_kv_cache.prefix_lens[proc_id]`` tokens of each
        sample and packs the per-process prefix K,V into the batch.

        ``one_process_per_batch=True`` + ``batch_process_order="sequential"``
        is retained so the evaluator can attribute each batch to a
        single process via the per-sampler block layout (the new
        collate no longer emits ``proc_idx_scalar``).

        Also swaps each dataset's ``static_data`` from Full to
        :class:`SuffixStaticData` so the DataLoader worker doesn't
        pickle prefix-only fields (image tensors, full-seq input_ids)
        per sample. The caller is responsible for invoking
        :meth:`restore_full_static_data` (inherited from
        :class:`BaseData`) after the test loop completes — otherwise
        the Suffix binding leaks into any subsequent non-PKV operation.
        """
        if getattr(self.cfg, "pad_sequence", False):
            raise ValueError(
                "evaluation.prefix_cache.enabled=true is incompatible with "
                "cfg.pad_sequence=true: the suffix-only collate requires "
                "non-padded per-sample lengths. Set pad_sequence=false or "
                "evaluation.prefix_cache.enabled=false."
            )

        # Swap Full → Suffix per-dataset. Same helper the training-side
        # setup in :meth:`BaseExperiment._install_suffix_only_loaders`
        # uses, so the lifecycle (stash/restore via ``_full_static_data``)
        # is consistent across train and eval paths.
        self.swap_in_suffix_static_data(
            prefix_kv_cache=prefix_kv_cache,
            special_tokens_id=self.special_tokens_id,
        )

        pad_token_id = self.processor.tokenizer.pad_token_id
        test_ds = self._get_concat_test_dataset()
        ddp = self.cfg.backend.ddp
        rank = get_rank() if ddp else 0
        world_size = get_world_size() if ddp else 1
        test_sampler = MultiDatasetBatchSampler(
            dataset_lengths=[len(ds) for ds in test_ds.datasets],
            shuffle=False,
            batch_size=self.cfg.training.val_batch_size,
            drop_last=True,
            one_process_per_batch=True,          # stable block layout for proc attribution
            batch_process_order="sequential",
            rank=rank,
            world_size=world_size,
        )
        collate_kwargs = dict(
            pad_token_id=pad_token_id,
            special_tokens_id=self.special_tokens_id,
            vector_embd_config=self.vector_embd_config,
            pad_sequence=False,
            prefix_kv_cache=prefix_kv_cache,
        )
        test_collate = self._get_collate_fct_suffix_only(
            rotation_augmentation=False, **collate_kwargs
        )
        loader = self._make_dataloader(test_ds, test_sampler, test_collate)
        loader.active_proc_ids = [int(d._proc_id_cached) for d in test_ds.datasets]
        return loader

    def del_data_loaders(self) -> None:
        import gc
        del self.train_loader; self.train_loader = None
        del self.val_loader; self.val_loader = None
        gc.collect()
        LOGGER.info("Data loaders cleaned up")
