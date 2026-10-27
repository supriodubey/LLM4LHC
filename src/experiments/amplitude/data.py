"""
Data manager of the amplitude-regression experiment: AmplitudeData.

Extends the parton-level data manager PartonData (loading, uniform momentum
normalisation, samplers, prompt templates, prefix-KV loaders) with:

  * AmplitudeDataset per process: momenta of all particles, log|M|^2, alpha_s.
  * The target standardisation, fitted on training processes only
    (fit_target_standardisation):
        target = (log|M|^2 - mu_n) / sigma,   mu_n = a + b n  (n = final-state
    multiplicity), one global sigma. mu_n depends on n alone, which every
    process's definition fixes, so held-out processes use it without leaking
    their amplitudes; a per-process mean would remove exactly the level the
    process conditioning has to predict. One sigma for all n: in an ablation, a
    sigma per n extrapolated worst.
  * log alpha_s standardised on training events (particle-adapter input).
  * amplitude.momentum_scaling: the cfm_head per-component normalisation of the
    momenta (default) or one global scale (unit RMS, nothing subtracted).
  * A collate that carries amp_target, log_alpha_s (particle adapter or the
    alpha_s token at <|event_start|>) and momenta_event_idx (which event each
    momentum slot belongs to), without CFM draws (a copy of the cfm_head
    collate, see _collate_without_cfm_draws); with
    amplitude.rotation_augmentation a random azimuthal rotation per training
    event (phi shift in the cfm_head coordinates, (px', py') rotation in the
    partonic frame).
    The prefix-KV suffix-only collate calls this collate internally, so both
    paths carry the same keys.
"""

from __future__ import annotations

import json
import math
import os
from typing import Optional

import numpy as np
import torch

from src.experiments.amplitude.dataset import AmplitudeDataset, alpha_s_input_mode
from src.experiments.dataset import DatasetPlottingConfig
from src.experiments.partonlevel.data import PartonData
from src.models.base_config import VectorEmbeddingConfig
from src.utils.misc import get_rank, get_world_size
from src.utils.sampler import MultiDatasetBatchSampler, resolve_sampler_order_and_group
from src.utils.logger import LOGGER, get_component_logger
from src.utils.misc import is_main_process


MOMENTUM_SCALINGS = ("per_component", "global_scale", "global_median", "partonic_frame")
# events per training process entering the global scale; bounds the cost on
# the full split
SCALE_EVENTS_PER_PROCESS = 2000


def global_momentum_scale(train_events: list[torch.Tensor], statistic: str = "rms") -> float:
    """One momentum scale for all four components: the RMS sqrt(<x^2>) over the
    (E, px, py, pz) of every particle in the first SCALE_EVENTS_PER_PROCESS
    training events of each training process, so the inputs have unit RMS.
    No shift, so each four-vector stays a four-vector up to one factor
    (masses, p_i.p_j and every other invariant are only rescaled); as the
    L-GATr and LLoCa amplitude code. statistic="median" takes the median
    |component| instead, which leaves inputs with RMS ~13
    (amplitude.momentum_scaling=global_median)."""
    pooled = torch.cat([ev[:SCALE_EVENTS_PER_PROCESS, :, :4].reshape(-1) for ev in train_events])
    if statistic == "median":
        return float(np.median(np.abs(pooled.cpu().numpy())))
    return float(pooled.double().pow(2).mean().sqrt())


def fit_target_standardisation(log_me2_by_n: dict[int, list[np.ndarray]]) -> tuple[float, float, float]:
    """mu_n = a + b n from a straight-line fit to the per-multiplicity means of
    the pooled training events, and sigma = std of all residuals."""
    if len(log_me2_by_n) < 2:
        raise ValueError(f"mu_n = a + b n needs training processes of >= 2 multiplicities, "
                         f"got {sorted(log_me2_by_n)}")
    ns = np.array(sorted(log_me2_by_n), dtype=np.float64)
    means = np.array([np.concatenate(log_me2_by_n[int(n)]).mean() for n in ns])
    b, a = np.polyfit(ns, means, deg=1)
    resid = np.concatenate([np.concatenate(log_me2_by_n[int(n)]) - (a + b * n) for n in ns])
    return float(a), float(b), float(resid.std())


class AmplitudeData(PartonData):
    """PartonData for the amplitude experiment."""

    @torch.no_grad()
    def load_and_preprocess(self, processes_meta: dict, exclude_from_training: list[str],
                            finetune_split: Optional[list] = None):
        for folder, entry in self.cfg.data.procs.items():
            meta = processes_meta[folder]
            get_component_logger("process", folder).info(
                f"Loading amplitude data for '{folder}' ({meta['madgraph_process']})")
            ds = AmplitudeDataset(
                coordinates=self.coordinates,
                data_path=entry["data_path"],
                masses=meta["masses"],
                proc_id=meta["proc_id"],
                type_idx=meta["type_idx"],
                proc_str=meta["proc_str"],
                madgraph_process=meta["madgraph_process"],
                n_incoming=meta["n_incoming"],
                plotting_config=DatasetPlottingConfig(
                    plot_title=meta["proc_str"],
                    obs_names_index=meta["incoming_names"] + meta["outgoing_names"]),
            )
            held = folder in exclude_from_training
            ds.load(self.cfg, exclude_from_training=held,
                    finetune_split=finetune_split if held else None)
            self.datasets.append(ds)
        self._fit_standardisation(exclude_from_training)
        self.setup_normalization()
        self.normalize()

    def _normalisation_datasets(self) -> list:
        """Training processes with events; the held-out processes' finetune pools
        (embed_finetuning) stay out of the statistics, as in PartonData."""
        return [ds for ds in self.datasets if ds.train_events.shape[0] > 0
                and not getattr(ds, "is_finetune_excluded", False)]

    @torch.no_grad()
    def setup_normalization(self) -> None:
        """``amplitude.momentum_scaling``: ``per_component`` is the parton
        experiment's normalisation, unchanged; ``global_scale`` divides every
        component by global_momentum_scale (unit RMS) and subtracts nothing;
        ``partonic_frame`` (events already in the partonic rest frame / sqrt(shat),
        dataset.to_partonic_frame) does the same for the four components and
        standardises the appended log shat with its own mean / std. With the
        cfm_head coordinates (log pT, phi, eta, log m^2), per_component is the cfm_head
        normalisation with the statistics taken from the OUTGOING particles only,
        as in the cfm_head data: the incoming partons (pT = 0, so log pT and eta sit
        at their clamps) would otherwise dominate the pooled std; they are
        normalised with the outgoing statistics.
        normalization.pt records the choice, and a resumed run must match it."""
        scaling = self.cfg.amplitude.momentum_scaling
        norm_path = os.path.join(self.cfg.run_dir, "normalization.pt")
        saved = (torch.load(norm_path, weights_only=False, map_location="cpu")
                 if os.path.isfile(norm_path) else None)
        if saved is not None and saved.get("momentum_scaling", "per_component") != scaling:
            raise ValueError(f"{norm_path} was written with momentum_scaling="
                             f"{saved.get('momentum_scaling', 'per_component')!r}, the config now "
                             f"says {scaling!r}; use a new run_dir or delete the file.")
        dim = next(ds.train_events.shape[-1] for ds in self.datasets if ds.train_events.ndim == 3)
        if saved is not None and saved["global_mean"].numel() != dim:
            raise ValueError(f"{norm_path} holds {saved['global_mean'].numel()} input features, the "
                             f"data now has {dim} (amplitude.alpha_s_input / momentum_scaling changed?); "
                             "use a new run_dir")
        if saved is not None and saved.get("coordinates", self.cfg.coordinates) != self.cfg.coordinates:
            raise ValueError(f"{norm_path} was written for coordinates={saved['coordinates']!r}, "
                             f"the config now says {self.cfg.coordinates!r}")
        if scaling == "per_component" and self.cfg.coordinates == "Fourmomenta":
            super().setup_normalization()
            return
        if saved is not None:
            mean, std = saved["global_mean"], saved["global_std"]
        elif scaling == "per_component":
            outgoing = [ds.train_events[:, ds.first_outgoing_slot:].reshape(-1, ds.train_events.shape[-1])
                        for ds in self._normalisation_datasets()]
            std, mean = torch.std_mean(torch.cat(outgoing), dim=0)
            std[std == 0] = 1.0
            for idx in self.coordinates.angle_indices:          # phi: periodic, left as is
                mean[idx], std[idx] = 0.0, 1.0
        else:
            train = [ds.train_events for ds in self._normalisation_datasets()]
            scale = global_momentum_scale(train, "median" if scaling == "global_median" else "rms")
            dim, dtype = train[0].shape[-1], train[0].dtype    # as PartonData's std_mean
            mean, std = torch.zeros(dim, dtype=dtype), torch.full((dim,), scale, dtype=dtype)
            if scaling == "partonic_frame":                   # column 4: log shat, one per event
                log_shat = torch.cat([ev[:SCALE_EVENTS_PER_PROCESS, 0, 4] for ev in train])
                mean[4], std[4] = log_shat.mean(), log_shat.std()
            if alpha_s_input_mode(self.cfg.amplitude.alpha_s_input) == "particles":   # last column: log alpha_s
                log_as = torch.cat([ev[:, 0, -1] for ev in train])
                mean[-1], std[-1] = log_as.mean(), log_as.std()
        if saved is None and self.cfg.get("save", True) and is_main_process():
            os.makedirs(self.cfg.run_dir, exist_ok=True)
            torch.save({"global_mean": mean, "global_std": std, "momentum_scaling": scaling,
                        "coordinates": self.cfg.coordinates}, norm_path)
        if scaling == "per_component":
            LOGGER.info(f"[amplitude] {self.cfg.coordinates}, statistics of the outgoing particles: "
                        f"mean {mean.tolist()}, std {std.tolist()}")
        else:
            LOGGER.info(f"[amplitude] momentum_scaling={scaling}: (E, px, py, pz) / {float(std[0]):.4f}"
                        + (" (units of sqrt(shat))" if scaling == "partonic_frame" else " GeV")
                        + ", nothing subtracted"
                        + (f"; log shat: mean {float(mean[4]):.3f}, std {float(std[4]):.3f}"
                           if scaling == "partonic_frame" else ""))
        for ds in self.datasets:
            self.means.append(mean.unsqueeze(0).expand(ds.n_momenta, -1).clone())
            self.stds.append(std.unsqueeze(0).expand(ds.n_momenta, -1).clone())

    def _fit_standardisation(self, exclude_from_training: list[str]) -> None:
        folders = list(self.cfg.data.procs.keys())
        train = [ds for f, ds in zip(folders, self.datasets) if f not in exclude_from_training]
        if not train:
            raise ValueError("no training processes: every loaded process is excluded")
        by_n: dict[int, list[np.ndarray]] = {}
        for ds in train:
            by_n.setdefault(ds.n_final, []).append(ds.train_log_me2)
        fixed = self.cfg.amplitude.get("target_standardisation", None)
        if fixed is None:
            a, b, sigma = fit_target_standardisation(by_n)
        else:            # e.g. a single training process: one multiplicity, no fit
            a, b, sigma = float(fixed["a"]), float(fixed["b"]), float(fixed["sigma"])
        la = np.log(np.concatenate([ds.train_alpha_s for ds in train]))
        la_mean, la_sd = float(la.mean()), float(la.std())
        if la_sd == 0:
            if (self.cfg.amplitude.log_alpha_s_into_adapter
                    or alpha_s_input_mode(self.cfg.amplitude.alpha_s_input) != "none"):
                raise ValueError("log alpha_s is constant on the training events (constant-"
                                 "alpha_s file?) but it is an input (amplitude.alpha_s_input or "
                                 "amplitude.log_alpha_s_into_adapter)")
            la_sd = 1.0      # input not read (the collate does not carry it)
        for ds in self.datasets:
            ds.mu_n, ds.sigma = a + b * ds.n_final, sigma
            ds.log_alpha_mean, ds.log_alpha_sd = la_mean, la_sd
        self.target_standardisation = {"a": a, "b": b, "sigma": sigma,
                                       "log_alpha_mean": la_mean, "log_alpha_sd": la_sd}
        LOGGER.info(f"[amplitude] target mu_n = {a:.4f} + {b:.4f} n, sigma = {sigma:.4f} "
                    + (f"(fitted on {len(train)} training processes, n = {sorted(by_n)})"
                       if fixed is None else "(fixed by amplitude.target_standardisation)"))
        # A resumed / warm-started run must see the standardisation its
        # checkpoint was trained with (setup_normalization likewise reloads
        # normalization.pt): refuse a silent change of the data config.
        path = os.path.join(self.cfg.run_dir, "target_standardisation.json")
        if os.path.isfile(path):
            with open(path) as f:
                saved = json.load(f)
            changed = {k: (saved.get(k), v) for k, v in self.target_standardisation.items()
                       if saved.get(k) is None or not np.isclose(saved[k], v, rtol=1e-9, atol=0)}
            if changed:
                raise ValueError(f"{path} was written with a different target standardisation "
                                 f"(saved, now): {changed}. The data config (processes, split, "
                                 "events) changed since; use a new run_dir or delete the file.")
        elif self.cfg.get("save", True) and is_main_process():
            os.makedirs(self.cfg.run_dir, exist_ok=True)
            with open(path, "w") as f:
                json.dump(self.target_standardisation, f, indent=1)

    def train_events_per_process_per_epoch(self) -> int | None:
        """``data.train_events_per_epoch`` fresh events per process per epoch
        from the train pool (the parton experiment's per-epoch resampling, with
        the draw size set independently of the val / test slices); without it,
        the parton experiment's rule: the train fraction of data.dynamic_subsample,
        or None (every training event)."""
        n = self.cfg.data.get("train_events_per_epoch", None)
        if n is not None:
            return int(n)
        dyn_sub = self.cfg.data.get("dynamic_subsample", None)
        return int(dyn_sub * self.cfg.data.train_test_val[0]) if dyn_sub is not None else None

    def _check_frame_rotation(self) -> None:
        """The partonic-frame rotation acts on the standardised inputs. It is the
        physical rotation of (px', py') only if both share one scale and nothing
        is subtracted, as momentum_scaling=partonic_frame sets them; raise
        otherwise."""
        for ds, mean, std in zip(self.datasets, self.means, self.stds):
            if bool(mean[:, 1:3].ne(0).any()) or not torch.equal(std[:, 1], std[:, 2]):
                raise ValueError(f"{ds.data_path}: (px', py') standardised with mean {mean[0, 1:3].tolist()}, "
                                 f"std {std[0, 1:3].tolist()}; rotating them is not a physical rotation")

    def _get_collate_fct(self, **kwargs):
        # No CFM draws. amplitude.rotation_augmentation (the cfm_head training default):
        # one random azimuthal rotation per training event, the same for all its
        # particles, exact because |M|^2 is invariant; callers pass True only for
        # the training loaders. The cfm_head coordinates: the base collate shifts the phi
        # column. Partonic frame: (px', py') rotated below, after the base collate;
        # nothing is subtracted and both share one scale, so rotating the
        # standardised inputs is the physical rotation (_check_frame_rotation),
        # and the incoming partons (px' = py' = 0) stay unchanged. The experiment
        # refuses every other combination (z-scored components do not rotate).
        rotate = (bool(kwargs.get("rotation_augmentation", False))
                  and bool(self.cfg.amplitude.rotation_augmentation))
        rotate_frame = rotate and self.cfg.amplitude.momentum_scaling == "partonic_frame"
        if rotate_frame:
            self._check_frame_rotation()
        kwargs["rotation_augmentation"] = rotate and not rotate_frame
        base_collate = self._collate_without_cfm_draws(**kwargs)
        # log alpha_s per event when the particle adapter or the alpha_s token
        # at <|event_start|> reads it; the slot flags only for the adapter
        with_alpha = (bool(self.cfg.amplitude.log_alpha_s_into_adapter)
                      or alpha_s_input_mode(self.cfg.amplitude.alpha_s_input) == "event_token")
        with_adapter = bool(self.cfg.amplitude.particle_adapter)

        @torch.no_grad()
        def collate_fn(samples):
            batch = base_collate(samples)
            batch["amp_target"] = torch.stack([s["amp_target"] for s in samples])
            if with_alpha:
                batch["log_alpha_s"] = torch.stack([s["log_alpha_s"] for s in samples])
            # event index of every momentum slot, in momenta_pos order: the
            # base collate concatenates the samples' slots in sample order
            n_slots = torch.tensor([s["momenta_pos_1"].numel() for s in samples])
            batch["momenta_event_idx"] = torch.repeat_interleave(torch.arange(len(samples)), n_slots)
            if batch["momenta_event_idx"].numel() != batch["momenta_pos_1"].numel():
                raise RuntimeError("momenta_event_idx does not match the packed momentum slots")
            if rotate_frame:
                p = batch["momenta"][0]
                if p.shape[0] != batch["momenta_event_idx"].numel():
                    raise RuntimeError("momenta rows do not match the packed momentum slots")
                angle = 2.0 * torch.pi * torch.rand(len(samples), dtype=p.dtype)
                cos, sin = (f(angle)[batch["momenta_event_idx"]] for f in (torch.cos, torch.sin))
                rotated = p.clone()
                rotated[:, 1] = cos * p[:, 1] - sin * p[:, 2]
                rotated[:, 2] = sin * p[:, 1] + cos * p[:, 2]
                batch["momenta"] = rotated.unsqueeze(0)
            if with_adapter:
                # the two incoming partons are the first two slots of every event
                batch["momenta_is_incoming"] = torch.cat(
                    [torch.arange(int(n)) < 2 for n in n_slots])
            return batch

        return collate_fn

    # ------------------------------------------------------------------
    # Copies of two PartonData methods, so the cfm_head files stay unchanged. Each differs
    # from the cfm_head original only where marked: the per-epoch training draw
    # (train_events_per_process_per_epoch) and no CFM draws.
    # ------------------------------------------------------------------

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
        max_train_per_proc = self.train_events_per_process_per_epoch()   # amplitude: the one change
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

    def _collate_without_cfm_draws(
        self,
        pad_token_id: int,
        special_tokens_id: dict,
        vector_embd_config: VectorEmbeddingConfig,
        rotation_augmentation: bool,
        pad_sequence: bool,
        **kwargs
    ):
        """The cfm_head collate (PartonData._get_collate_fct) without the CFM draws: the
        amplitude regression has no flow-matching target, so this copy makes no CFM
        random draws and emits none of the CFM batch keys. Everything else is the
        cfm_head code, line for line.

        Build a collate function for the multi-process DataLoader.

        The collate function additionally handles:
          - 3-vector prediction mode (strips mass component from CFM targets)
          - Image inputs (Feynman diagram pixel values for vision-language models)

        The per-sample ``image_mask`` is already precomputed in static data
        (see ``StaticDataQwen3VL.gen_static_inputs``); the collate simply
        packs it alongside ``input_ids`` / ``position_ids``.
        """
        strip_last_event_token = self.strip_last_event_token
        coordinates = self.coordinates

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
              3. Image-input collection and output-dict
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

            # --- Shared: image inputs, output dict (no CFM draws) ---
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
