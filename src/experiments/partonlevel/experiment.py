"""
Multi-process parton-level experiment for learning many physics processes with a shared model.

This module implements the PartonExperiment, which trains a single LLM + CFM model
to generate events for potentially hundreds of different particle physics processes
simultaneously. Each process (e.g. pp -> e+e-, pp -> mu+mu-gamma, pp -> ttbar, ...)
has its own:
  - Process embedding (learned vector identifying which process to generate)
  - Particle type embeddings (learned vectors for each outgoing particle type)
  - On-shell mass constraints (known particle masses)
  - Data file (.npy of four-momenta)

All processes share the same LLM backbone and CFM head, enabling transfer learning
across processes. The model learns a universal representation of particle physics
kinematics that generalizes across different final states.

Key features:
  - Automatic discovery of available processes from a structured directory
  - Support for excluding processes from training (for interpolation/extrapolation tests)
  - Embedding finetuning: after main training, the process embedding for excluded
    processes can be finetuned while keeping the backbone frozen
  - Optional Feynman diagram image input (for vision-language models like Qwen3-VL)
  - Support for 3-vector prediction mode (predicting pT, eta, phi only, computing
    mass from on-shell constraints)

Also includes DYExperiment, a specialized variant for Drell-Yan (pp -> Z/gamma* -> e+e-)
with predefined virtual particle definitions for the e+e- invariant mass.
"""

import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from tqdm import trange

from omegaconf import open_dict, OmegaConf
from hydra.utils import instantiate

from src.utils.logger import LOGGER, get_component_logger
from src.utils.helpers import freeze_llm_embedding, resolve_phases
from src.utils.model_params import count_model_params
from src.utils.momenta import EPS2
from src.utils.misc import get_local_rank, get_world_size, is_main_process, unwrap_model
from torch.utils.tensorboard import SummaryWriter

from src.experiments.experiment import BaseExperiment, register_experiment
from src.experiments.partonlevel.data import PartonData
from src.experiments.trainer import apply_phase_replacement


# Embedding tables whose row count tracks the global registry
# (``data/<dataset>/metadata/processes.json:num_processes`` and
# ``particles.json:num_particles``). When the registry grows *after* a run was
# trained, ``init_model`` builds a fresh model sized to the *current* registry,
# which is larger than the checkpoint's table. These keys are padded on load so
# ``load_state_dict`` succeeds — see ``_pad_registry_sized_embeddings``.
_REGISTRY_SIZED_EMBED_KEYS = (
    "process_embedding.embedding.weight",
    "type_embedding.embedding.weight",
)


def _pad_registry_sized_embeddings(model, state_dict: dict) -> dict:
    """Up-pad registry-sized embedding tables that grew since training.

    Only the row (class) dimension may grow, and only checkpoint→model
    (fewer rows in the checkpoint). The trained rows ``[0:N]`` are copied
    verbatim; the new rows ``[N:M]`` keep the freshly-initialized model
    values. This is correct for prompt / mass-adapter runs because the
    categorical ``process_embedding`` is never read at sample time there
    (prompt mode skips it; ``mass_adapter.replace_process_embedding``
    bypasses it). Any other shape mismatch (extra rows in the checkpoint,
    or a differing non-row dim) is left untouched so the subsequent
    ``load_state_dict`` reports it — genuine topology drift.
    """
    model_sd = model.state_dict()
    for key in _REGISTRY_SIZED_EMBED_KEYS:
        if key not in state_dict or key not in model_sd:
            continue
        ckpt_w = state_dict[key]
        model_w = model_sd[key]
        if tuple(ckpt_w.shape) == tuple(model_w.shape):
            continue
        rows_grew = ckpt_w.shape[0] < model_w.shape[0]
        same_other_dims = tuple(ckpt_w.shape[1:]) == tuple(model_w.shape[1:])
        if not (rows_grew and same_other_dims):
            # Not a clean registry growth — let load_state_dict report it.
            continue
        n, m = int(ckpt_w.shape[0]), int(model_w.shape[0])
        padded = model_w.detach().clone()
        padded[:n] = ckpt_w.to(device=model_w.device, dtype=model_w.dtype)
        state_dict[key] = padded
        LOGGER.warning(
            f"Padded checkpoint embedding '{key}' from {n} to {m} rows "
            f"(global registry grew since this run was trained). Rows {n}..{m} "
            f"keep freshly-initialized values; they are only read for process "
            f"ids present in the training-time registry."
        )
    return state_dict


def _load_checkpoint_into_model(model, ckpt: dict) -> None:
    """Strip ``_orig_mod.`` prefix from a checkpoint state-dict, then load.

    Resume / warm-start / embed-finetune cache all use this. The model
    is expected to already have the correct replacement topology
    installed (via ``apply_phase_replacement`` on resume + warm-
    start; or carried over in-memory from earlier in the run for the
    embed-finetune cache).
    """
    state_dict = ckpt["model"]
    if any(k.startswith("_orig_mod.") for k in state_dict):
        state_dict = {
            k.removeprefix("_orig_mod."): v for k, v in state_dict.items()
        }
    # ``compile_cfm_head`` registers ``self._compiled_cfm_head =
    # torch.compile(self.head)`` as a second submodule, so the checkpoint
    # carries both ``head.*`` and duplicate ``_compiled_cfm_head.*`` (the same
    # shared tensors). The head recompiles lazily on first forward, so these
    # are redundant; a freshly-rebuilt model has not created them yet and
    # strict ``load_state_dict`` would reject them. Drop them (mirrors the
    # ``_orig_mod.`` handling above).
    state_dict = {
        k: v for k, v in state_dict.items()
        if not k.startswith("_compiled_cfm_head.")
    }
    state_dict = _pad_registry_sized_embeddings(model, state_dict)
    # Load non-strict so checkpoints that predate the OneHotVectorEmbedding
    # ``overlay`` scratchpads (added for held-out-process finetuning; zero-init,
    # ``requires_grad=False``, unused unless an overlay is later activated) still
    # load — their model-default (zeros) is exactly correct. This covers
    # checkpoints trained by an older codebase that have no
    # ``.overlay`` keys. Any *other* missing or unexpected key is genuine
    # topology drift and must raise (fail-loud).
    incompatible = model.load_state_dict(state_dict, strict=False)
    tolerated_missing = [k for k in incompatible.missing_keys if k.endswith(".overlay")]
    real_missing = [k for k in incompatible.missing_keys if k not in tolerated_missing]
    if real_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "Checkpoint/model state_dict mismatch beyond known-safe keys: "
            f"missing={real_missing}, unexpected={list(incompatible.unexpected_keys)}"
        )
    if tolerated_missing:
        LOGGER.warning(
            f"Initialized {len(tolerated_missing)} missing overlay param(s) from "
            f"model defaults (checkpoint predates them): {sorted(tolerated_missing)}"
        )


def _install_phases_for_resume(experiment, target_idx: int) -> None:
    """Replay the trainer's replacement-phase install on *experiment._model*.

    Walks ``cfg.training.phases[0..target_idx]`` (inclusive) and calls
    :func:`apply_phase_replacement` for every replacement-type phase, so
    the model topology matches what the saved checkpoint encodes.
    Idempotent: each call is a no-op when replacement is already installed.

    ``target_idx`` is the resume phase index for ``self.resume`` (read
    from the checkpoint's ``training_state``) and ``len(phases) - 1``
    for warm-start (apply everything the *new* config would).
    """
    phases = resolve_phases(experiment)
    for p in phases[: int(target_idx) + 1]:
        if p.get("type") == "replacement":
            apply_phase_replacement(experiment._model, p)


@register_experiment("parton")
class PartonExperiment(BaseExperiment):
    """Multi-process parton-level experiment sharing one LLM + CFM backbone.

    This experiment discovers and loads potentially hundreds of processes from a
    structured directory (rather than a single physics process).
    Each process gets its own learned embedding vector, but all share the same
    transformer backbone and CFM head.

    The directory structure expected under cfg.data.parton_dir is:
      parton_dir/
        metadata/
          processes.json    -- global process registry (id, folder, outgoing_ids)
          particles.json    -- global particle type registry (num_particles)
        processes/
          <folder_name>/
            momenta.npy     -- four-momenta array (N_events, N_outgoing, 4)
            metadata.json   -- process-specific info (outgoing particles, masses, etc.)
            diagrams/       -- optional Feynman diagram images
              with_couplings/     *.png
              without_couplings/  *.png
              edgelists/          *.txt
    """

    def __init__(self, cfg):
        super().__init__(cfg)

        self.plot_title = r"\mathrm{parton}"
        self.n_particles: int = None  # Max outgoing particles across all processes
        self.n_hard_particles: int = 0
        self.obs_names_index: list[str] = []

        self.on_shell_list: list[int] = []
        self.on_shell_mass: list[float] = []

        # Virtual particle definitions live per-dataset on
        # ds.plotting_config (virtual_components / _names / _ranges);
        # see src/experiments/dataset.py::DatasetPlottingConfig.

        # Default plotting ranges (wide, since processes span a large kinematic range)
        self.fourmomentum_ranges = [[0, 500], [-400, 400], [-400, 400], [-400, 400]]
        self.jetmomentum_ranges = [[0, 500], [-np.pi, np.pi], [-6, 6], [0, 200]]

        # Per-process metadata loaded from JSON files
        self.processes_meta: dict = (
            {}
        )  # folder_name -> {proc_id, outgoing_names, masses, ...}
        self.particles_meta: dict = {}  # Global particle type registry

        self._model = None
        self.modelname = self.cfg.model_name

    def init_physics(self):
        """Discover and load metadata for all available physics processes.

        Reads the global process and particle registries, discovers process folders
        containing momenta.npy files, loads per-process metadata (outgoing particles,
        masses, intermediate resonances, Feynman diagrams), and populates the Hydra
        config with the discovered processes.

        Also handles filtering to a subset of requested processes and building
        the exclusion list for interpolation/extrapolation studies.
        """
        parton_dir = self.cfg.data.parton_dir
        LOGGER.info(f"Initializing parton-level physics from {parton_dir}")

        # Load global metadata: process registry and particle type definitions
        with open(os.path.join(parton_dir, "metadata", "processes.json")) as f:
            processes_json = json.load(f)
        with open(os.path.join(parton_dir, "metadata", "particles.json")) as f:
            particles_json = json.load(f)

        self.particles_meta = particles_json
        self.num_particle_types = particles_json["num_particles"]
        self.num_total_processes = processes_json["num_processes"]

        # Build lookup: folder -> metadata
        proc_lookup = {}
        for proc in processes_json["processes"]:
            proc_lookup[proc["folder"]] = proc

        # Discover available processes
        processes_dir = os.path.join(parton_dir, "processes")
        available_folders = sorted(
            [
                d
                for d in os.listdir(processes_dir)
                if os.path.isfile(os.path.join(processes_dir, d, "momenta.npy"))
            ]
        )

        # Filter to requested processes if specified
        requested = self.cfg.data.get("processes", None)
        if requested is not None:
            requested = list(requested)
            for p in requested:
                assert (
                    p in available_folders
                ), f"Requested process '{p}' not found in {processes_dir}"
            available_folders = [f for f in available_folders if f in requested]

        LOGGER.info(f"Loading {len(available_folders)} processes")

        # Build per-process metadata and auto-populate cfg.data.procs
        exclude_from_training = list(self.cfg.data.get("exclude_from_training", []))

        # Load additional exclusions from a JSON file (e.g. test_split.json)
        exclude_file = self.cfg.data.get("exclude_from_training_file", None)
        if exclude_file is not None:
            with open(exclude_file) as f:
                split_data = json.load(f)
            for group in split_data.get("interpolation", []) + split_data.get(
                "extrapolation", []
            ):
                for folder in group.get("folders", []):
                    if folder not in exclude_from_training:
                        exclude_from_training.append(folder)

        # Subsample to a random subset of processes (for fast testing)
        max_processes = self.cfg.data.get("max_processes", None)
        if max_processes is not None and max_processes < len(available_folders):
            import random as _rng
            rng = _rng.Random(42)
            exclude_set = set(self.cfg.data.get("exclude_from_training", []))
            must_include = [f for f in available_folders if f in exclude_set]
            candidates = [f for f in available_folders if f not in exclude_set]
            n_sample = max(0, max_processes - len(must_include))
            sampled = rng.sample(candidates, min(n_sample, len(candidates)))
            available_folders = sorted(must_include + sampled)
            LOGGER.info(f"Subsampled to {len(available_folders)} processes "
                        f"({len(must_include)} forced from exclude list, seed=42)")


        procs_dict = {}
        max_n_outgoing = 0

        for folder in available_folders:
            # Load per-process metadata
            meta_path = os.path.join(processes_dir, folder, "metadata.json")
            with open(meta_path) as f:
                proc_meta = json.load(f)

            # Get global process info
            global_info = proc_lookup.get(folder, {})
            proc_id = global_info.get("id", 0)
            outgoing_ids = global_info.get(
                "outgoing_ids", list(range(len(proc_meta["outgoing"])))
            )

            n_outgoing = len(proc_meta["outgoing"])
            max_n_outgoing = max(max_n_outgoing, n_outgoing)

            virtuals = proc_meta.get("virtuals", [])
            outgoing = proc_meta["outgoing"]
            # One LaTeX stem per virtual; plotter fills it into each
            # coord's component_names templates at plot time.
            virtual_names = [
                "".join(outgoing[i] for i in components) for components in virtuals
            ]

            self.processes_meta[folder] = {
                "proc_id": proc_id,
                "outgoing_ids": outgoing_ids,
                "outgoing_names": proc_meta["outgoing"],
                "on_shell_masses": proc_meta["outgoing_masses_gev"],
                "proc_str": proc_meta["proc_str"],
                "madgraph_process": proc_meta["madgraph_process"],
                "n_outgoing": n_outgoing,
                "intermediates": proc_meta.get("intermediates", []),
                "virtual_components": virtuals,
                "virtual_names": virtual_names,
                "mass_value": (
                    float(proc_meta["scan_value"])
                    if proc_meta.get("scan_value") is not None
                    else None
                ),
            }

            proc_entry = {
                "data_path": os.path.join(processes_dir, folder, "momenta.npy"),
            }
            # Collect all image files for this process.
            # When diagram_source is set (e.g. "with_couplings" or
            # "without_couplings"), scan diagrams/<source>/; otherwise
            # fall back to the process folder root.
            proc_dir = os.path.join(processes_dir, folder)
            diagram_source = self.cfg.get("diagram_source", None)
            if diagram_source:
                scan_dir = os.path.join(proc_dir, "diagrams", diagram_source)
            else:
                scan_dir = proc_dir
            image_extensions = (".png", ".jpg", ".jpeg")
            text_extensions = (".txt",)
            if os.path.isdir(scan_dir):
                dir_contents = os.listdir(scan_dir)
                image_paths = sorted(
                    f for f in dir_contents
                    if f.lower().endswith(image_extensions)
                )
                text_paths = sorted(
                    f for f in dir_contents
                    if f.lower().endswith(text_extensions)
                )
            else:
                image_paths = []
                text_paths = []
            if image_paths:
                proc_entry["image_paths"] = [
                    os.path.join(scan_dir, f) for f in image_paths
                ]
            if text_paths:
                proc_entry["diagram_text_paths"] = [
                    os.path.join(scan_dir, f) for f in text_paths
                ]
            # Per-process Feynman-diagram JSON: mirrors the image-discovery
            # pattern above. Looks for ``processes/<folder>/<diagram_filename>``
            # (default 'diagrams.json' — written by
            # data/parton/generate_diagram_jsons.py). The model factory
            # reads ``cfg.data.procs[folder]["diagram_json_path"]`` for
            # every loaded process and assembles a global DiagramSet via
            # ``DiagramSet.from_per_process_files`` (see
            # the diagram-token note).
            diagram_filename = self.cfg.get("diagram_json_filename", "diagrams.json")
            diagram_path = os.path.join(proc_dir, diagram_filename)
            if os.path.isfile(diagram_path):
                proc_entry["diagram_json_path"] = diagram_path
            procs_dict[folder] = proc_entry

        # Mass adapter: validate that every discovered process exposes a
        # ``scan_value`` in its metadata.json. Fail loudly when enabled
        # rather than silently disabling the adapter for a subset of
        # processes — physics runs are too expensive to let a missing
        # field go unnoticed.
        mass_cfg = self.cfg.get("mass_adapter", None)
        if mass_cfg is not None and bool(mass_cfg.get("enabled", False)):
            missing = [
                f for f, meta in self.processes_meta.items()
                if meta.get("mass_value") is None
            ]
            if missing:
                raise ValueError(
                    f"mass_adapter.enabled=true but these processes have no "
                    f"`scan_value` field in their metadata.json: {missing}. "
                )
            scan_values = {f: self.processes_meta[f]["mass_value"] for f in self.processes_meta}
            LOGGER.info(f"[mass_adapter] scan_value per process (from metadata.json): {scan_values}")

        with open_dict(self.cfg):
            self.cfg.data.procs = OmegaConf.create(procs_dict)
            self.cfg.data.exclude_from_training = exclude_from_training

        self.n_particles = max_n_outgoing
        self.n_hard_particles = max_n_outgoing
        self.on_shell_list = list(range(self.n_particles))
        # on_shell_mass is per-process, but we set a default here
        self.on_shell_mass = [0.0] * self.n_particles
        # obs_names_index: generic labels (per-process names set on datasets)
        self.obs_names_index = [f"p{i+1}" for i in range(self.n_particles)]

        LOGGER.info(f"Max outgoing particles: {self.n_particles}")
        LOGGER.info(f"Processes excluded from training: {exclude_from_training}")

    @torch.no_grad()
    def init_data(self):
        """Load event data for all discovered processes and set up normalization.

        If embed_finetuning is enabled, processes excluded from training will get
        a small train/val split (for finetuning the process embedding later) instead
        of putting all their data into the test split.
        """
        ef_cfg = self.cfg.get("embed_finetuning", None)
        # Reject any leftover ``embed_finetuning.train_test_val`` override —
        # held-out finetune procs now always use ``cfg.data.train_test_val``
        # (bit-identical partition to in-training procs under
        # dynamic_subsample). Silently ignoring this key would mask runs
        # that intended a custom finetune split.
        if ef_cfg is not None and ef_cfg.get("train_test_val", None) is not None:
            raise ValueError(
                "embed_finetuning.train_test_val is no longer supported; "
                "held-out finetune procs now use cfg.data.train_test_val "
                "(same partition as in-training procs under dynamic_subsample). "
                "Remove the embed_finetuning.train_test_val key from your YAML."
            )
        finetune_split = None
        if (
            ef_cfg is not None
            and ef_cfg.get("enabled", False)
            and not self.cfg.get("use_usr_prompt", False)
        ):
            # ``finetune_split`` switches dataset.load() into the
            # finetune-excluded branch; the ratios themselves always come
            # from ``cfg.data.train_test_val`` (held-out partition is
            # bit-identical to in-training procs under dynamic_subsample).
            finetune_split = list(self.cfg.data.train_test_val)
            LOGGER.info(
                f"Embed finetuning enabled; excluded-process finetune split: {finetune_split}"
            )

        self.data = PartonData(
            cfg=self.cfg,
            coordinates=self.coordinates,
            dtype=self.dtype,
        )
        self.data.load_and_preprocess(
            processes_meta=self.processes_meta,
            exclude_from_training=list(self.cfg.data.get("exclude_from_training", [])),
            finetune_split=finetune_split,
        )
        # Update n_particles from actual loaded data
        self.n_particles = max(ds.n_momenta for ds in self.data.datasets)
        LOGGER.info(f"Total number of particles: {self.n_particles}")

    def finetune(self):
        """Run embedding finetuning for processes excluded from main training.

        After the main training loop, this method finetunes the process embedding
        vectors for excluded processes while keeping the entire backbone frozen.
        This tests the model's ability to generalize to unseen processes by only
        learning a new process identity vector.

        Caches finetuned checkpoints to avoid re-running on subsequent evaluations.
        Skipped when using user-prompt-based conditioning (no embedding to finetune).
        """
        ef_cfg = self.cfg.get("embed_finetuning", None)
        if (
            ef_cfg is None
            or not ef_cfg.get("enabled", False)
            or self.cfg.get("use_usr_prompt", False)
        ):
            return

        mass_cfg = self.cfg.get("mass_adapter", None)
        if mass_cfg is not None and bool(mass_cfg.get("replace_process_embedding", False)):
            LOGGER.warning(
                "embed_finetuning is enabled but mass_adapter.replace_process_embedding=true: "
                "the categorical process embedding is bypassed entirely, so finetuning it has "
                "no effect. Skipping embed_finetuning."
            )
            return

        # Per-proc trained rows live as fp32 files under
        # ``<run_dir>/models/finetune_embeddings/<proc_key>.pt``. Each
        # finetune call checks the per-proc file at the start; existing
        # files are reused (cheap skip), missing files trigger training.
        # This replaces the legacy ``model_run0_finetuned.pt`` ckpt
        # round-trip with the per-proc layout.
        finetune_dir = Path(self.cfg.run_dir) / "models" / "finetune_embeddings"

        # Embed finetuning IS training (gradient descent on the
        # process-embedding row), so it always uses the training-time
        # attention kernel — independent of the eval-pipeline kernel
        # choice (``evaluation.keep_train_attn_kernel``). Swap to
        # ``packed_flash_attn`` for the duration, restore in finally.
        saved_attn = self._model.config._attn_implementation
        train_attn = "packed_flash_attn"
        if saved_attn != train_attn:
            LOGGER.info(
                f"Embed-finetuning: temporarily swapping attention kernel "
                f"'{saved_attn}' → '{train_attn}' (the training kernel)."
            )
            self._model.set_attn_implementation(train_attn)
        try:
            self.finetune_excluded_embeddings(ef_cfg, finetune_dir)
        finally:
            if self._model.config._attn_implementation != saved_attn:
                LOGGER.info(
                    f"Embed-finetuning done: restoring attention kernel "
                    f"'{self._model.config._attn_implementation}' → '{saved_attn}'."
                )
                self._model.set_attn_implementation(saved_attn)
            # Defensive: clear the overlay flag so any later forward (eval,
            # sampling) is forced to call ``activate_proc`` explicitly.
            try:
                unwrap_model(self._model).process_embedding.deactivate()
            except AttributeError:
                pass

    def finetune_excluded_embeddings(
        self, ef_cfg, finetune_dir: Path
    ) -> None:
        """Fine-tune the process embedding row for each excluded process after main training.

        Trained rows persist as fp32 files at
        ``<finetune_dir>/<proc_key>.pt`` (one tensor of shape
        ``(hidden_size,)`` per proc). The loop is **idempotent**: if a
        proc's file already exists it is skipped — handy when re-running
        eval against an already-finetuned checkpoint.

        Processes listed in ``cfg.evaluation.exclude_processes`` are also
        skipped here: finetuning a process embedding is only meaningful
        if we evaluate on that process, and the eval pipeline drops
        these by the same flag (see ``Evaluation._skip_proc_k``).
        """
        # ``cfg.evaluation`` is optional on some experiment subclasses; be
        # defensive — fall back to an empty exclude set.
        eval_cfg = self.cfg.get("evaluation", {}) if hasattr(self.cfg, "get") else getattr(self.cfg, "evaluation", {})
        skip = set((eval_cfg.get("exclude_processes", []) or []) if hasattr(eval_cfg, "get") else [])

        def _proc_key(ds):
            if not ds.data_path:
                return None
            return os.path.basename(os.path.dirname(ds.data_path))

        finetune_datasets = [
            ds
            for ds in self.data.datasets
            if getattr(ds, "is_finetune_excluded", False)
            and ds.train_events.shape[0] > 0
            and _proc_key(ds) not in skip
        ]
        if not finetune_datasets:
            LOGGER.info(
                "No finetune-excluded datasets with train data; skipping embed finetuning"
            )
            return

        # Cached-vs-pending split for the log line + skip loop.
        finetune_dir.mkdir(parents=True, exist_ok=True)
        proc_embedding = unwrap_model(self._model).process_embedding
        cached, pending = [], []
        for ds in finetune_datasets:
            key = _proc_key(ds)
            if proc_embedding.has_finetuned(finetune_dir, key):
                cached.append(ds)
                # Per-proc cached notice so the proc-level log file makes
                # the skip visible alongside the proc's other history.
                get_component_logger("process", key).info(
                    f"Embed-finetune cached at {finetune_dir / (key + '.pt')}; skipping"
                )
            else:
                pending.append(ds)
        LOGGER.info(
            f"Embed finetuning: {len(cached)} cached (skipped), {len(pending)} pending. "
            f"Files: {finetune_dir}"
        )

        if not pending:
            return

        # Freeze entire model — the overlay parameter on
        # ``process_embedding`` is the only trainable target, and we
        # toggle its ``requires_grad`` explicitly inside
        # ``_finetune_single_process``.
        orig_grad_state = {
            n: p.requires_grad for n, p in self._model.named_parameters()
        }
        for p in self._model.parameters():
            p.requires_grad_(False)

        # Embed-finetune routes through the same Trainer +
        # ``_install_replacement_routing`` machinery as main training, and
        # ``create_single_process_dataloaders`` already calls
        # ``_get_collate_fct`` — the same collate that emits
        # ``physics_position_mask`` / ``physics_indices`` / ``prefix_indices``
        # per batch. So the network's behavior during finetune matches
        # the trained network at every position regardless of which mode
        # was set, including with ``replacement_modules`` installed. No
        # mode override is needed.
        try:
            for ds in pending:
                self._finetune_single_process(ds, ef_cfg, finetune_dir)
        finally:
            for n, p in self._model.named_parameters():
                if n in orig_grad_state:
                    p.requires_grad_(orig_grad_state[n])
            LOGGER.info("Restored model gradient state after embed finetuning")

    def _finetune_single_process(self, ds, ef_cfg, finetune_dir: Path) -> None:
        """Fine-tune a single process's embedding via the shared overlay parameter.

        ``process_embedding.overlay`` is the single trainable Parameter for
        the entire finetune phase — its tensor identity is stable across
        all procs so ``torch.compile`` traces the overlay-forward path
        once and reuses it. Per proc:

        1. Initialise ``overlay.data`` from the current ``weight[proc_id]``
           (in-range) or zeros (out-of-range / never-seen procs).
        2. Set ``overlay.requires_grad_(True)`` and ``_use_overlay=True``.
        3. Build an AdamW optimizer over ``[overlay]``. Any
           ``weight_decay`` value is safe — only ``overlay`` is in the
           param group; other embedding rows are not in any optimizer.
        4. Run ``Trainer.train()`` (forward goes through the overlay path).
        5. Save the best-val ``overlay`` value to
           ``<finetune_dir>/<proc_key>.pt`` (one fp32 cpu tensor).
        6. Leave ``overlay.requires_grad_(False)`` so it never picks up
           stray gradients downstream.

        The embedding matrix ``process_embedding.embedding.weight`` is
        never mutated.
        """
        from src.experiments.trainer import Trainer

        # Match the dataset/load logger key (cfg folder key, e.g. "bb_bb").
        proc_key = os.path.basename(os.path.dirname(ds.data_path)) if ds.data_path else None
        proc_log = get_component_logger("process", proc_key) if proc_key else LOGGER
        proc_log.info(f"Finetuning embedding for '{ds.proc_str}' (proc_id={ds.proc_id})")

        main = self.cfg.training

        def _or(key, fallback):
            v = ef_cfg.get(key, None)
            return v if v is not None else fallback

        epochs = int(_or("epochs", main.epochs))
        batch_size = int(_or("batch_size", main.batch_size))
        val_bs = int(_or("val_batch_size", main.val_batch_size))
        lr = float(_or("lr", main.lr))
        scheduler = _or(
            "scheduler", OmegaConf.to_container(main, resolve=True).get("scheduler")
        )
        es_patience = ef_cfg.get("es_patience", None)
        min_delta = float(_or("min_delta", 0.0))

        train_loader, val_loader = self.data.create_single_process_dataloaders(
            ds, batch_size=batch_size, val_batch_size=val_bs
        )
        iters_per_epoch = len(train_loader)
        if iters_per_epoch == 0:
            proc_log.warning(
                f"'{ds.proc_str}': train loader empty (too few events for batch_size={batch_size}); skipping"
            )
            return

        if es_patience is None:
            es_patience = iters_per_epoch * epochs

        has_val = val_loader is not None
        ft_dict = OmegaConf.to_container(main, resolve=True)
        # Drop phases from the main config — embed finetuning uses a standalone
        # optimizer for a single Parameter and does not need multi-phase logic.
        ft_dict.pop("phases", None)
        ft_dict.update(
            dict(
                epochs=epochs,
                lr=lr,
                batch_size=batch_size,
                val_batch_size=val_bs,
                scheduler=scheduler,
                iterations_per_epoch=iters_per_epoch,
                iterations=iters_per_epoch * epochs,
                es_patience=es_patience,
                min_delta=min_delta,
                # ``save=False`` is passed to Trainer below, so no best-ckpt
                # is ever written. Disable Trainer's disk-based "load best
                # at end of phase" path explicitly to suppress the spurious
                # "Cannot load best model" warning — the in-memory snapshot
                # below replaces it for this single-vector finetune.
                load_best_model=False,
                validate_times_per_epoch=1 if has_val else 0,
            )
        )
        ft_cfg = OmegaConf.create(ft_dict)

        effective_val_loader = val_loader if val_loader is not None else train_loader

        # --- Overlay-based trainable row ---
        # Same Parameter object across every proc → torch.compile cache hit.
        proc_embedding = unwrap_model(self._model).process_embedding
        weight = proc_embedding.embedding.weight
        overlay = proc_embedding.overlay
        with torch.no_grad():
            if 0 <= int(ds.proc_id) < weight.shape[0]:
                overlay.data.copy_(weight[ds.proc_id].detach().float())
            else:
                # Out-of-range proc (newly added beyond the original embedding):
                # start from zeros — there's no original row to inherit.
                overlay.data.zero_()
        overlay.requires_grad_(True)
        proc_embedding._use_overlay = True

        # Respect the main training's ``no_decay_name_tags`` policy: the
        # overlay is a proxy for a single ``process_embedding.`` row, so it
        # inherits the same WD exemption the main training would apply to
        # that row.
        ft_no_decay_tags = list(getattr(main, "no_decay_name_tags", []) or [])
        ft_is_no_decay = any(tag in "process_embedding." for tag in ft_no_decay_tags)
        ft_weight_decay = 0.0 if ft_is_no_decay else float(main.weight_decay)

        optimizer = torch.optim.AdamW(
            [overlay],
            lr=lr,
            weight_decay=ft_weight_decay,
            betas=tuple(main.betas),
            eps=float(main.eps),
        )

        # Per-process TensorBoard writer: each held-out process gets its
        # own subdir under <run_dir>/tensorboard_finetune/<proc_key>/ so the
        # ~150 finetune curves don't collide on the same tag/step axes (and
        # don't pollute the main training TB run). Same gate as the main
        # writer in BaseExperiment._init_logger.
        tb_writer_ft = None
        if self.cfg.save and is_main_process():
            tb_subdir_key = proc_key if proc_key else ds.proc_str
            tb_writer_ft = SummaryWriter(
                log_dir=os.path.join(
                    self.cfg.run_dir, "tensorboard_finetune", tb_subdir_key
                )
            )

        # In-memory best-overlay snapshot. Trainer fires ``on_new_best``
        # whenever val improves by more than ``min_delta``; we snapshot
        # the current ``overlay`` value so a later overfit cannot degrade
        # the row we eventually persist to disk.
        best_overlay: torch.Tensor | None = None
        best_step_seen: int = 0

        def _snapshot_best(step: int, val_loss: float) -> None:
            nonlocal best_overlay, best_step_seen
            best_overlay = overlay.detach().clone()
            best_step_seen = int(step)
            proc_log.info(
                f"'{ds.proc_str}': new best val_loss={val_loss:.6f} at step {step} "
                "(snapshotted overlay)"
            )

        # ``ef_cfg.use_torch_compile`` (default True, preserves existing
        # behavior) lets the user bypass torch.compile for the finetune
        # phase only. On Qwen3-VL the per-process backward graph (308
        # wrappers × ~1500 procs of fresh overlay shape variation) tripped
        # an Inductor backward-graph assertion. Skipping compile keeps
        # the eager forward/backward for the single-Parameter finetune;
        # the main-training compiled graph is untouched.
        ft_use_compile = bool(ef_cfg.get("use_torch_compile", True))
        ft_model = self.model if ft_use_compile else self._model
        if not ft_use_compile:
            proc_log.info(
                "Finetune phase running in eager mode "
                "(embed_finetuning.use_torch_compile=false)."
            )
        try:
            trainer = Trainer(
                train_cfg=ft_cfg,
                model=ft_model,
                train_loader=train_loader,
                val_loader=effective_val_loader,
                run_dir=str(self.cfg.run_dir),
                run_idx=int(self.cfg.run_idx),
                proc_id_to_name={int(ds.proc_id): ds.proc_str},
                optimizer=optimizer,
                scheduler=None,
                tb_writer=tb_writer_ft,
                save=False,
                save_latest_ckpt=False,
                device=self.device,
                resume_checkpoint=None,
                eval_dir=None,
                on_new_best=_snapshot_best,
            )
            trainer.train()
        finally:
            if tb_writer_ft is not None:
                tb_writer_ft.close()
            # Re-freeze overlay so downstream forwards do not accidentally
            # accumulate gradients into it.
            overlay.requires_grad_(False)

        # Pick the best-val row (or fall back to the current overlay if no
        # validation improvement was recorded), copy it back into overlay,
        # and persist to disk.
        if best_overlay is not None:
            with torch.no_grad():
                overlay.data.copy_(best_overlay)
            proc_log.info(
                f"'{ds.proc_str}': saving best-val embedding from step {best_step_seen}"
            )
        else:
            proc_log.warning(
                f"'{ds.proc_str}': no validation improvement recorded; saving final-iter embedding"
            )
        saved_path = proc_embedding.save_overlay(proc_key, finetune_dir)
        proc_log.info(f"Done finetuning embedding for '{ds.proc_str}' → {saved_path}")

    def _finetune_pretrained_ckpt(self):
        """Absolute path of an external checkpoint to finetune from, or ``None``.

        Set via the optional ``finetune.pretrained_ckpt`` config key. When set,
        :meth:`init_model` loads these weights into THIS fresh, self-contained
        run (fresh optimizer/scheduler) without ever writing the source
        run_dir — the data-efficiency "finetune a process-encoding run on a held-out
        process" path. ``None`` (key absent or null) leaves every existing run
        on its current code path, byte-for-byte.

        Fail-loud (per fail-loud-on-config): mutually exclusive with ``resume``
        / ``warm_start_idx``; the file must exist.
        """
        ft = self.cfg.get("finetune", None)
        ckpt = ft.get("pretrained_ckpt", None) if ft is not None else None
        if ckpt is None:
            return None
        if self.resume or self.warm_start:
            raise ValueError(
                "finetune.pretrained_ckpt is mutually exclusive with resume / "
                "warm_start_idx. Use finetune.pretrained_ckpt to start a fresh "
                "external finetune; use resume / warm_start to continue an "
                "existing run_dir."
            )
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(
                f"finetune.pretrained_ckpt does not exist: {ckpt}"
            )
        return ckpt

    def init_model(self):
        """Instantiate the shared LLM + CFM model for multi-process generation.

        Configures the model for multi-process operation:
          - num_process_tokens is set to the total number of processes in the registry
            (not just the loaded ones), so process IDs are globally consistent
          - num_type_tokens is set to the total number of particle types
          - Optionally configures 3-vector prediction mode (pT, eta, phi only)

        The model is set up with mixed precision (bfloat16 backbone, float32 head)
        and the original LLM text embeddings are frozen.
        """
        predict_3vector = self.cfg.get("predict_3vector", False)

        with open_dict(self.cfg):
            model_target = getattr(self.cfg.model, "_target_", "")
            llm_factory = "LLM" in str(model_target)

            if llm_factory:
                self.cfg.model.model_config.num_process_tokens = (
                    self.num_total_processes
                )
                self.cfg.model.model_config.num_type_tokens = self.num_particle_types
                self.cfg.model.model_config.angles_to_trigonometry = (
                    self.cfg.angles_to_trigonometry
                )
                self.cfg.model.model_config.coordinates_num_angles = (
                    self.coordinates.num_angles
                )
                self.cfg.model.model_config.use_usr_prompt = self.cfg.get(
                    "use_usr_prompt", False
                )
                # Mirror the top-level mass_adapter block into the model config
                # so construct_model can build the adapter. Falls back to
                # "disabled" when the top-level block is absent.
                mass_cfg = self.cfg.get("mass_adapter", None)
                self.cfg.model.model_config.mass_adapter_config = (
                    OmegaConf.to_container(mass_cfg, resolve=True)
                    if mass_cfg is not None
                    else {"enabled": False}
                )
                # Diagram-token per-process file paths (mirrors the
                # image-discovery side-channel). Built from the per-folder
                # discovery in init_data: each loaded process's
                # ``cfg.data.procs[folder]["diagram_json_path"]`` is
                # forwarded under ``diagram_token_diagram_paths`` as a
                # ``{global_proc_id: path}`` dict so construct_model can
                # call ``DiagramSet.from_per_process_files(...)``.
                diag_token_cfg = self.cfg.model.model_config.get("diagram_token_config", None)
                if (diag_token_cfg is not None
                        and diag_token_cfg.get("enabled", False)):
                    per_proc_paths: dict[int, str] = {}
                    for folder, entry in self.cfg.data.procs.items():
                        path = entry.get("diagram_json_path", None)
                        if path is None:
                            continue
                        proc_id = self.processes_meta[folder]["proc_id"]
                        per_proc_paths[int(proc_id)] = str(path)
                    if not per_proc_paths:
                        raise ValueError(
                            "diagram_token.enabled=true but no per-process "
                            "diagrams.json files were discovered under "
                            f"{self.cfg.data.parton_dir}/processes/<folder>/. "
                            "Run data/parton/generate_diagram_jsons.py first."
                        )
                    self.cfg.model.model_config.diagram_token_config.diagram_paths = (
                        per_proc_paths
                    )
                self.cfg.model.head.coordinates_num_angles = self.coordinates.num_angles
                self.cfg.model.head.angles_to_trigonometry = (
                    self.cfg.angles_to_trigonometry
                )
                if predict_3vector:
                    self.cfg.model.head.output_dim = 3
            else:
                self.cfg.model.num_process_tokens = self.num_total_processes
                self.cfg.model.num_type_tokens = self.num_particle_types
                self.cfg.model.angles_to_trigonometry = self.cfg.angles_to_trigonometry
                self.cfg.model.coordinates_num_angles = self.coordinates.num_angles
                self.cfg.model.head.coordinates_num_angles = self.coordinates.num_angles
                self.cfg.model.head.angles_to_trigonometry = (
                    self.cfg.angles_to_trigonometry
                )
                if predict_3vector:
                    self.cfg.model.head.output_dim = 3

        LOGGER.info(f"Instantiating model from {self.cfg.model._target_}")
        self._model, self.processor = instantiate(self.cfg.model)
        LOGGER.info("Model instantiated")

        self._model.set_coordinates(self.coordinates)
        self._model.on_shell_list = self.on_shell_list
        self._model.on_shell_mass = self.on_shell_mass

        modelname = self.cfg.model._target_.rsplit(".", 1)[-1]
        self.modelname = modelname
        n_total, n_backbone, n_head = count_model_params(
            get_component_logger("model"), self._model, self.modelname
        )
        LOGGER.info(
            f"Model {self.modelname}: {n_total:,} learnable params "
            f"({n_backbone:,} backbone + {n_head:,} head) — table in logs/model.log"
        )

        # Load existing model if specified
        if self.resume:
            ridx = int(self.cfg.run_idx)
            model_path = os.path.join(
                self.cfg.run_dir, "models", f"model_run{ridx}_latest.pt"
            )
            try:
                ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
                loaded_path = model_path
            except Exception as e:
                prev_path = model_path.replace("_latest.pt", "_latest_prev.pt")
                LOGGER.warning(
                    f"Failed to load latest checkpoint {model_path}: {e}. Trying {prev_path}"
                )
                try:
                    ckpt = torch.load(prev_path, map_location="cpu", weights_only=False)
                    loaded_path = prev_path
                except Exception as e2:
                    raise FileNotFoundError(
                        f"No suitable latest checkpoint found for run {self.cfg.run_dir} "
                        f"(tried {model_path} and {prev_path}): {e2}"
                    ) from e2

            # Replay the replacement-phase install up to the resume phase so
            # the freshly-built vanilla model has the same replacement
            # topology as the saved checkpoint. Trust the
            # config — a topology mismatch surfaces as a loud
            # load_state_dict missing-key crash.
            ts = ckpt.get("training_state") or {}
            target_idx = int(ts.get("phase_idx", 0))
            _install_phases_for_resume(self, target_idx)
            _load_checkpoint_into_model(self._model, ckpt)
            LOGGER.info(f"Resuming from checkpoint: {loaded_path}")
            self.resume_checkpoint = ckpt

        elif self.warm_start:
            try:
                warm_path = os.path.join(
                    self.cfg.run_dir, "models", f"model_run{self.cfg.warm_start_idx}.pt"
                )
                ckpt = torch.load(warm_path, map_location="cpu", weights_only=False)
                # Warm-start trusts the *new* config: walk all phases
                # the new config defines and install per them. Source
                # ckpt's training_state is irrelevant. Topology drift
                # between source and target surfaces as a loud
                # load_state_dict crash.
                phases = resolve_phases(self)
                _install_phases_for_resume(self, len(phases) - 1)
                _load_checkpoint_into_model(self._model, ckpt)
                LOGGER.info(f"Warm-starting from model: {warm_path}")
                self.resume_checkpoint = None
            except FileNotFoundError:
                LOGGER.warning(
                    f"Cannot load warm-start model for run_idx={self.cfg.warm_start_idx}, training model from scratch"
                )

        elif (finetune_ckpt := self._finetune_pretrained_ckpt()) is not None:
            # Finetune mode: load an ARBITRARY external checkpoint (a process-encoding-run
            # model) into THIS fresh, self-contained run. Same load recipe as
            # warm-start (apply the new config's full phase topology, then load
            # weights), but the source run_dir is never written and a fresh
            # optimizer/scheduler is used (resume_checkpoint=None). Topology
            # drift surfaces as a loud load_state_dict crash — the finetune
            # config inherits the source's model + training.phases, so they
            # match by construction.
            LOGGER.info(
                f"Finetune: loading external pretrained checkpoint {finetune_ckpt}"
            )
            ckpt = torch.load(finetune_ckpt, map_location="cpu", weights_only=False)
            phases = resolve_phases(self)
            _install_phases_for_resume(self, len(phases) - 1)
            _load_checkpoint_into_model(self._model, ckpt)
            self.resume_checkpoint = None

        self._model.set_multi_dtype(
            momentum_embedding_dtype=self.rest_dtype,
            base_dtype=self.backbone_dtype,
            head_dtype=self.rest_dtype,
        )
        self._model.to(self.device)
        # FlashAttention-2 only supports fp16 / bf16; fp32 (or higher)
        # backbone falls back to PyTorch native sdpa.
        attn_train = (
            "packed_flash_attn"
            if self.backbone_dtype in (torch.bfloat16, torch.float16)
            else "sdpa"
        )
        self._model.set_attn_implementation(attn_train)

        freeze_llm_embedding(self._model)
        torch.cuda.empty_cache()
        LOGGER.info(
            f"Model allocates {torch.cuda.max_memory_allocated() / 1024.**3:.1f}GB"
        )

        # Wrap order: DDP first, then ``torch.compile``. Dynamo's
        # ``DDPOptimizer`` (enabled by default in PyTorch) splits the
        # compiled graph at DDP gradient-bucket boundaries so allreduce
        # overlaps with subsequent backward compute. The reverse order
        # (compile then DDP) prevents the splitter from running.
        if self.cfg.backend.ddp and get_world_size() > 1:
            from torch.nn.parallel import DistributedDataParallel as DDP

            static_graph = bool(getattr(self.cfg.backend, "ddp_static_graph", True))
            LOGGER.info(
                f"Wrapping model with DDP on device {get_local_rank()} "
                f"(static_graph={static_graph}, "
                f"find_unused_parameters={self.cfg.backend.ddp_find_unused_parameters})"
            )
            self.model = DDP(
                self._model,
                device_ids=[get_local_rank()],
                find_unused_parameters=self.cfg.backend.ddp_find_unused_parameters,
                static_graph=static_graph,
            )
        else:
            if self.cfg.backend.ddp:
                LOGGER.info(
                    "backend.ddp=true but world_size=1; skipping DDP wrap "
                    "(no allreduce work, avoids DDPOptimizer graph split)."
                )
            self.model = self._model

        if self.cfg.backend.use_torch_compile:
            mode = str(self.cfg.backend.torch_compile_mode)
            dynamic = bool(self.cfg.backend.torch_compile_dynamic)
            fullgraph = bool(self.cfg.backend.torch_compile_fullgraph)
            LOGGER.info(
                f"Using torch.compile (mode={mode}, dynamic={dynamic}, "
                f"fullgraph={fullgraph})"
            )
            self.model = torch.compile(
                self.model,
                dynamic=dynamic,
                backend="inductor",
                mode=mode,
                fullgraph=fullgraph,
            )

    def init_static_data(self):
        # Use unwrapped model to access special_token_id and exp_config
        raw_model = unwrap_model(self.model)

        # Per_diagram mode: forward the per-process diagram counts so
        # gen_static_inputs can insert the right number of <|diagram|>
        # tokens in each process's prompt template. Constant under
        # `_CUSTOM_UPSTREAM_MODULES` defaults — diagrams are loaded once
        # at construct time and never mutate.
        diagram_count_per_proc = None
        diag_cfg = getattr(raw_model.exp_config, "diagram_token_config", None)
        if (diag_cfg is not None
                and getattr(diag_cfg, "enabled", False)
                and getattr(diag_cfg, "mode", "pooled") == "per_diagram"):
            ds = getattr(raw_model.exp_config, "diagram_token_diagrams", None)
            assert ds is not None, (
                "per_diagram mode requires exp_config.diagram_token_diagrams "
                "to be populated at construct time"
            )
            diagram_count_per_proc = ds.diagram_count.tolist()

        self.data.init_static_data(
            processor=self.processor,
            special_tokens_id=raw_model.special_token_id,
            vector_embd_config=raw_model.exp_config.vector_embedding_config,
            llm_dir=self.cfg.model.get("LLM_DIR", None),
            diagram_count_per_proc=diagram_count_per_proc,
        )

    def prepare_evaluation(self) -> None:
        self._model.set_multi_dtype(
            momentum_embedding_dtype=self.rest_dtype,
            base_dtype=self.backbone_dtype,
            head_dtype=self.rest_dtype,
        )
        # Pick the attention kernel for the evaluation pipeline:
        #
        # * ``keep_train_attn_kernel=true``  → ``packed_flash_attn``
        #   (training kernel). Test-MSE matches the kernel the loss
        #   was optimised against. Pairs with the suffix-only prefix-
        #   KV-cache fast path the trainer used.
        # * ``keep_train_attn_kernel=false`` → ``custom_flash_attn``
        #   for bf16/fp16, ``sdpa`` for fp32 (sampling kernel).
        #   Test-MSE matches what sampling actually computes.
        #   ``custom_flash_attn`` consumes the same
        #   ``prefix_k_shared`` / ``prefix_v_shared`` kwargs the
        #   training kernel does (see
        #   ``custom_flash_attention_forward``) so the prefix-KV-cache
        #   fast path stays active here too.
        #
        # Embed-finetuning is a TRAINING step (gradient descent on a
        # process-embedding row) and always runs on the training
        # kernel, regardless of this flag — see the swap around
        # ``finetune_excluded_embeddings`` below.
        keep_train = bool(self.cfg.evaluation.get("keep_train_attn_kernel", False))
        if keep_train:
            # Leave the model on the training kernel — no swap.
            pass
        else:
            attn_eval = (
                "custom_flash_attn"
                if self.backbone_dtype in (torch.bfloat16, torch.float16)
                else "sdpa"
            )
            self._model.set_attn_implementation(attn_eval)

        # Keep the trained replacement position-mask mode at evaluation. Earlier
        # versions reset to ``"all"`` here; that produced silent train/eval
        # drift at non-physics positions and was incompatible with the
        # replacement-modules mechanism (which has no per-position
        # routing under ``"all"``). Sampling and test-MSE now install the
        # same mask the training path uses (see ``prepare_sampling`` and
        # ``evaluation.py``); leaving the mode untouched preserves that.

    def sample_process(
        self,
        proc_id: int,
        n_samples: int,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        **kwargs,
    ) -> torch.Tensor:
        """Generate events for the process with the given global ``proc_id``.

        Additionally handles:
          - Variable output dimension (3 for 3-vector mode, 4 for full four-momenta)
          - On-shell mass handling: precomputes normalized log(m^2) values for each
            particle, which are injected during sampling to enforce mass constraints

        ``proc_id`` is the canonical, registry-assigned process identifier
        (``processes.json``) carried on every batch as
        ``batch["proc_idx"]``. It is also used directly for the process
        embedding lookup in ``prepare_sampling``.

        Returns:
            Tensor of shape (total_events, n_particles, 4) -- always 4D output,
            even in 3-vector mode (mass component is filled from on-shell constraints)
        """
        ds = self.data.dataset_by_proc_id(proc_id)
        # Activate the finetune overlay if a saved row exists for this
        # proc — otherwise fall back to the standard embedding lookup
        # (this is the only path that handles out-of-range proc_ids; see
        # ``OneHotVectorEmbedding.activate_proc``).
        proc_key = os.path.basename(os.path.dirname(ds.data_path)) if ds.data_path else None
        if proc_key is not None:
            finetune_dir = Path(self.cfg.run_dir) / "models" / "finetune_embeddings"
            unwrap_model(self._model).process_embedding.activate_proc(
                int(proc_id), proc_key, finetune_dir
            )
        # Translate to a positional index once for legacy lockstep lists
        # (``self.data.means`` / ``self.data.stds``); do not propagate.
        iproc = self.data.proc_id_to_iproc(proc_id)
        n_particles = ds.n_momenta
        output_dim = self._model.head.output_dim
        shape = (batch_size, n_particles, output_dim)
        n_batches = math.ceil(n_samples / batch_size)
        total_events = batch_size * n_batches

        # Build special token positions for the batch
        static_input = ds.static_data.data
        special_tokens_pos = {}
        for tok in self._model.special_token_id:
            base_pos0 = static_input[tok + "_pos_0"]
            base_pos1 = static_input[tok + "_pos_1"]
            special_tokens_pos[tok + "_pos_0"] = torch.cat(
                [base_pos0 + i for i in range(batch_size)]
            )
            special_tokens_pos[tok + "_pos_1"] = torch.cat(
                [base_pos1 for _ in range(batch_size)]
            )

        # Precompute normalized log(m^2) for on-shell mass enforcement during sampling.
        # For particles with known masses, the mass component is not sampled by the CFM
        # but instead set to log(m^2 + eps) in normalized coordinates. This ensures
        # exact mass-shell conditions (e.g. m_e = 0.000511 GeV for electrons).
        on_shell_logm2_normalized = None
        if ds.on_shell_masses is not None:
            mean = self.data.means[iproc]
            std = self.data.stds[iproc]
            on_shell_logm2_normalized = torch.zeros(
                n_particles, dtype=dtype, device=device
            )
            for p in range(n_particles):
                m = ds.on_shell_masses[p]
                if m is not None:
                    # Transform mass to log-space and apply the same normalization
                    # as the training data, so the model sees consistent values
                    raw_logm2 = np.log(m**2 + EPS2)
                    on_shell_logm2_normalized[p] = (
                        raw_logm2 - mean[p, 3].item()
                    ) / std[p, 3].item()

        # Forward eval-time drift-check toggle to the model
        self._model._sampling_drift_check = bool(
            getattr(self.cfg.evaluation, "sampling_drift_check", False)
        )
        self._model._sampling_drift_threshold = float(
            getattr(self.cfg.evaluation, "sampling_drift_threshold", 1.0e-2)
        )

        # Opt-in (``evaluation.sample_with_train_attn``): route the
        # per-particle sampling conditioning forward through the TRAINING
        # prefix-attention kernel (fp32 hydragen) instead of the default bf16
        # ``flash_attn_func`` decode, so sampled events come from the field the
        # model was optimised against. The fp32 path is only reachable on
        # ``packed_flash_attn`` (``custom_flash_attn`` consumes ``prefix_k_shared``
        # but still runs bf16 ``flash_attn_func``), so swap the kernel for the
        # sampling window and restore after. See
        # ``Qwen2ForEventGen._suffix_forward_train_attn``.
        m = unwrap_model(self._model)
        use_train_attn = bool(
            getattr(self.cfg.evaluation, "sample_with_train_attn", False)
        )
        saved_sample_attn = m.config._attn_implementation
        safe_prefix_len = None
        if use_train_attn:
            from src.networks.prefix_kv_cache import SPLIT_ATTENTION_MODE_TO_KERNEL
            mode = str(getattr(self.cfg.training, "prefix_attention_mode", "stacked"))
            if mode not in SPLIT_ATTENTION_MODE_TO_KERNEL:
                raise ValueError(
                    "evaluation.sample_with_train_attn=True requires "
                    "training.prefix_attention_mode to be a split mode "
                    f"({sorted(SPLIT_ATTENTION_MODE_TO_KERNEL)}); got '{mode}'. "
                    "The 'stacked' path has no shared-prefix fp32 kernel to "
                    "reuse at sample time."
                )
            m._sample_with_train_attn = True
            m._sample_prefix_attention_kernel = SPLIT_ATTENTION_MODE_TO_KERNEL[mode]
            # Layout B cuts the sampling prefix at the same ``safe_prefix_len``
            # training / test-MSE use (text only; ``event_start`` moves into the
            # suffix) so every particle's conditioning runs the hydragen kernel.
            # ``model=None`` ⇒ the physical cut (earliest pred / momentum pos).
            safe_prefix_len = int(
                self.data.get_prefix_lengths_per_process()[int(proc_id)]
            )
            if saved_sample_attn != "packed_flash_attn":
                LOGGER.info(
                    f"[Sampling] sample_with_train_attn=True: swapping attention "
                    f"kernel '{saved_sample_attn}' -> 'packed_flash_attn' "
                    f"(prefix kernel '{m._sample_prefix_attention_kernel}')."
                )
                m.set_attn_implementation("packed_flash_attn")
        else:
            m._sample_with_train_attn = False

        try:
            # Prepare sampling context
            sampling_ctx = self._model.prepare_sampling(
                proc_id=int(proc_id),
                batch_size=batch_size,
                device=device,
                dtype=dtype,
                static_input=static_input,
                special_tokens_pos=special_tokens_pos,
                use_usr_prompt=self.cfg.get("use_usr_prompt", False),
                safe_prefix_len=safe_prefix_len,
            )

            if on_shell_logm2_normalized is not None:
                sampling_ctx["on_shell_logm2_normalized"] = on_shell_logm2_normalized

            # Pre-allocate output buffer (always 4D)
            samples = torch.empty(
                total_events,
                n_particles,
                4,
                dtype=dtype,
                device=device,
            )

            # Use the unwrapped model for sampling (DDP wrapper doesn't expose .sample())
            sample_model = self._model
            for i in trange(n_batches, desc="Sampled batches"):
                batch = sample_model.sample(
                    shape,
                    device,
                    dtype,
                    sampling_ctx=sampling_ctx,
                    **kwargs,
                )
                samples[i * batch_size : (i + 1) * batch_size] = batch
        finally:
            if m.config._attn_implementation != saved_sample_attn:
                LOGGER.info(
                    f"[Sampling] restoring attention kernel "
                    f"'{m.config._attn_implementation}' -> '{saved_sample_attn}'."
                )
                m.set_attn_implementation(saved_sample_attn)

        return samples


@register_experiment("dy")
class DYExperiment(PartonExperiment):
    """Drell-Yan experiment: pp -> Z/gamma* -> e+ e-.

    Specialized variant of PartonExperiment with predefined virtual particle
    definitions for the e+e- system. The invariant mass of the lepton pair
    (particles 0 and 1) reconstructs the Z boson mass peak around 91 GeV.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self.plot_title = r"\mathrm{DY}"

    def init_data(self):
        super().init_data()
        # DY is single-process: patch the one dataset's plotting_config
        # with the Z/gamma* reconstruction. Ranges are always overridden
        # (metadata.json does not ship them); components/names only if
        # the metadata path didn't already supply them.
        pc = self.data.datasets[0].plotting_config
        pc.virtual_ranges = [
            [0, 500],
            [-np.pi, np.pi],
            [-6, 6],
            [60, 120],
        ]
        if not pc.virtual_components:
            pc.virtual_components = [[0, 1]]
            pc.virtual_names = [r"e^+e^-"]
