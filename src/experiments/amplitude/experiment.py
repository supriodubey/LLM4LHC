"""
Amplitude-regression experiment, AmplitudeExperiment (``exp_type: amplitude``):
the pretrained LLM reads the process prompt and the momenta of every particle;
a regression head predicts the standardised log|M|^2 of the event.
register_amplitude_modules names its custom modules in the shared helpers when
a run starts.

Differences from the parton (CFM) experiment, all set by config/base_amplitude.yaml
and checked here:

  * data: ``data.amplitude_dir/processes/<folder>/<data.amplitude_file>``
    (running alpha_s by default) instead of ``parton_dir/processes/*/momenta.npy``;
    the process / particle registries still come from ``parton_dir/metadata``.
  * sequence: the two incoming partons are momentum slots too
    (``amplitude.incoming_slots``), and no slot is stripped
    (``strip_last_event_token: false``) -- the amplitude depends on every
    momentum. The readout reads outgoing slots only: the last slot, or with
    ``incoming_slots: false`` the sum / mean over all slots.
  * particle types: ``type_idx`` from the particle registry by NAME (incoming
    and outgoing); the parton experiment reads ``outgoing_ids`` from
    processes.json, which this registry does not carry.
  * batches: one process per batch, in random order (``training.one_process_per_batch``,
    ``training.batch_process_order: random``), as in the cfm_head and the runs that
    evaluation_scripts/amplitude plots;
    the experiment accepts this only with ``amplitude.allow_one_process_per_batch: true``
    and otherwise requires mixed-process batches.
  * evaluation: AmplitudeEvaluation (per-process RMSE, |Delta|, rate, shape)
    instead of CFM sampling + classifier.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import OmegaConf, open_dict

from src.experiments.amplitude.data import MOMENTUM_SCALINGS, AmplitudeData
from src.experiments.amplitude.dataset import alpha_s_input_mode
from src.experiments.amplitude.evaluation import AmplitudeEvaluation, HeldOutMonitor
from src.experiments.amplitude.trainer import AmplitudeTrainer
from src.experiments.experiment import register_experiment
from src.experiments.partonlevel.experiment import PartonExperiment
from src.models.LLM.Qwen3VL.static_shape_attention import patch_text_attention_static_shapes
from src.models.LLM.particle_adapter import quantum_number_table, quantum_numbers
from src.networks.amplitude_head import VALID_READOUTS
from src.utils.helpers import resolve_phases
from src.utils.logger import LOGGER
from src.utils.misc import is_main_process, unwrap_model

# The ``amplitude:`` config block; any other key raises.
AMPLITUDE_KEYS = {"readout", "particle_adapter", "log_alpha_s_into_adapter", "adapter_gate",
                  "momentum_scaling", "allow_resume_after_code_change",
                  "allow_one_process_per_batch", "incoming_slots",
                  "alpha_s_input", "rotation_augmentation", "target_standardisation",
                  "type_vectors", "onehot_type_vectors", "onehot_process_vector"}
# model._target_ of the backbones whose EventGenerator carries the amplitude path
QWEN3VL_BACKBONE = "src.models.LLM.construct_model.LLM_Qwen3VL"
AMPLITUDE_BACKBONES = {"src.models.LLM.construct_model.LLM",   # Qwen2
                       QWEN3VL_BACKBONE}                       # Qwen3-VL (images)
# coordinates -> angles_to_trigonometry: phi enters as (cos phi, sin phi), as in the cfm_head
AMPLITUDE_COORDINATES = {"Fourmomenta": False, "LogPtPhiEtaLogM2": True}
SRC_DIR = Path(__file__).resolve().parents[2]            # the repo's src/
FINGERPRINT_FILE = "code_fingerprint.json"


def register_amplitude_modules() -> None:
    """Name the amplitude experiment's two custom modules in the cfm_head helpers' lists
    (src.utils.helpers), as the cfm_head names its own (momentum_embedding, mass_adapter, ...):
    _CUSTOM_UPSTREAM_MODULES (trainable with a frozen backbone, cut of the prefix-KV cache),
    _UPSTREAM_MODULE_TO_POS_KEY (the first sequence position each writes to) and
    _EMBEDDING_NAME_TAGS (their optimizer group). The amplitude experiment calls this when a
    run starts, so cfm_head runs never see the names. The weight-decay exemption of the
    alpha_s token is a setting of the training phase (training.phases[0].no_decay_name_tags
    in config/base_amplitude.yaml)."""
    from src.utils import helpers
    modules = ("particle_adapter", "alpha_s_embedding")
    helpers._CUSTOM_UPSTREAM_MODULES = tuple(dict.fromkeys(helpers._CUSTOM_UPSTREAM_MODULES + modules))
    helpers._UPSTREAM_MODULE_TO_POS_KEY.setdefault("particle_adapter", "momenta_pos_1")
    helpers._UPSTREAM_MODULE_TO_POS_KEY.setdefault("alpha_s_embedding", "event_start_pos_1")
    helpers._EMBEDDING_NAME_TAGS = tuple(dict.fromkeys(
        helpers._EMBEDDING_NAME_TAGS + tuple(f"{m}." for m in modules)))


def code_fingerprint(src_dir: Path) -> str:
    """sha256 over the relative paths and contents of every .py file below src_dir."""
    h = hashlib.sha256()
    for f in sorted(p for p in src_dir.rglob("*.py") if "__pycache__" not in p.parts):
        h.update(str(f.relative_to(src_dir)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


@register_experiment("amplitude")
class AmplitudeExperiment(PartonExperiment):
    """LLM + regression head for log|M|^2 across many processes."""


    def __init__(self, cfg):
        super().__init__(cfg)
        # every mandatory value (???) must be set: the cfm_head reads finetune.pretrained_ckpt
        # with .get(), which gives None for ???, so the zero-shot test would evaluate an
        # untrained model; init_physics fills data.procs
        missing = sorted(OmegaConf.missing_keys(cfg) - {"data.procs"})
        if missing:
            raise ValueError(f"mandatory config values still ???: {missing}; set them on the command line, "
                             "e.g. finetune.pretrained_ckpt=<trained run>/models/model_run0.pt")
        amp = cfg.get("amplitude", None)
        if amp is None:
            raise ValueError("exp_type=amplitude needs an `amplitude:` config block "
                             f"(keys {sorted(AMPLITUDE_KEYS)})")
        unknown = set(amp.keys()) - AMPLITUDE_KEYS
        if unknown:
            raise ValueError(f"amplitude: unknown keys {sorted(unknown)}; valid: {sorted(AMPLITUDE_KEYS)}")
        fixed = amp.get("target_standardisation", None)
        if fixed is not None and set(fixed.keys()) != {"a", "b", "sigma"}:
            raise ValueError(f"amplitude.target_standardisation keys {sorted(fixed.keys())}; "
                             "expected exactly ['a', 'b', 'sigma'] (or null to fit them)")
        if amp.readout not in VALID_READOUTS:
            raise ValueError(f"amplitude.readout={amp.readout!r}; valid: {VALID_READOUTS}")
        if amp.momentum_scaling not in MOMENTUM_SCALINGS:
            raise ValueError(f"amplitude.momentum_scaling={amp.momentum_scaling!r}; "
                             f"valid: {MOMENTUM_SCALINGS}")
        if amp.momentum_scaling == "partonic_frame" and cfg.coordinates != "Fourmomenta":
            raise ValueError("amplitude.momentum_scaling=partonic_frame boosts (E, px, py, pz): "
                             f"needs coordinates=Fourmomenta, got {cfg.coordinates!r}")
        if amp.momentum_scaling != "per_component" and cfg.coordinates != "Fourmomenta":
            raise ValueError(f"amplitude.momentum_scaling={amp.momentum_scaling!r} divides (E, px, py, pz) "
                             f"by one factor: needs coordinates=Fourmomenta, got {cfg.coordinates!r}")
        # the random azimuthal rotation is exact in two input representations: the cfm_head
        # coordinates (phi column shifted; the incoming partons have no azimuth) and the
        # partonic frame ((px', py') rotated: one scale, nothing subtracted, incoming
        # partons along the beam); z-scored components do not rotate
        rotation_exact = ((cfg.coordinates == "LogPtPhiEtaLogM2" and not amp.incoming_slots)
                          or amp.momentum_scaling == "partonic_frame")
        if amp.rotation_augmentation and not rotation_exact:
            raise ValueError("amplitude.rotation_augmentation needs coordinates=LogPtPhiEtaLogM2 with "
                             "incoming_slots=false (phi shift) or momentum_scaling=partonic_frame "
                             f"((px', py') rotation); got coordinates={cfg.coordinates!r}, "
                             f"momentum_scaling={amp.momentum_scaling!r}, incoming_slots={amp.incoming_slots}")
        alpha_s_input = alpha_s_input_mode(amp.alpha_s_input)
        if alpha_s_input != "none" and amp.log_alpha_s_into_adapter:
            raise ValueError(f"log alpha_s enters either through amplitude.alpha_s_input={alpha_s_input!r} "
                             "or inside the particle adapter, not both")
        # mu_n counts the outgoing particles and the head reads outgoing slots only:
        # with the incoming partons as slots, the readout is the last slot (the last
        # outgoing particle); sum / mean would read the incoming slots too
        if amp.incoming_slots and amp.readout != "last":
            raise ValueError(f"amplitude.readout={amp.readout!r} reads every momentum slot, the incoming "
                             "partons too; with amplitude.incoming_slots=true use readout=last (the last "
                             "outgoing particle)")
        if not amp.incoming_slots and amp.particle_adapter:
            raise ValueError("amplitude.incoming_slots=false: the particle adapter flags incoming slots; "
                             "keep incoming_slots=true with the adapter")
        if amp.adapter_gate and not amp.particle_adapter:
            raise ValueError("amplitude.adapter_gate needs amplitude.particle_adapter")
        if amp.log_alpha_s_into_adapter and not amp.particle_adapter:
            raise ValueError("amplitude.log_alpha_s_into_adapter needs amplitude.particle_adapter")
        # amplitude.type_vectors (type vectors for text encodings):
        # the one-hot encoding's particle-type vectors for a prompt (text / image) encoding, to test
        # whether the one-hot encoding's held-out advantage is the per-particle identity
        if not isinstance(amp.type_vectors, bool):
            raise ValueError(f"amplitude.type_vectors={amp.type_vectors!r}; expected true or false")
        if amp.type_vectors and not cfg.use_usr_prompt:
            raise ValueError("amplitude.type_vectors adds the one-hot encoding's particle-type vectors to a "
                             "text / image encoding; the one-hot encoding (use_usr_prompt=false) has them already")
        if amp.type_vectors and amp.particle_adapter:
            raise ValueError("amplitude.type_vectors and amplitude.particle_adapter both add a per-species "
                             "vector at every momentum slot; use one")
        # amplitude.onehot_type_vectors (one-hot without type vectors):
        # the control: one-hot with its process vector only, no particle-type vectors
        if not isinstance(amp.onehot_type_vectors, bool):
            raise ValueError(f"amplitude.onehot_type_vectors={amp.onehot_type_vectors!r}; expected true or false")
        if not amp.onehot_type_vectors and cfg.use_usr_prompt:
            raise ValueError("amplitude.onehot_type_vectors=false removes the one-hot encoding's particle-type "
                             "vectors; a text / image encoding has none (amplitude.type_vectors adds them)")
        # amplitude.onehot_process_vector (species only):
        # one-hot without its process vector: the particle-type vectors are the only process information
        if not isinstance(amp.onehot_process_vector, bool):
            raise ValueError(f"amplitude.onehot_process_vector={amp.onehot_process_vector!r}; expected true or false")
        if not amp.onehot_process_vector:
            if cfg.use_usr_prompt:
                raise ValueError("amplitude.onehot_process_vector=false removes the one-hot encoding's process "
                                 "vector; a text / image encoding has none")
            ef_ = cfg.get("embed_finetuning", None)
            if ef_ is not None and ef_.get("enabled", False):
                raise ValueError("amplitude.onehot_process_vector=false: embed_finetuning fits the held-out "
                                 "processes' process vectors, which the model does not use; disable it")
        if cfg.model.head.readout != amp.readout:
            raise ValueError(f"model.head.readout={cfg.model.head.readout!r} must equal "
                             f"amplitude.readout={amp.readout!r} (the head reads it)")
        if cfg.strip_last_event_token:
            raise ValueError("strip_last_event_token must be false: every momentum slot is an "
                             "input and is read out")
        if cfg.training.one_process_per_batch and not amp.get("allow_one_process_per_batch", False):
            raise ValueError("training.one_process_per_batch must be false for amplitude "
                             "regression (single-process batches collapse it to a constant); "
                             "amplitude.allow_one_process_per_batch=true to test it deliberately")
        # (E, px, py, pz), or the cfm_head coordinates (log pT, phi, eta, log m^2) with phi -> (cos, sin)
        if cfg.coordinates not in AMPLITUDE_COORDINATES:
            raise ValueError(f"coordinates={cfg.coordinates!r}; valid: {sorted(AMPLITUDE_COORDINATES)}")
        if bool(cfg.angles_to_trigonometry) != AMPLITUDE_COORDINATES[cfg.coordinates]:
            raise ValueError(f"angles_to_trigonometry must be {AMPLITUDE_COORDINATES[cfg.coordinates]} "
                             f"for coordinates={cfg.coordinates!r}")
        if cfg.get("predict_3vector", False):
            raise ValueError("predict_3vector is a CFM option; set it false")
        if cfg.training.get("adaptive_micro_batch_enabled", False):
            raise ValueError("adaptive micro-batching slices CFM batch keys only; the "
                             "amplitude keys would be dropped -- keep it disabled")
        ef = cfg.get("embed_finetuning", None)
        if ef is not None and ef.get("enabled", False):
            # the cfm_head one-hot protocol: after training, fit each held-out process's
            # embedding row (overlay) on that process's own train split
            if cfg.use_usr_prompt:
                raise ValueError("embed_finetuning fits the one-hot process embedding: it needs "
                                 "use_usr_prompt=false (text encodings have no process row)")
            if cfg.data.get("dynamic_subsample", None) is None or cfg.data.get("subsample", None) is not None:
                raise ValueError("embed_finetuning: held-out processes take the dynamic_subsample "
                                 "partition of the training processes; set data.dynamic_subsample")
        if cfg.model._target_ not in AMPLITUDE_BACKBONES:
            raise ValueError(f"model._target_={cfg.model._target_!r}: the amplitude head and "
                             "particle adapter are implemented on the Qwen2 and Qwen3-VL "
                             f"EventGenerators only ({sorted(AMPLITUDE_BACKBONES)})")
        if cfg.backend.ddp:
            raise ValueError("backend.ddp: AmplitudeEvaluation does not gather predictions "
                             "across ranks (metrics would cover 1/world_size of the events)")
        # valid config: tell the cfm_head helpers about the amplitude modules, and give the
        # Qwen3-VL backbone its static-shape attention (both for this run only)
        register_amplitude_modules()
        if cfg.model._target_ == QWEN3VL_BACKBONE:
            patch_text_attention_static_shapes()

    def _check_event_counts(self) -> None:
        """The batch sampler floors (drop_last) each process's events per epoch
        to the smallest process and then to a multiple of the batch size, for
        training, validation and the test loader alike. Require exact division
        so every configured event is used, instead of silently dropping some."""
        folders = list(self.cfg.data.procs.keys())
        held = set(self.cfg.data.exclude_from_training)
        train = [ds for f, ds in zip(folders, self.data.datasets) if f not in held]
        per_epoch = min(len(ds.train_events) for ds in train)
        cap = self.data.train_events_per_process_per_epoch()
        if cap is not None:
            if cap > per_epoch:
                raise ValueError(f"{cap} training events per process per epoch requested, "
                                 f"the smallest train pool has {per_epoch}")
            per_epoch = cap
        n_val = min(len(ds.val_events) for ds in train)
        n_test = min(len(ds.test_events) for ds in self.data.datasets if len(ds.test_events))
        bs, vbs = int(self.cfg.training.batch_size), int(self.cfg.training.val_batch_size)
        for label, n, b in (("training events per process per epoch", per_epoch, bs),
                            ("validation events per process", n_val, vbs),
                            ("test events per process (smallest)", n_test, vbs)):
            if n % b:
                raise ValueError(f"{label} = {n} is not a multiple of the batch size {b}: the "
                                 f"sampler would drop {n % b} of them per process")
        LOGGER.info(f"[amplitude] per process: {per_epoch} training events per epoch "
                    f"(batch {bs}), {n_val} validation, {n_test} test events")

    def init_physics(self):
        """Discover amplitude files, build per-process metadata, apply the
        held-out split (``data.exclude_from_training_file``)."""
        parton_dir = self.cfg.data.parton_dir
        amp_dir = self.cfg.data.amplitude_dir
        amp_file = self.cfg.data.amplitude_file
        with open(os.path.join(parton_dir, "metadata", "processes.json")) as f:
            processes_json = json.load(f)
        with open(os.path.join(parton_dir, "metadata", "particles.json")) as f:
            particles_json = json.load(f)
        self.particles_meta = particles_json
        self.num_particle_types = particles_json["num_particles"]
        self.num_total_processes = processes_json["num_processes"]
        particle = {p["name"]: p for p in particles_json["particles"]}
        proc_id = {p["folder"]: p["id"] for p in processes_json["processes"]}

        processes_dir = os.path.join(amp_dir, "processes")
        folders = sorted(d for d in os.listdir(processes_dir)
                         if os.path.isfile(os.path.join(processes_dir, d, amp_file)))
        requested = self.cfg.data.get("processes", None)
        if requested is not None:
            missing = sorted(set(requested) - set(folders))
            if missing:
                raise ValueError(f"requested processes without {amp_file}: {missing}")
            folders = [f for f in folders if f in set(requested)]

        exclude = list(self.cfg.data.get("exclude_from_training", []) or [])
        exclude_file = self.cfg.data.get("exclude_from_training_file", None)
        if exclude_file is not None:
            with open(exclude_file) as f:
                split = json.load(f)
            for group in split.get("interpolation", []) + split.get("extrapolation", []):
                exclude += [g for g in group.get("folders", []) if g not in exclude]

        procs, max_n = {}, 0
        diagram_source = self.cfg.get("diagram_source", None)
        for folder in folders:
            if folder not in proc_id:
                raise ValueError(f"{folder} is not in {parton_dir}/metadata/processes.json")
            proc_dir = os.path.join(processes_dir, folder)
            with open(os.path.join(proc_dir, "metadata.json")) as f:
                meta = json.load(f)
            order = meta["amplitude_data"]["particle_order"]
            if not order.startswith("incoming"):
                raise ValueError(f"{folder}: particle_order {order!r}; expected incoming first")
            names = meta["incoming"] + meta["outgoing"]
            unknown = sorted(set(names) - set(particle))
            if unknown:
                raise ValueError(f"{folder}: particles {unknown} not in particles.json")
            if meta["amplitude_data"]["n_part"] != len(names):
                raise ValueError(f"{folder}: n_part {meta['amplitude_data']['n_part']} != "
                                 f"{len(names)} listed particles")
            self.processes_meta[folder] = {
                "proc_id": proc_id[folder],
                "type_idx": [particle[n]["id"] for n in names],
                "masses": [float(particle[n]["mass_gev"]) for n in names],
                "incoming_names": list(meta["incoming"]),
                "outgoing_names": list(meta["outgoing"]),
                "n_incoming": len(meta["incoming"]),
                "proc_str": meta["proc_str"],
                "madgraph_process": meta["madgraph_process"],
            }
            entry = {"data_path": os.path.join(proc_dir, amp_file)}
            # prompt side: the same diagram discovery as the parton experiment
            if diagram_source:
                scan_dir = os.path.join(proc_dir, "diagrams", diagram_source)
                if os.path.isdir(scan_dir):
                    contents = sorted(os.listdir(scan_dir))
                    texts = [os.path.join(scan_dir, f) for f in contents if f.lower().endswith(".txt")]
                    images = [os.path.join(scan_dir, f) for f in contents
                              if f.lower().endswith((".png", ".jpg", ".jpeg"))]
                    if texts:
                        entry["diagram_text_paths"] = texts
                    if images:
                        entry["image_paths"] = images
            procs[folder] = entry
            max_n = max(max_n, len(names))

        with open_dict(self.cfg):
            self.cfg.data.procs = procs
            self.cfg.data.exclude_from_training = [f for f in exclude if f in procs]
        self.n_particles = self.n_hard_particles = max_n
        self.on_shell_list = list(range(max_n))
        self.on_shell_mass = [0.0] * max_n
        self.obs_names_index = [f"p{i + 1}" for i in range(max_n)]
        n_held = len(self.cfg.data.exclude_from_training)
        LOGGER.info(f"[amplitude] {len(procs)} processes from {processes_dir} ({amp_file}): "
                    f"{len(procs) - n_held} training, {n_held} held out")

    def _check_code_on_resume(self) -> None:
        """The pipeline auto-resumes from models/*_latest.pt without asking. A
        run started with other code (a fix after a crash, say) would continue
        from weights trained with the old code, so a resume with a changed
        src/ raises unless amplitude.allow_resume_after_code_change is set.
        Config changes (e.g. more epochs to extend a run) are not checked here;
        changed standardisations raise in AmplitudeData."""
        path = os.path.join(self.cfg.run_dir, FINGERPRINT_FILE)
        now = code_fingerprint(SRC_DIR)
        if self.resume and os.path.isfile(path):
            with open(path) as f:
                saved = json.load(f)["src_sha256"]
            if saved != now:
                if not self.cfg.amplitude.allow_resume_after_code_change:
                    raise RuntimeError(
                        f"{self.cfg.run_dir} holds a checkpoint trained with other code: src/ "
                        f"changed since the run started ({FINGERPRINT_FILE}: {saved[:12]}, now "
                        f"{now[:12]}). Resuming would continue from weights of the old code. Use "
                        "a new run_name, or set amplitude.allow_resume_after_code_change=true "
                        "if continuing is intended.")
                LOGGER.warning(f"[amplitude] resuming across a src/ change ({saved[:12]} -> "
                               f"{now[:12]}): amplitude.allow_resume_after_code_change=true")
            return
        if self.resume:
            LOGGER.warning(f"[amplitude] resuming a run without {FINGERPRINT_FILE} (started "
                           "before the check existed): code changes cannot be detected")
        if self.cfg.get("save", True) and is_main_process():
            os.makedirs(self.cfg.run_dir, exist_ok=True)
            with open(path, "w") as f:
                json.dump({"src_sha256": now}, f, indent=1)

    def init_data(self):
        self._check_code_on_resume()
        self.data = AmplitudeData(cfg=self.cfg, coordinates=self.coordinates, dtype=self.dtype)
        ef = self.cfg.get("embed_finetuning", None)
        finetune = ef is not None and bool(ef.get("enabled", False))
        if ef is not None and ef.get("train_test_val", None) is not None:
            raise ValueError("embed_finetuning.train_test_val is not supported (as "
                             "PartonExperiment.init_data): held-out processes use data.train_test_val")
        self.data.load_and_preprocess(
            processes_meta=self.processes_meta,
            exclude_from_training=list(self.cfg.data.exclude_from_training),
            # as PartonExperiment.init_data: held-out processes get the training
            # partition (train pool / val / test) for the embedding finetune
            finetune_split=list(self.cfg.data.train_test_val) if finetune else None,
        )
        self.n_particles = max(ds.n_momenta for ds in self.data.datasets)
        self._check_event_counts()
        self._check_readout_slots()

    def _check_readout_slots(self) -> None:
        """readout=last reads the last momentum slot of every event. The incoming
        partons fill the first ``first_outgoing_slot`` slots (incoming first, as
        init_physics requires), so the last slot is an outgoing particle iff it
        lies behind them; sum / mean with incoming slots are refused in __init__."""
        for ds in self.data.datasets:
            if ds.n_momenta - 1 < ds.first_outgoing_slot:
                raise ValueError(f"{ds.data_path}: {ds.n_momenta} slots, the first {ds.first_outgoing_slot} "
                                 "incoming; the readout would read an incoming slot")

    def init_model(self):
        """The parton experiment's model construction, with the particle adapter
        (amplitude.particle_adapter) and the alpha_s token at <|event_start|>
        (amplitude.alpha_s_input=event_token) passed to the model config, and the
        adapter's quantum-number table standardised over the training processes'
        slots."""
        amp = self.cfg.amplitude
        alpha_s_input = alpha_s_input_mode(amp.alpha_s_input)
        for key, source in (("particle_adapter_config", "amplitude.particle_adapter / "
                                                        "amplitude.log_alpha_s_into_adapter"),
                            ("alpha_s_token", "amplitude.alpha_s_input"),
                            ("type_vectors", "amplitude.type_vectors"),
                            ("onehot_process_vector", "amplitude.onehot_process_vector"),
                            ("onehot_type_vectors", "amplitude.onehot_type_vectors")):   # set here only
            if key in self.cfg.model.model_config:
                raise ValueError(f"model.model_config.{key} is set from {source}; do not set it directly")
        with open_dict(self.cfg):
            self.cfg.model.model_config.particle_adapter_config = {
                "enabled": bool(amp.particle_adapter),
                "log_alpha_s": bool(amp.log_alpha_s_into_adapter),
                "gated": bool(amp.adapter_gate)}
            self.cfg.model.model_config.alpha_s_token = alpha_s_input == "event_token"
            # amplitude.type_vectors (type vectors for text encodings): to the model
            self.cfg.model.model_config.type_vectors = bool(amp.type_vectors)
            # amplitude.onehot_type_vectors (one-hot without type vectors): to the model
            self.cfg.model.model_config.onehot_type_vectors = bool(amp.onehot_type_vectors)
            # amplitude.onehot_process_vector (species only): to the model
            self.cfg.model.model_config.onehot_process_vector = bool(amp.onehot_process_vector)
            # extra per-token features after the coordinates: log shat (partonic
            # frame), then log alpha_s (amplitude.alpha_s_input=particles)
            self.cfg.model.model_config.momentum_extra_features = (
                int(amp.momentum_scaling == "partonic_frame") + int(alpha_s_input == "particles"))
        super().init_model()
        adapter = unwrap_model(self.model).particle_adapter
        if adapter is None:
            return
        mass = {p["name"]: p["mass_gev"] for p in self.particles_meta["particles"]}
        for meta in self.processes_meta.values():          # every slot has SM quantum numbers
            for name in meta["incoming_names"] + meta["outgoing_names"]:
                quantum_numbers(name, True, mass[name])
        held = set(self.cfg.data.exclude_from_training)
        slots = [(name, i < meta["n_incoming"])
                 for folder, meta in self.processes_meta.items() if folder not in held
                 for i, name in enumerate(meta["incoming_names"] + meta["outgoing_names"])]
        table = quantum_number_table(self.particles_meta["particles"], slots).to(adapter.qn_table.device)
        with torch.no_grad():
            if bool(adapter.qn_table.any()):
                # loaded from a checkpoint (resume / warm start / finetune): the
                # MLP was trained on that standardisation; refuse a different one
                if not torch.allclose(adapter.qn_table, table, rtol=1e-6, atol=1e-6):
                    raise ValueError("the checkpoint's quantum-number table differs from the one "
                                     "standardised over the current training processes (changed "
                                     "split?); the adapter MLP was trained on the saved one")
            else:
                adapter.qn_table.copy_(table)
        LOGGER.info(f"[amplitude] particle adapter: quantum numbers standardised over "
                    f"{len(slots)} training particle slots"
                    + (", log alpha_s inside" if adapter.log_alpha_s else ""))

    def after_validation_callback(self):
        """Held-out RMSE curve after every validation pass (monitoring only);
        ``evaluation.held_out_monitor_events: null`` turns it off."""
        n = self.cfg.evaluation.held_out_monitor_events
        return None if n is None else HeldOutMonitor(self, int(n))

    def finetune(self):
        """The cfm_head embedding finetuning of the held-out one-hot rows
        (PartonExperiment.finetune; embed_finetuning.enabled). Evaluation then
        reports held-out processes zero-shot and with the fitted rows."""
        return super().finetune()

    # ------------------------------------------------------------------
    # Copies of three BaseExperiment methods, so the cfm_head files stay unchanged. Each
    # differs from the cfm_head original only where marked 'amplitude': the evaluation
    # stage, the trainer with the held-out curve after each validation, and the per-epoch
    # training draw of the prefix-KV loaders.
    # ------------------------------------------------------------------

    def full_run(self):
        """Core experiment pipeline: init -> train -> finetune -> evaluate -> report.

        This method is called by ``__call__`` after all infrastructure (logging,
        directories, backend) is ready.  It persists the config and git state for
        reproducibility, then proceeds through the four main stages.
        """
        t0 = time.time()

        # save config (both a generic copy and a run-index-specific copy).
        # Rank-0 only — non-master ranks would race on the same files.
        LOGGER.debug(OmegaConf.to_yaml(self.cfg))
        if is_main_process():
            self._save_config("config.yaml")
            self._save_config(f"config_{self.cfg.run_idx}.yaml")
            self._save_git_info()

        # --- Initialization stage ---
        self.init_physics()        # Define physics process (particle content, etc.)
        self.init_coordinates()    # Set up coordinate system (pT/eta/phi, etc.)
        self.init_data()           # Load and preprocess data

        # Skip model construction when only re-plotting (no training, no sampling).
        # The model is expensive to build (loads pretrained weights, reserves GPU memory)
        # and is not needed if samples already exist on disk.
        _needs_model = self.cfg.train or (
            self.cfg.evaluate and getattr(self.cfg.evaluation, "sample", True)
        )
        if _needs_model:
            self.init_model()          # Build / load the neural network
            self.init_static_data()    # Prepare static tensors (e.g. image tokens, masks)
        else:
            LOGGER.info("Skipping model construction (train=false, sample=false)")

        # --- Training stage ---
        if self.cfg.train:
            self.train()
            # Free training resources (dataloaders, trainer) before evaluation
            # to reduce peak GPU memory
            self.data.del_data_loaders()
            del self.trainer
            self.trainer = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # --- Fine-tuning hook (no-op by default) ---
        self.finetune()

        # --- Evaluation stage (sampling + classifier + plots) ---
        # All ranks enter so multi-GPU sampling can split work across ranks;
        # ``Evaluation.run`` keeps test-MSE / classifier / plotting rank-0-only
        # via internal ``is_main_process()`` gates and barriers.
        if self.cfg.evaluate:
            AmplitudeEvaluation(self).run()     # amplitude: the one change

        # Log peak GPU memory usage
        if self.device.type == "cuda" and torch.cuda.is_available():
            max_used = torch.cuda.max_memory_allocated()
            max_total = torch.cuda.mem_get_info()[1]
            LOGGER.info(
                f"GPU RAM information: max_used = {max_used/1e9:.3} GB, max_total = {max_total/1e9:.3} GB"
            )

        if self.tb_writer is not None:
            self.tb_writer.close()

        # DDP cleanup
        if self.cfg.backend.ddp:
            if dist.is_initialized():
                dist.destroy_process_group()

        dt = time.time() - t0
        LOGGER.info(
            f"Finished experiment {self.cfg.exp_name}/{self.cfg.run_name} after {dt/60:.2f}min = {dt/60**2:.2f}h"
        )

    def train(self):
        """Run multi-phase training (or a single full phase if no phases configured).

        For each phase:
            1. Build the appropriate train / val loaders. ``head`` phases first
               run the regular loaders through the (now-frozen) backbone via
               :meth:`Trainer.build_backbone_cache`, then swap to the cached
               iterator before the loop starts.
            2. Hand the loaders to the trainer via :meth:`Trainer.set_loaders`.
            3. Call :meth:`Trainer.run_phase` for that phase.

        Single-phase configs (``cfg.training.phases is None``) hit the
        synthesised one-element fallback inside :func:`resolve_phases`, so
        the legacy behaviour is preserved.

        After all phases finish, the global best across phases is loaded
        into the in-memory model so evaluation runs on it.
        """
        # Default loaders are created once and reused by full phases. Head
        # phases will override them inside the loop and restore on cleanup.
        self.data.create_dataloaders()

        # Compute legacy iteration counts so any code reading them keeps
        # working (these only reflect the *first* loader; phase configs
        # override loop length internally via per-phase epochs).
        with open_dict(self.cfg):
            self.cfg.training.iterations_per_epoch = len(self.data.train_loader)
            self.cfg.training.iterations = (
                self.cfg.training.iterations_per_epoch * self.cfg.training.epochs
            )

        self.trainer = AmplitudeTrainer(     # amplitude
            train_cfg=self.cfg.training,
            model=self.model,
            train_loader=self.data.train_loader,
            val_loader=self.data.val_loader,
            run_dir=str(self.cfg.run_dir),
            run_idx=int(self.cfg.run_idx),
            proc_id_to_name=self.data.get_proc_id_to_name(),
            eval_dir=str(self.cfg.eval_dir),
            optimizer=None,
            scheduler=None,
            tb_writer=self.tb_writer,
            # Both ``save`` and ``save_latest_ckpt`` are now policy-fixed
            # to True — checkpoints are mandatory, never config-controlled.
            save=True,
            save_latest_ckpt=True,
            device=self.device,
            resume_checkpoint=self.resume_checkpoint,
        )
        self.trainer.after_validation = self.after_validation_callback()   # amplitude

        # Resolve phases (single full phase by default). DDP-specific
        # safety overrides happened earlier in ``_resolve_run_identity``
        # so the wrapper built by ``init_model`` already uses the right
        # ``static_graph`` / ``find_unused_parameters`` settings.
        phases = resolve_phases(self)

        # Resume metadata: which phase to restart in, and how many global
        # steps were already completed before that phase started.
        resume_ts = (self.resume_checkpoint or {}).get("training_state") or {}
        start_phase_idx = int(resume_ts.get("phase_idx", 0))
        step_offset = int(resume_ts.get("phase_step_offset", 0))
        phase_resume = self.resume_checkpoint if self.resume_checkpoint else None

        for idx, phase_cfg in enumerate(phases):
            if idx < start_phase_idx:
                LOGGER.info(f"Skipping completed phase {idx} ({phase_cfg['type']})")
                continue
            resume_ckpt = phase_resume if idx == start_phase_idx else None
            phase_resume = None

            self._setup_phase_loaders(phase_cfg)
            _, _, final_step = self.trainer.run_phase(
                phase_cfg=phase_cfg,
                phase_idx=idx,
                step_offset=step_offset,
                resume_checkpoint=resume_ckpt,
            )
            step_offset += int(final_step)
            self._teardown_phase_loaders(phase_cfg)

        # Promote global best model across phases (loads into in-memory model)
        self.trainer._promote_global_best()

        # Save final model snapshot for evaluation
        if self.cfg.save and is_main_process():
            self.trainer.save_model()
            if self.cfg.eval_dir is not None and Path(self.cfg.eval_dir).resolve() != Path(self.cfg.run_dir).resolve():
                self.trainer.save_model(target_dir=str(self.cfg.eval_dir))

        # Copy training history from the Trainer for later plotting / logging
        self.train_lr = self.trainer.train_lr
        self.train_loss = self.trainer.train_loss
        self.val_loss = self.trainer.val_loss
        self.train_grad_norm = self.trainer.train_grad_norm
        self.val_metrics = self.trainer.val_metrics

        self.data.del_data_loaders()

    def _install_suffix_only_loaders(self, phase_cfg: dict, prefix_kv_cache) -> None:
        """Replace the data loaders with suffix-only variants.

        The packed-varlen prefix path supports mixed-proc batches, so the
        sampler's ``one_process_per_batch`` is taken from ``cfg.training``
        — no prefix-cache-specific override needed. The new order /
        grouping knobs (``batch_process_order``,
        ``same_process_grad_accum``) are read from ``phase_cfg`` first
        (so per-phase ``gradient_accumulation_steps`` overrides are
        honored) and fall back to ``cfg.training``.
        """
        from torch.utils.data import DataLoader

        # Drop the existing loaders first, then swap each dataset's
        # static_data from Full → Suffix. The Suffix variant drops
        # image / image_grid / image_mask and pre-slices every
        # prefix-side field so the DataLoader worker no longer pickles
        # prefix-only tensors per sample. The original StaticData is
        # stashed on the dataset for restoration at phase teardown.
        self.data.del_data_loaders()
        self.data.swap_in_suffix_static_data(
            prefix_kv_cache=prefix_kv_cache,
            special_tokens_id=self.data.special_tokens_id,
        )
        # Free the per-process prefix-only static data (e.g.
        # ``pixel_values`` for Qwen3-VL — ~30–50 GB at ~1500 procs).
        # The suffix-only collate / loader never reads these during
        # the prefix-cached phase; their information is baked into
        # the prefix KV cache. Restored by
        # :meth:`BaseData.rehydrate_prefix_only_static` at phase
        # teardown before :meth:`restore_full_static_data` runs.
        self.data.evict_prefix_only_static()

        # Re-derive the same samplers / datasets as create_dataloaders, but
        # with the suffix-only collate.
        from src.utils.sampler import MultiDatasetBatchSampler, resolve_sampler_order_and_group
        from src.utils.misc import get_rank, get_world_size

        pad_token_id = self.data.processor.tokenizer.pad_token_id
        train_ds = self.data._get_concat_train_dataset()
        val_ds = self.data._get_concat_val_dataset()

        ddp = self.cfg.backend.ddp
        rank = get_rank() if ddp else 0
        world_size = get_world_size() if ddp else 1

        one_process_per_batch = bool(getattr(self.cfg.training, "one_process_per_batch", False))
        phase_accum = int(phase_cfg.get(
            "gradient_accumulation_steps",
            getattr(self.cfg.training, "gradient_accumulation_steps", 1),
        ))
        phase_order = str(phase_cfg.get(
            "batch_process_order",
            getattr(self.cfg.training, "batch_process_order", "interleaved"),
        ))
        phase_same_accum = phase_cfg.get(
            "same_process_grad_accum",
            getattr(self.cfg.training, "same_process_grad_accum", 1),
        )
        train_order, train_group_size = resolve_sampler_order_and_group(
            one_process_per_batch=one_process_per_batch,
            batch_process_order=phase_order,
            same_process_grad_accum=phase_same_accum,
            gradient_accumulation_steps=phase_accum,
        )

        # Mirror ``data.create_dataloaders``: honor ``dynamic_subsample``
        # in the suffix-only train sampler. The per-epoch cap is the
        # train fraction of ``dynamic_subsample`` (see the matching
        # multiplication and rationale in ``partonlevel/data.py`` and
        # the partition logic in ``partonlevel/dataset.py``).
        max_train_per_proc = self.data.train_events_per_process_per_epoch()   # amplitude: the one change
        train_sampler = MultiDatasetBatchSampler(
            dataset_lengths=[len(ds) for ds in train_ds.datasets],
            shuffle=True,
            batch_size=self.cfg.training.batch_size,
            drop_last=True,
            one_process_per_batch=one_process_per_batch,
            batch_process_order=train_order,
            group_size=train_group_size,
            rank=rank,
            world_size=world_size,
            max_per_dataset_per_epoch=max_train_per_proc,
        )
        val_sampler = MultiDatasetBatchSampler(
            dataset_lengths=[len(ds) for ds in val_ds.datasets],
            shuffle=False,
            batch_size=self.cfg.training.val_batch_size,
            drop_last=True,
            one_process_per_batch=one_process_per_batch,
            batch_process_order="sequential",
            rank=rank,
            world_size=world_size,
        )

        collate_kwargs = dict(
            pad_token_id=pad_token_id,
            special_tokens_id=self.data.special_tokens_id,
            vector_embd_config=self.data.vector_embd_config,
            pad_sequence=False,                    # padding breaks per-event suffix lengths
            prefix_kv_cache=prefix_kv_cache,
        )
        train_collate = self.data._get_collate_fct_suffix_only(rotation_augmentation=True, **collate_kwargs)
        val_collate = self.data._get_collate_fct_suffix_only(rotation_augmentation=False, **collate_kwargs)

        self.data.train_loader = self.data._make_dataloader(train_ds, train_sampler, train_collate)
        self.data.val_loader = self.data._make_dataloader(val_ds, val_sampler, val_collate)

        # Mirror the active_proc_ids attachment from
        # ``data.create_dataloaders`` (lines 996-997). Without it, the
        # trainer's ``_rebuild_val_metric_keys`` sees an empty active
        # list and never re-appends to the pre-existing val_metrics
        # keys → IndexError in ``_log_eval`` at the first val pass.
        self.data.train_loader.active_proc_ids = [
            int(d._proc_id_cached) for d in train_ds.datasets
        ]
        self.data.val_loader.active_proc_ids = [
            int(d._proc_id_cached) for d in val_ds.datasets
        ]

        self.trainer.set_loaders(
            train_loader=self.data.train_loader,
            val_loader=self.data.val_loader,
        )
        LOGGER.info(
            f"[PrefixKVCache] Installed suffix-only loaders "
            f"(train batches={len(self.data.train_loader)}, "
            f"val batches={len(self.data.val_loader)})"
        )
