"""
Model construction and weight-loading for the Qwen3-VL event generator.

This module is the main entry-point for building an ``EventGeneratorQwen3VL``
instance.  The ``get_llm`` function performs the following steps:

1. **Read the pretrained config** from a HuggingFace-style checkpoint
   directory and copy every relevant hyper-parameter into a
   ``ConfigQwen3VL``.
2. **Instantiate the model** (``EventGeneratorQwen3VL``), which wraps the
   Qwen3-VL transformer with custom physics embeddings (momentum, process,
   particle-type) and a Conditional Flow Matching (CFM) head.
3. **Load pretrained weights** shard-by-shard, mapping the original
   ``model.language_model.*`` / ``model.visual.*`` keys to the local model
   structure.  The final layer norm is intentionally *not* loaded because the
   model reuses it for the CFM conditioning projection.
4. **Register special tokens** (``<|event_start|>``)
   and save the resulting model + processor to ``SAVE_DIR`` for later
   resumption or inference.

When ``train_from_scratch=True`` or ``load_llm_weights=False``, steps 1
and 3 are skipped and the model is initialised randomly.
"""

from typing import Tuple

import gc
import json
import os
import shutil
from dataclasses import fields as dataclass_fields
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer
from transformers.utils import is_flash_attn_2_available

from transformers.modeling_utils import load_state_dict
from transformers.utils.__init__ import SAFE_WEIGHTS_INDEX_NAME

from src.models.LLM.Qwen3VL.configuration import ConfigQwen3VL
from src.models.LLM.Qwen3VL.modeling import EventGeneratorQwen3VL
from src.models.base_config import (
    EventGenerationConfig,
    VectorEmbeddingConfig,
    MassAdapterConfig,
    DiagramTokenConfig,
    ParticleAdapterConfig,
)
from src.networks.diagram_encoder import DiagramSet
from src.models.LLM.Qwen2.processing import EventProcessor
from src.utils.logger import LOGGER
from src.utils.misc import is_main_process


@torch.no_grad()
def get_llm(
    LLM_DIR: str,
    SAVE_DIR: str,
    head: torch.nn.Module,
    model_config: ConfigQwen3VL = None,
    attn_implementation: str = "flash_attention_2",
    load_llm_weights: bool = True,
    train_from_scratch: bool = False,
    dtype=torch.float32,
    device="cuda",
    logger=LOGGER,
) -> Tuple[EventGeneratorQwen3VL, EventProcessor]:
    """Construct and optionally load weights for the Qwen3-VL event generator.

    Parameters
    ----------
    LLM_DIR : str
        Path to the pretrained Qwen3-VL checkpoint (HuggingFace layout with
        ``config.json``, ``model*.safetensors``, and a tokenizer).
    SAVE_DIR : str
        Destination directory where the adapted model and processor are
        saved after construction.  **Cleared** if it already exists.
    head : torch.nn.Module
        The CFM head (typically ``AdaLNCFMHead``) that turns transformer
        hidden states into a velocity field for flow matching.
    model_config : ConfigQwen3VL, optional
        Pre-filled config; if ``None`` a fresh one is created.
    attn_implementation : str
        Which attention kernel to use (``"flash_attention_2"`` or
        ``"sdpa"``).
    load_llm_weights : bool
        Whether to load pretrained weights from ``LLM_DIR``.
    train_from_scratch : bool
        If ``True``, skip reading the pretrained config entirely and use
        the (possibly tiny) values already in ``model_config``.
    dtype : torch.dtype
        Model parameter dtype on the target ``device``.
    device : str
        Target device (``"cuda"`` or ``"cpu"``).

    Returns
    -------
    model : EventGeneratorQwen3VL
        The fully initialised model on ``device``.
    processor : EventProcessor
        Tokenizer wrapper that also handles event-specific pre-processing.
    """

    # ``mass_adapter_config`` and ``diagram_token_config`` are construction-time
    # inputs only; we pop them before building the HF config so they never
    # become attributes of ``ConfigQwen3VL``. Otherwise an OmegaConf DictConfig
    # would leak through and break ``save_pretrained`` (HF JSON dump cannot
    # serialize them).
    raw_mass_cfg = None
    raw_diag_cfg = None
    raw_particle_cfg = None
    if model_config is None:
        model_config = ConfigQwen3VL()
    elif not isinstance(model_config, ConfigQwen3VL):
        from omegaconf import OmegaConf, DictConfig
        if isinstance(model_config, DictConfig):
            model_config = OmegaConf.to_container(model_config, resolve=True)
        raw_mass_cfg = model_config.pop("mass_adapter_config", None)
        raw_diag_cfg = model_config.pop("diagram_token_config", None)
        raw_particle_cfg = model_config.pop("particle_adapter_config", None)
        model_config = ConfigQwen3VL(**model_config)

    # Force-initialise CUDA before any HuggingFace calls (see Qwen2 for details).
    if device == "cuda":
        import time as _time
        for _attempt in range(5):
            try:
                torch.zeros(1, device="cuda")
                break
            except Exception:
                _time.sleep(2)

    if not train_from_scratch:
        # ------------------------------------------------------------------
        # Read the pretrained Qwen3-VL config and copy its hyper-parameters
        # into our ConfigQwen3VL.  The VL checkpoint nests the language-model
        # parameters under ``text_config``; a standalone text checkpoint
        # stores them at the top level.
        # ------------------------------------------------------------------
        base_config = AutoConfig.from_pretrained(LLM_DIR)

        # Qwen3-VL has a nested text_config
        if hasattr(base_config, "text_config") and base_config.text_config is not None:
            config_source = base_config.text_config
            is_qwen3_vl = True
            LOGGER.info("Using Qwen3-VL backbone (from VL config).")
        else:
            config_source = base_config
            is_qwen3_vl = False
            LOGGER.info("Using Qwen3-VL text backbone (standalone config).")

        model_config.backbone = "qwen3_vl"

        model_config.vocab_size = config_source.vocab_size
        model_config.hidden_size = config_source.hidden_size
        model_config.intermediate_size = config_source.intermediate_size
        model_config.num_hidden_layers = config_source.num_hidden_layers
        model_config.num_attention_heads = config_source.num_attention_heads
        model_config.num_key_value_heads = config_source.num_key_value_heads
        model_config.head_dim = getattr(config_source, "head_dim", config_source.hidden_size // config_source.num_attention_heads)
        model_config.hidden_act = config_source.hidden_act
        model_config.max_position_embeddings = config_source.max_position_embeddings
        model_config.initializer_range = config_source.initializer_range
        model_config.rms_norm_eps = config_source.rms_norm_eps
        model_config.use_cache = config_source.use_cache
        model_config.tie_word_embeddings = getattr(config_source, "tie_word_embeddings", False)
        model_config.attention_bias = getattr(config_source, "attention_bias", False)

        model_config.rope_parameters = getattr(config_source, "rope_parameters", None)
        model_config.rope_theta = getattr(config_source, "rope_theta", 10000.0)
        model_config.rope_scaling = getattr(config_source, "rope_scaling", None)
        if hasattr(model_config, "standardize_rope_params"):
            model_config.standardize_rope_params()
        if hasattr(model_config, "validate_rope"):
            model_config.validate_rope()

        model_config.pad_token_id = config_source.pad_token_id
        model_config.bos_token_id = getattr(config_source, "bos_token_id", None)
        model_config.eos_token_id = getattr(config_source, "eos_token_id", None)

        # Image/video token IDs (from top-level VL config)
        model_config.image_token_id = getattr(
            base_config, "image_token_id", getattr(model_config, "image_token_id", None)
        )
        model_config.video_token_id = getattr(
            base_config, "video_token_id", getattr(model_config, "video_token_id", None)
        )

        # Vision config (needed for the vision encoder)
        if is_qwen3_vl:
            vision_config = getattr(base_config, "vision_config", None)
            model_config.vision_config = vision_config

        if attn_implementation == "flash_attention_2" and not is_flash_attn_2_available():
            # See Qwen2/construct_model.py for the detailed rationale: this
            # probe is ``@lru_cache()``-d and can cache a cold-CUDA false
            # negative on SLURM-stacked jobs. Clear and retry once, then
            # fall back to a direct ``flash_attn`` import check.
            import torch as _torch
            from transformers.utils import import_utils as _iu
            try:
                _iu.is_flash_attn_2_available.cache_clear()
            except Exception:
                pass
            if _torch.cuda.is_available():
                try:
                    _torch.cuda.init()
                except Exception:
                    pass
            if not _iu.is_flash_attn_2_available():
                try:
                    import flash_attn  # noqa: F401
                    LOGGER.warning(
                        "is_flash_attn_2_available() returned False but "
                        "flash_attn imports cleanly; proceeding anyway. "
                        "This is usually a cold-CUDA probe false negative "
                        "when two jobs initialise on the same node."
                    )
                except Exception as exc:
                    raise RuntimeError(
                        "Config requests flash_attention_2 but flash_attn "
                        f"could not be imported: {exc}. Install flash-attn "
                        "or set attn_implementation to 'sdpa'."
                    )
        model_config._attn_implementation = attn_implementation
        LOGGER.info(f"Model attention implementation: {model_config._attn_implementation}")

    # Wipe and recreate the save directory so that we always start fresh.
    if is_main_process():
        # Fresh runs may not have created the directory yet, and DDP ranks can
        # race on the shared save path. Treat missing-directory cleanup as normal.
        try:
            shutil.rmtree(SAVE_DIR)
        except FileNotFoundError:
            pass
        Path(SAVE_DIR).mkdir(parents=True, exist_ok=True)

    if model_config.name_or_path is None or model_config.name_or_path == "":
        model_config.name_or_path = SAVE_DIR

    # ------------------------------------------------------------------
    # Tokenizer setup: load the pretrained tokenizer and register the one
    # custom special token used by the event-generation prompt template.
    #   - <|event_start|>  : marks the transition from text to event data
    # ------------------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(LLM_DIR)

    tokenizer.add_special_tokens(
        {
            "additional_special_tokens": [
                "<|event_start|>"
            ]
        }
    )
    model_config.add_special_token("event_start", tokenizer.convert_tokens_to_ids("<|event_start|>"))

    # Per-diagram mode needs a <|diagram|> special token in the prompt
    # template (mirrors Qwen2/construct_model.py — see comment there).
    if raw_diag_cfg is not None and bool(raw_diag_cfg.get("enabled", False)):
        _mode = str(raw_diag_cfg.get("mode", "pooled"))
        if _mode not in ("pooled", "per_diagram", "pooled_external"):
            raise ValueError(
                f"diagram_token.mode={_mode!r} not recognised. "
                f"Valid modes: ['pooled', 'per_diagram', 'pooled_external']."
            )
        if _mode == "per_diagram":
            tokenizer.add_special_tokens(
                {"additional_special_tokens": ["<|diagram|>"]}
            )
            model_config.add_special_token(
                "diagram", tokenizer.convert_tokens_to_ids("<|diagram|>")
            )

    _special_token_names = [tok["name"] for tok in model_config.special_token]
    _number_token = len(_special_token_names)
    _number_unique_token = len(set(_special_token_names))
    assert (
        _number_token == _number_unique_token
    ), f"Some special token appear multiple times in the model_config instead of once: special_tokens={_special_token_names}."

    # During training KV-caching is not needed and wastes memory.
    model_config.use_cache = False

    # Build the EventGenerationConfig that tells the model how many physics
    # processes / particle types exist and which coordinate representation to
    # use.  These attributes are attached to model_config earlier by the
    # training harness (``init_model``).
    if model_config.exp_config is None:
        vec_cfg = VectorEmbeddingConfig(
            num_processes=getattr(model_config, "num_process_tokens", 0),
            num_particles=getattr(model_config, "num_type_tokens", 0),
        )
        # Mass adapter config was extracted from the incoming kwargs above
        # (``raw_mass_cfg``) — promote it to a dataclass if present.
        if raw_mass_cfg is None:
            mass_cfg = MassAdapterConfig()
        else:
            accepted = {f.name for f in dataclass_fields(MassAdapterConfig)}
            unknown = set(raw_mass_cfg) - accepted
            if unknown:
                raise ValueError(
                    f"mass_adapter contains unknown keys {sorted(unknown)}. "
                    f"Accepted keys: {sorted(accepted)}."
                )
            mass_cfg = MassAdapterConfig(
                enabled=bool(raw_mass_cfg.get("enabled", False)),
                mlp_bottleneck_dim=int(raw_mass_cfg.get("mlp_bottleneck_dim", 128)),
                mass_reference=float(raw_mass_cfg.get("mass_reference", 100.0)),
                replace_process_embedding=bool(raw_mass_cfg.get("replace_process_embedding", True)),
            )
        # Diagram-token config: same pattern as mass_adapter_config.
        if raw_diag_cfg is None:
            diag_cfg = DiagramTokenConfig()
        else:
            accepted_diag = {f.name for f in dataclass_fields(DiagramTokenConfig)}
            unknown_diag = set(raw_diag_cfg) - accepted_diag
            if unknown_diag:
                raise ValueError(
                    f"diagram_token contains unknown keys {sorted(unknown_diag)}. "
                    f"Accepted keys: {sorted(accepted_diag)}."
                )
            diag_cfg = DiagramTokenConfig(
                enabled=bool(raw_diag_cfg.get("enabled", False)),
                diagram_paths=raw_diag_cfg.get("diagram_paths", None),
                diagrams_path=raw_diag_cfg.get("diagrams_path", None),
                mode=str(raw_diag_cfg.get("mode", "pooled")),
                num_layers=int(raw_diag_cfg.get("num_layers", 3)),
                num_heads=int(raw_diag_cfg.get("num_heads", 4)),
                laplacian_pe_dim=int(raw_diag_cfg.get("laplacian_pe_dim", 8)),
                dropout=float(raw_diag_cfg.get("dropout", 0.0)),
                edge_feature_mode=str(raw_diag_cfg.get("edge_feature_mode", "bias")),
                compute_dtype=str(raw_diag_cfg.get("compute_dtype", "backbone")),
                replace_process_embedding=bool(
                    raw_diag_cfg.get("replace_process_embedding", True)
                ),
            )
            if diag_cfg.mode not in ("pooled", "per_diagram", "pooled_external"):
                raise ValueError(
                    f"diagram_token.mode={diag_cfg.mode!r} not recognised. "
                    f"Valid modes: ['pooled', 'per_diagram', 'pooled_external']."
                )
            if diag_cfg.edge_feature_mode not in ("bias", "bias_kv"):
                raise ValueError(
                    f"diagram_token.edge_feature_mode={diag_cfg.edge_feature_mode!r} "
                    f"not recognised. Valid: ['bias', 'bias_kv']."
                )
            if diag_cfg.compute_dtype not in ("backbone", "float32"):
                raise ValueError(
                    f"diagram_token.compute_dtype={diag_cfg.compute_dtype!r} "
                    f"not recognised. Valid: ['backbone', 'float32']."
                )
            if diag_cfg.edge_feature_mode != "bias" and diag_cfg.mode == "pooled_external":
                raise ValueError(
                    "diagram_token.edge_feature_mode="
                    f"{diag_cfg.edge_feature_mode!r} has no effect with "
                    "mode='pooled_external' (that mode bypasses the GNN and has "
                    "no attention over graph nodes). Set edge_feature_mode='bias' "
                    "or choose mode='pooled'/'per_diagram'."
                )
        # Particle adapter (amplitude experiment): as in Qwen2/construct_model.py.
        if raw_particle_cfg is None:
            particle_cfg = ParticleAdapterConfig()
        else:
            accepted_particle = {f.name for f in dataclass_fields(ParticleAdapterConfig)}
            unknown_particle = set(raw_particle_cfg) - accepted_particle
            if unknown_particle:
                raise ValueError(
                    f"particle_adapter contains unknown keys {sorted(unknown_particle)}. "
                    f"Accepted keys: {sorted(accepted_particle)}."
                )
            particle_cfg = ParticleAdapterConfig(**raw_particle_cfg)
        model_config.exp_config = EventGenerationConfig(
            vector_embedding_config=vec_cfg,
            mass_adapter_config=mass_cfg,
            diagram_token_config=diag_cfg,
            particle_adapter_config=particle_cfg,
            special_token=model_config.special_token,
            from_scratch=getattr(model_config, "from_scratch", False),
            use_usr_prompt=getattr(model_config, "use_usr_prompt", False),
            angles_to_trigonometry=getattr(model_config, "angles_to_trigonometry", False),
            coordinates_num_angles=getattr(model_config, "coordinates_num_angles", 0),
            momentum_extra_features=getattr(model_config, "momentum_extra_features", 0),
            alpha_s_token=getattr(model_config, "alpha_s_token", False),
            # amplitude.type_vectors (type vectors for text encodings): set by the amplitude experiment
            type_vectors=getattr(model_config, "type_vectors", False),
            # amplitude.onehot_type_vectors (one-hot without type vectors): set by the amplitude experiment
            onehot_type_vectors=getattr(model_config, "onehot_type_vectors", True),
            # amplitude.onehot_process_vector (species only): set by the amplitude experiment
            onehot_process_vector=getattr(model_config, "onehot_process_vector", True),
        )

        # Load the Feynman-diagram set when the encoder is enabled. Mirrors
        # Qwen2/construct_model.py: per-process discovery preferred,
        # legacy single-aggregate as fallback.
        if diag_cfg.enabled:
            if diag_cfg.diagram_paths:
                paths_dict = {int(k): v for k, v in dict(diag_cfg.diagram_paths).items()}
                model_config.exp_config.diagram_token_diagrams = (
                    DiagramSet.from_per_process_files(
                        file_paths=paths_dict,
                        num_processes=vec_cfg.num_processes,
                        laplacian_pe_dim=diag_cfg.laplacian_pe_dim,
                    )
                )
            elif diag_cfg.diagrams_path:
                model_config.exp_config.diagram_token_diagrams = DiagramSet.from_json(
                    path=diag_cfg.diagrams_path,
                    num_processes=vec_cfg.num_processes,
                    laplacian_pe_dim=diag_cfg.laplacian_pe_dim,
                )
            else:
                raise ValueError(
                    "diagram_token.enabled=True but neither diagram_paths "
                    "(per-process discovery, set by experiment init_data) "
                    "nor diagrams_path (legacy single aggregate) is "
                    "populated. Make sure data/parton/generate_diagram_jsons.py "
                    "has been run so processes/<folder>/diagrams.json exists."
                )

    # ------------------------------------------------------------------
    # Instantiate the event-generator model.  This creates:
    #   - The Qwen3-VL transformer backbone (language_model + optional visual)
    #   - Custom embedding layers for momenta, process ID, particle type
    #   - A linear projection (cond_proj) from hidden states to CFM cond dim
    #   - The CFM head that predicts the velocity field v(x_t, t | cond)
    # ------------------------------------------------------------------
    model = EventGeneratorQwen3VL(model_config, head=head)

    if model_config.tie_word_embeddings:
        model.tie_weights()

    if not train_from_scratch and load_llm_weights:
        # ---------------------------------------------------------------
        # Load pretrained weights shard-by-shard from the safetensors
        # checkpoint.  The key mapping strips the leading "model." prefix
        # that Qwen3-VL uses, converting e.g.
        #   "model.language_model.layers.0.self_attn.q_proj.weight"
        # to
        #   "language_model.layers.0.self_attn.q_proj.weight"
        #
        # The final LayerNorm ("language_model.norm.weight") is excluded
        # because the event generator re-initialises it as part of the
        # conditioning projection path to the CFM head.
        # ---------------------------------------------------------------
        model_state_dict = model.state_dict()
        available_keys = list(model_state_dict.keys())
        num_comp_modules = 0

        archive_file = os.path.join(LLM_DIR, SAFE_WEIGHTS_INDEX_NAME)
        if os.path.isfile(archive_file):
            with open(archive_file, "r") as f:
                index = json.loads(f.read())
            shard_filenames = sorted(set(index["weight_map"].values()))
            shard_filenames = [os.path.join(LLM_DIR, f) for f in shard_filenames]
        else:
            shard_filenames = [f"{LLM_DIR}/model.safetensors"]

        for shard_file in shard_filenames:
            state_dict = load_state_dict(shard_file)

            def mod_key(k):
                # VL checkpoint keys: model.language_model.* -> language_model.*
                #                     model.visual.* -> visual.*
                # Strip the top-level "model." prefix
                k = k.replace("model.", "", 1)
                return k

            state_dict_to_load = {
                mod_key(k): v
                for k, v in state_dict.items()
                if mod_key(k) in model_state_dict
            }
            state_dict_not_to_load = [
                k for k in state_dict if mod_key(k) not in model_state_dict
            ]

            # Don't load the final norm weight — we use it for the head projection
            if "language_model.norm.weight" in state_dict_to_load:
                state_dict_to_load.pop("language_model.norm.weight")

            unexpected_keys = set(state_dict_to_load) - set(available_keys)
            assert (
                len(unexpected_keys) == 0
            ), f"There are some loaded layers that do not exist for the model: {unexpected_keys}"

            num_comp_modules += len(state_dict_to_load)

            if logger is not None:
                if len(state_dict_not_to_load) > 0:
                    logger.info(
                        "WARNING: Some layers of the state dict were not loaded.\n"
                        + "\n".join(state_dict_not_to_load)
                    )
                else:
                    logger.info("All LLM weights were loaded")

            model.load_state_dict(state_dict_to_load, strict=False)

            del state_dict, state_dict_to_load, state_dict_not_to_load

            if device == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

        assert num_comp_modules > 0, "No weights have been loaded"
        if logger is not None:
            logger.info(f"{num_comp_modules} pretrained LLM weights have been loaded.")
    else:
        if logger is not None:
            logger.info("The LLM has been initialized randomly")

    # ------------------------------------------------------------------
    # Save the model and processor to SAVE_DIR so that later stages
    # (training loop, inference) can reload them with from_pretrained().
    # ------------------------------------------------------------------
    processor = EventProcessor(tokenizer)
    if is_main_process():
        processor.save_pretrained(save_directory=SAVE_DIR)
    model = model.to(device=device, dtype=dtype)
    if is_main_process():
        model.save_pretrained(save_directory=SAVE_DIR, safe_serialization=False)

    if logger is not None and is_main_process():
        logger.info(f"The model has been saved in {SAVE_DIR}")

    # Patch the saved config.json with auto_map entries so that
    # AutoConfig / AutoModelForCausalLM can locate our custom classes
    # when reloading from SAVE_DIR.
    if is_main_process():
        config_file = f"{SAVE_DIR}/config.json"
        with open(config_file, "r") as f:
            config_data = json.loads(f.read())

        config_data["auto_map"] = {
            "AutoConfig": f"configuration.{ConfigQwen3VL.__name__}",
            "AutoModelForCausalLM": f"modeling.{EventGeneratorQwen3VL.__name__}",
        }
        with open(config_file, "w") as f:
            f.write(json.dumps(config_data, indent=2))

        # Similarly patch the processor config for AutoProcessor discovery.
        config_file = f"{SAVE_DIR}/processor_config.json"
        if os.path.exists(config_file):
            with open(config_file, "r") as f:
                config_data = json.loads(f.read())
        else:
            config_data = {}
        config_data["auto_map"] = {"AutoProcessor": f"processing.{EventProcessor.__name__}"}
        with open(config_file, "w") as f:
            f.write(json.dumps(config_data, indent=2))

    return model, processor
