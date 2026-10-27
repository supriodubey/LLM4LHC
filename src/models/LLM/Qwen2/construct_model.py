"""
Model construction and pretrained weight loading for the Qwen2 event generator.

This module provides get_llm(), the main entry point for assembling a complete
EventGeneratorQwen2 model.  It performs the following steps:

  1. Reads the pretrained Qwen2 config from disk (or uses a scratch config)
     and merges it into a ConfigQwen2 that also carries physics-specific settings.
  2. Creates the tokenizer with custom special tokens (
     <|event_start|>) used to delimit prompt and event regions.
  3. Instantiates the EventGeneratorQwen2 model with the given CFM head.
  4. Loads pretrained transformer weights shard-by-shard from safetensors files,
     skipping layers that do not exist in the custom model (e.g. the original
     LM head is not loaded because the model uses a CFM head instead).
  5. Saves the assembled model and processor to SAVE_DIR with the correct
     auto_map entries so that AutoModelForCausalLM.from_pretrained() can
     reload the custom classes directly.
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

from src.models.LLM.Qwen2.configuration import ConfigQwen2
from src.models.LLM.Qwen2.modeling import EventGeneratorQwen2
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
    model_config: ConfigQwen2 = None,
    attn_implementation: str = "flash_attention_2",
    load_llm_weights: bool = True,
    train_from_scratch: bool = False,
    dtype=torch.float32,
    device="cuda",
    logger=LOGGER,
) -> Tuple[EventGeneratorQwen2, EventProcessor]:
    """Construct an EventGeneratorQwen2 with a CFM head, optionally loading pretrained weights.

    Args:
        LLM_DIR:  Path to the pretrained Qwen2 checkpoint (config, tokenizer, weights).
        SAVE_DIR: Directory where the assembled model + processor will be saved.
        head:     The Conditional Flow Matching (CFM) head that replaces the
                  standard language-model head.  Receives hidden-state
                  conditioning from the transformer and predicts velocity fields
                  for particle momenta.
        model_config:        ConfigQwen2 (or dict) with physics-specific settings.
        attn_implementation: Which attention kernel to use (flash_attention_2 / sdpa).
        load_llm_weights:    If True, load pretrained Qwen2 transformer weights.
        train_from_scratch:  If True, skip loading any pretrained config/weights.
        dtype:   Parameter dtype for the saved model.
        device:  Target device for the saved model.

    Returns:
        (model, processor) tuple ready for training or inference.
    """

    # ``mass_adapter_config`` and ``diagram_token_config`` are construction-time
    # inputs only; we pop them before building the HF config so they never
    # become attributes of ``ConfigQwen2``. Otherwise an OmegaConf DictConfig
    # would leak through and break ``save_pretrained`` (HF JSON dump cannot
    # serialize them).
    raw_mass_cfg = None
    raw_diag_cfg = None
    raw_particle_cfg = None
    if model_config is None:
        model_config = ConfigQwen2()
    elif not isinstance(model_config, ConfigQwen2):
        from omegaconf import OmegaConf, DictConfig
        if isinstance(model_config, DictConfig):
            model_config = OmegaConf.to_container(model_config, resolve=True)
        raw_mass_cfg = model_config.pop("mass_adapter_config", None)
        raw_diag_cfg = model_config.pop("diagram_token_config", None)
        raw_particle_cfg = model_config.pop("particle_adapter_config", None)
        model_config = ConfigQwen2(**model_config)


    if not train_from_scratch:
        # --- Copy architecture hyperparameters from the pretrained Qwen2 checkpoint ---
        # This ensures our custom model has the exact same transformer body
        # (hidden_size, num_layers, RoPE, sliding window, etc.) as the original.
        base_config = AutoConfig.from_pretrained(LLM_DIR)
        LOGGER.info(f"Using Qwen2 backbone.")

        config_source = base_config

        backbone_label = "qwen2"
        model_config.backbone = backbone_label

        qwen_config = config_source
        model_config.vocab_size = qwen_config.vocab_size
        model_config.hidden_size = qwen_config.hidden_size
        model_config.intermediate_size = qwen_config.intermediate_size
        model_config.num_hidden_layers = qwen_config.num_hidden_layers
        model_config.num_attention_heads = qwen_config.num_attention_heads
        model_config.num_key_value_heads = qwen_config.num_key_value_heads
        model_config.hidden_act = qwen_config.hidden_act
        model_config.max_position_embeddings = qwen_config.max_position_embeddings
        model_config.initializer_range = qwen_config.initializer_range
        model_config.rms_norm_eps = qwen_config.rms_norm_eps
        model_config.use_cache = qwen_config.use_cache
        model_config.tie_word_embeddings = qwen_config.tie_word_embeddings

        model_config.rope_theta = getattr(qwen_config, "rope_theta", 10000.0)
        model_config.rope_scaling = getattr(qwen_config, "rope_scaling", None)
        model_config.rope_parameters = getattr(qwen_config, "rope_parameters", None)
        model_config.standardize_rope_params()
        model_config.validate_rope()

        model_config.use_sliding_window = qwen_config.use_sliding_window
        model_config.sliding_window = qwen_config.sliding_window
        model_config.max_window_layers = qwen_config.max_window_layers
        model_config.pad_token_id = qwen_config.pad_token_id
        model_config.bos_token_id = qwen_config.bos_token_id
        model_config.eos_token_id = qwen_config.eos_token_id
        model_config.layer_types = getattr(qwen_config, "layer_types", None)
        if attn_implementation == "flash_attention_2" and not is_flash_attn_2_available():
            # ``is_flash_attn_2_available`` is ``@lru_cache()``-decorated in
            # ``transformers.utils.import_utils``. On SLURM-stacked jobs the
            # first call can race against the CUDA driver's per-process
            # device-mapping setup and return a false negative — which then
            # sticks for the rest of the process thanks to the cache. Clear
            # the cache, force CUDA to initialise, and retry once. If the
            # second probe still says False, fall back to a direct
            # ``flash_attn`` import before giving up.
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

    if is_main_process():
        # Fresh runs may not have created the directory yet, and DDP ranks can
        # race on the shared save path. Treat missing-directory cleanup as normal.
        try:
            shutil.rmtree(SAVE_DIR)
        except FileNotFoundError:
            pass
        Path(SAVE_DIR).mkdir(parents=True, exist_ok=True)

    if model_config.name_or_path == None or model_config.name_or_path == "":
        model_config.name_or_path = SAVE_DIR

    # --- Tokenizer setup: add physics-specific special tokens ---
    # <|event_start|>:  marks the boundary between text prompt and particle data;
    #                   the hidden state at this position conditions the first
    #                   CFM prediction.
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
    # template (one slot per Feynman diagram per process); register it
    # before exp_config so its TokenEmbd is created in the same pass as
    # <|event_start|>'s. Pooled mode injects at the existing proc_pos
    # slot and does not need the extra token.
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

    # Disable KV caching during construction (it is re-enabled at inference time).
    model_config.use_cache = False

    # Build exp_config from attributes set by init_model.
    # This bundles all physics-generation options (coordinate system, number of
    # process/particle types, special tokens) into a single object carried by the model.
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
        # Particle adapter (amplitude experiment): same pattern as mass_adapter_config.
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

        # Load the Feynman-diagram set when the encoder is enabled. Prefer
        # per-process files (image-style discovery, populated by the
        # experiment's init_data) over the legacy single-aggregate path.
        if diag_cfg.enabled:
            if diag_cfg.diagram_paths:
                # OmegaConf may give us a dict with str keys (proc_id) — normalise.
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

    # Instantiate the model: Qwen2 transformer body + MomentumEmbedding + CFM head.
    model = EventGeneratorQwen2(model_config, head=head)

    # Honor the backbone config's tie_word_embeddings flag (HF default behavior).
    if model_config.tie_word_embeddings:
        model.tie_weights()

    if not train_from_scratch and load_llm_weights:
        # --- Load pretrained Qwen2 transformer weights (shard by shard) ---
        # Only layers that exist in our custom model are loaded.  The original
        # LM head (lm_head) and final norm (norm.weight) are deliberately
        # skipped because our model replaces them with the CFM head and its
        # own final norm applied after position-based hidden-state extraction.
        def _to_be_loaded(name: str, model_state_dict) -> bool:
            """Check if a pretrained weight name maps to a parameter in our model."""
            if name.replace("model.", "", 1) in model_state_dict:
                return True
            else:
                return False

        model_state_dict = model.state_dict()
        available_keys = list(model_state_dict.keys())
        num_comp_modules = 0

        # Resolve weight shard files.  Large models are split into multiple
        # safetensors shards listed in an index file; small models have a single file.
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
                """Remap pretrained key names to match our model's state_dict namespace."""
                k = k.replace("model.", "")
                return k.replace("language_", "language_model.")

            state_dict_to_load = {
                mod_key(k): v
                for k, v in state_dict.items()
                if _to_be_loaded(k, model_state_dict)
            }
            state_dict_not_to_load = [
                k for k in state_dict if not _to_be_loaded(k, model_state_dict)
            ]

            # Remove the pretrained final LayerNorm weight — our model learns its
            # own norm.weight that is applied to the extracted prediction positions,
            # so loading the original would overwrite the freshly-initialized one.
            _del_norm = False
            for _p in state_dict_to_load:
                if _p == "norm.weight":
                    _del_norm = True
            if _del_norm:
                state_dict_to_load.pop("norm.weight")

            unexpected_keys = set(state_dict_to_load) - set(available_keys)
            assert (
                len(unexpected_keys) == 0
            ), f"There are some loaded layers that do not exist for the model: {unexpected_keys}"

            num_comp_modules += len(state_dict_to_load)

            if logger != None:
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
        if logger != None:
            logger.info(f"{num_comp_modules} pretrained LLM weights have been loaded.")
    else:
        if logger != None:
            logger.info("The LLM has been initialized randomly")

    # --- Save the assembled model and processor ---
    # The processor wraps the tokenizer with physics-event-aware encoding logic.
    processor = EventProcessor(tokenizer)
    if is_main_process():
        processor.save_pretrained(save_directory=SAVE_DIR)
    model = model.to(device=device, dtype=dtype)
    if is_main_process():
        model.save_pretrained(save_directory=SAVE_DIR, safe_serialization=False)

    if logger != None and is_main_process():
        logger.info(f"The model has been saved in {SAVE_DIR}")

    # --- Patch config.json and processor_config.json with auto_map entries ---
    # This allows HuggingFace's Auto* classes to locate our custom
    # ConfigQwen2, EventGeneratorQwen2, and EventProcessor when loading
    # from SAVE_DIR with AutoModelForCausalLM.from_pretrained().
    if is_main_process():
        config_file = f"{SAVE_DIR}/config.json"
        f = open(config_file, "r")
        config_data = json.loads(f.read())
        f.close()

        config_data["auto_map"] = {
            "AutoConfig": f"configuration.{ConfigQwen2.__name__}",
            "AutoModelForCausalLM": f"modeling.{EventGeneratorQwen2.__name__}",
        }
        f = open(config_file, "w")
        f.write(json.dumps(config_data, indent=2))
        f.close()

        config_file = f"{SAVE_DIR}/processor_config.json"
        if os.path.exists(config_file):
            f = open(config_file, "r")
            config_data = json.loads(f.read())
            f.close()
        else:
            config_data = {}
        config_data["auto_map"] = {"AutoProcessor": f"processing.{EventProcessor.__name__}"}
        f = open(config_file, "w")
        f.write(json.dumps(config_data, indent=2))
        f.close()

    return model, processor
