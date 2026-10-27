"""
Core model definition for the Qwen2-based particle event generator.

EventGeneratorQwen2 extends the HuggingFace Qwen2Model (transformer body only,
no language-model head) and wires in:

  - MomentumEmbedding:  a hybrid embedding layer that uses the pretrained word
    embedding table for text tokens and a learned linear projection for
    continuous 4-momentum vectors.  Negative input_ids flag momentum slots.
  - OneHotVectorEmbedding (x2): learnable additive embeddings that inject
    categorical information about the physics process (e.g. gg->ttbar) and
    particle type (e.g. top, W, b) at the appropriate sequence positions.
  - Learnable special-token embeddings: replace the pretrained embeddings for
    <|event_start|> with freshly-initialised, trainable
    vectors so the model can learn their meaning in the physics context.
  - AdaLNCFMHead: a Conditional Flow Matching head conditioned on the
    transformer's hidden state.  It learns a velocity field v(x_t, t | cond)
    and is trained with a flow-matching loss to generate particle momenta.

The forward pass:
  1. Builds a mixed embedding sequence (text + momenta + process/type tags).
  2. Runs the Qwen2 transformer layers with RoPE and (optionally) sliding-
     window / FlashAttention.
  3. Extracts hidden states at "prediction positions" (the token just before
     each momentum slot) and projects them to the CFM conditioning dimension.
  4. Passes the conditioning, noisy sample x_t, and time t to the CFM head
     to compute the flow-matching loss (training) or to sample new momenta
     via an ODE solver (inference).

Autoregressive generation (sample method):
  Particles are generated one at a time.  A KV cache stores the transformer
  state from the text prefix and all previously generated particles, so each
  new particle only requires a single forward step through the transformer.
"""

import inspect
from typing import Optional

import torch
from torch import nn

from transformers.cache_utils import DynamicCache

from transformers.generation.utils import GenerationMixin

from transformers.cache_utils import Cache

from src.utils.logger import LOGGER

try:
    from flash_attn import flash_attn_func
    _flash_supports_window_size = "window_size" in list(inspect.signature(flash_attn_func).parameters)
    LOGGER.info(f"FlashAttention successfully imported. Window size support: {_flash_supports_window_size}")
except ImportError:
    LOGGER.info("FlashAttention not installed.")

from src.models.base_config import EventGenerationConfig
from src.models.LLM.Qwen2.configuration import ConfigQwen2
from src.networks.base_modules.token_embd import TokenEmbd
from src.models.LLM.embedding import AlphaSTokenEmbedding, MomentumEmbedding, OneHotVectorEmbedding
from src.models.LLM.mass_adapter import MassAdapter
from src.models.LLM.particle_adapter import ParticleAdapter
from src.networks.diagram_encoder import DiagramEncoder
from src.networks.adacfm import AdaLNCFMHead
from src.networks.amplitude_head import AmplitudeHead
from src.networks.multi_noise_cfm import multi_noise_cfm_loss
from transformers import Qwen2Model

from src.models.LLM.utils.packed_flash_attention import (
    register_custom_flash_attention,
    register_packed_flash_attention,
)
class EventGeneratorQwen2(Qwen2Model, GenerationMixin):
    """Qwen2 transformer + Conditional Flow Matching head for particle event generation.

    Inherits the full Qwen2 transformer body (embeddings, decoder layers, rotary
    embeddings) from HuggingFace's Qwen2Model and adds physics-specific
    components on top.  GenerationMixin is mixed in for compatibility with
    HuggingFace generation utilities, but actual sampling uses the custom
    sample() method with ODE-based CFM generation.
    """

    config_class = ConfigQwen2

    # Replacement-modules presets. Resolved by
    # ``src.networks.replacement.resolve_replacement_target_modules``.
    # Norm leaves are the per-decoder-layer RMSNorms; the post-backbone
    # ``self.norm`` is intentionally excluded because it lives in the
    # downstream allowlist (see ``_downstream_modules``).
    REPLACEMENT_TARGET_PRESETS: dict[str, tuple[str, ...]] = {
        "linear_only": (
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ),
        "norm_only": ("input_layernorm", "post_attention_layernorm"),
        "all": (
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
            "input_layernorm", "post_attention_layernorm",
        ),
        "none": (),
    }

    # Qwen2 has no per-head norm leaves (q_norm / k_norm are Qwen3-only).
    # Declared explicitly for symmetry with Qwen3VL — read by
    # ``apply_replacement`` to pick the wrapper's routing kind.
    REPLACEMENT_PER_HEAD_LEAVES: tuple[str, ...] = ()

    def __init__(self, config: ConfigQwen2, head, **kwargs):
        # Initialize the Qwen2 transformer body (embed_tokens, layers, norm, rotary_emb)
        super().__init__(config)

        self.exp_config: EventGenerationConfig = config.exp_config

        self.vocab_size = config.vocab_size

        # --- Embedding layers ---
        # MomentumEmbedding: learned linear projection from 4-momenta into
        # hidden space. Text-token embeddings are computed separately via
        # self.embed_tokens (the backbone's pretrained table) and passed to
        # momentum_embedding which overwrites the momentum slot positions.
        # This separation lets replacement phases freeze embed_tokens independently
        # of the (trainable) momentum projection.
        self.momentum_embedding: MomentumEmbedding = MomentumEmbedding(config, self.exp_config, **kwargs)

        # Process embedding: injects a learnable vector identifying the physics
        # process (e.g. gg->ttbar vs qq->ZZ) by adding it at designated positions.
        self.process_embedding: OneHotVectorEmbedding = OneHotVectorEmbedding(
            num_classes=self.exp_config.vector_embedding_config.num_processes,
            hidden_size=config.hidden_size
        )
        # Type embedding: injects a learnable vector identifying the particle type
        # (e.g. top quark, W boson, b quark) at each momentum token position.
        self.type_embedding: OneHotVectorEmbedding = OneHotVectorEmbedding(
            num_classes=self.exp_config.vector_embedding_config.num_particles,
            hidden_size=config.hidden_size
        )

        # Mass adapter: optional continuous-scalar conditioning (e.g. mz).
        # Injected additively at the same positions as process_embedding;
        # replaces the categorical one-hot when ``replace_process_embedding``.
        mass_cfg = getattr(self.exp_config, "mass_adapter_config", None)
        if mass_cfg is not None and getattr(mass_cfg, "enabled", False):
            if self.exp_config.vector_embedding_config.add_process_token_to_momentum_token:
                raise ValueError(
                    "mass_adapter.enabled is incompatible with "
                    "vector_embedding_config.add_process_token_to_momentum_token=True "
                    "(per-particle sampling steps would need a mass_values tensor "
                    "that is not currently plumbed through). Set one to False."
                )
            self.mass_adapter: MassAdapter | None = MassAdapter(
                hidden_size=config.hidden_size,
                mlp_bottleneck_dim=mass_cfg.mlp_bottleneck_dim,
                mass_reference=mass_cfg.mass_reference,
            )
            self._mass_adapter_replaces_process = bool(mass_cfg.replace_process_embedding)
        else:
            self.mass_adapter = None
            self._mass_adapter_replaces_process = False

        # Particle adapter (amplitude experiment): quantum numbers per momentum
        # slot. Built before post_init so its layers get the HF init.
        pa_cfg = getattr(self.exp_config, "particle_adapter_config", None)
        if pa_cfg is not None and pa_cfg.enabled:
            self.particle_adapter: ParticleAdapter | None = ParticleAdapter(
                hidden_size=config.hidden_size,
                num_particles=self.exp_config.vector_embedding_config.num_particles,
                mlp_bottleneck_dim=pa_cfg.mlp_bottleneck_dim,
                log_alpha_s=pa_cfg.log_alpha_s,
                gated=pa_cfg.gated,
            )
        else:
            self.particle_adapter = None

        # Diagram-token encoder: optional per-process Feynman-diagram conditioning.
        # Injects an additive vector at the same proc_pos_* slot as
        # process_embedding (co-located via index_put(accumulate=True)).
        diag_cfg = getattr(self.exp_config, "diagram_token_config", None)
        if diag_cfg is not None and getattr(diag_cfg, "enabled", False):
            diagrams = getattr(self.exp_config, "diagram_token_diagrams", None)
            if diagrams is None:
                raise ValueError(
                    "diagram_token_config.enabled=True but no DiagramSet was "
                    "attached to exp_config.diagram_token_diagrams. The "
                    "experiment must load the DiagramSet (from "
                    "diagram_token_config.diagrams_path) before constructing "
                    "the model."
                )
            self.diagram_encoder: DiagramEncoder | None = DiagramEncoder(
                diagrams=diagrams,
                hidden_size=config.hidden_size,
                num_layers=diag_cfg.num_layers,
                num_heads=diag_cfg.num_heads,
                dropout=diag_cfg.dropout,
                mode=diag_cfg.mode,
                edge_feature_mode=diag_cfg.edge_feature_mode,
            )
            self._diagram_replaces_process = bool(diag_cfg.replace_process_embedding)
            self._diagram_encoder_compute_dtype = diag_cfg.compute_dtype
        else:
            self.diagram_encoder = None
            self._diagram_replaces_process = False
            self._diagram_encoder_compute_dtype = "backbone"

        # --- CFM head ---
        # The AdaLN CFM head replaces the standard language-model logits head.
        # cond_proj projects the transformer hidden state down to the CFM
        # conditioning dimension before passing it to the head.
        self.head: AdaLNCFMHead = head
        self.cond_proj = nn.Linear(config.hidden_size, self.head.cond_dim)
        # Amplitude experiment: the head regresses log|M|^2 per event from the
        # momentum slots (see _amplitude_forward) instead of CFM per particle.
        self._amplitude_head: bool = isinstance(head, AmplitudeHead)
        if self.particle_adapter is not None and not self._amplitude_head:
            raise ValueError("particle_adapter is part of the amplitude experiment (AmplitudeHead); "
                             "its slot flags come from the amplitude collate")

        # --- Learnable special-token embeddings ---
        # Instead of using the pretrained embedding for special tokens like
        # <|event_start|>, we create fresh learnable vectors.
        # During forward(), these replace the pretrained embeddings at the
        # corresponding positions via index_put.
        self.special_token_embds = nn.ModuleDict({
            tok["name"]: TokenEmbd([1, config.hidden_size])
            for tok in self.exp_config.special_token
        })
        self.special_token_id = {
            tok["name"]: tok["token_id"] for tok in self.exp_config.special_token
        }
        # Maps each special token name to its (batch_dim, seq_dim) position arg names,
        # used to locate these tokens in the input sequence during forward().
        self.special_token_pos_args = {
            tok["name"]: [tok["name"] + "_pos_0", tok["name"] + "_pos_1"]
            for tok in self.exp_config.special_token
        }

        # Track dtypes for mixed-precision training: the head / embeddings may
        # run in float32 while the transformer body runs in bfloat16.
        self.base_dtype = self.dtype
        self.head_dtype = self.dtype

        self.post_init()
        self.head.post_init()

        # alpha_s token (amplitude experiment, amplitude.alpha_s_input=event_token):
        # log alpha_s of the event added to the <|event_start|> vector, e = b + w z.
        # Built after post_init so w keeps its own start (AlphaSTokenEmbedding).
        if self.exp_config.alpha_s_token:
            if "event_start" not in self.special_token_embds:
                raise ValueError("the alpha_s token is written at <|event_start|>, which is not a "
                                 f"special token of this model ({sorted(self.special_token_embds)})")
            self.alpha_s_embedding: AlphaSTokenEmbedding | None = AlphaSTokenEmbedding(config.hidden_size)
        else:
            self.alpha_s_embedding = None

        # amplitude.type_vectors (type vectors for text encodings):
        # with a text / image prompt, the particle-type vectors at every momentum slot, as the
        # one-hot encoding adds them; without a prompt they are always added
        if self.exp_config.type_vectors and not self.exp_config.use_usr_prompt:
            raise ValueError("type_vectors is for prompt encodings (use_usr_prompt=true); without a "
                             "prompt the particle-type vectors are added anyway")
        # amplitude.onehot_type_vectors (one-hot without type vectors):
        if not self.exp_config.onehot_type_vectors and self.exp_config.use_usr_prompt:
            raise ValueError("onehot_type_vectors=false is for the one-hot encoding (use_usr_prompt=false)")
        # amplitude.onehot_process_vector (species only): without a prompt and
        # without the process vector, the particle-type vectors are the only process information
        if not getattr(self.exp_config, "onehot_process_vector", True):
            if self.exp_config.use_usr_prompt:
                raise ValueError("onehot_process_vector=false is for the one-hot encoding (use_usr_prompt=false)")
            if self.mass_adapter is not None or self.diagram_encoder is not None:
                raise ValueError("onehot_process_vector=false: the mass adapter / diagram encoder add process "
                                 "information at the same slot; species only means neither")

        # Set to True by ``freeze_backbone()``. The forward pass will then
        # ``.detach()`` the post-extraction hidden state, which is an extra
        # safeguard against grads leaking through frozen backbone params
        # under torch.compile / DDP static_graph.
        self._backbone_frozen: bool = False

        # Position-mask mode for replacement. Set explicitly by
        # Trainer.run_phase during a replacement phase (or by the resume
        # install path); reading without setting raises via
        # ``resolve_replacement_mask_mode`` when replacement
        # is installed.
        self._replacement_mask_mode: str | None = None

    def build_prefix_kwargs(
        self, static_data: dict, prefix_len: int
    ) -> dict:
        """Build the exact kwargs dict needed to compute this backbone's
        prefix KV cache via ``self.forward``.

        The prefix-KV cache builder feeds whatever is returned here to the
        model forward (see ``src.networks.prefix_kv_cache.build_prefix_kv_cache``).
        Missing kwargs are silently dropped, which historically caused the
        trainable special-token / one-hot process-type embeddings at
        positions inside the prefix to be replaced by the untrained
        ``embed_tokens`` row — a latent correctness bug the callers are
        now required to avoid by delegating construction to this method.

        Position kwargs are *filtered* to the prefix region (``pos_1 <
        prefix_len``), not truncated, so paired ``_pos_0`` / ``_idx``
        tensors stay aligned with their kept ``_pos_1`` entries.
        """
        kwargs: dict = {
            "input_ids": static_data["input_ids"][:prefix_len].unsqueeze(0).clone(),
        }

        for tok_name in self.special_token_id.keys():
            pos0 = static_data.get(f"{tok_name}_pos_0")
            pos1 = static_data.get(f"{tok_name}_pos_1")
            if pos0 is None or pos1 is None:
                continue
            mask = pos1 < prefix_len
            kwargs[f"{tok_name}_pos_0"] = pos0[mask].clone()
            kwargs[f"{tok_name}_pos_1"] = pos1[mask].clone()

        if not self.exp_config.use_usr_prompt:
            for name in ("proc", "type"):
                pos0 = static_data.get(f"{name}_pos_0")
                pos1 = static_data.get(f"{name}_pos_1")
                idx = static_data.get(f"{name}_idx")
                if pos0 is None or pos1 is None:
                    continue
                mask = pos1 < prefix_len
                kwargs[f"{name}_pos_0"] = pos0[mask].clone()
                kwargs[f"{name}_pos_1"] = pos1[mask].clone()
                if idx is not None:
                    kwargs[f"{name}_idx"] = idx[mask].clone()

            # Diagram-token per_diagram mode: filter the diag triple to the
            # prefix region. Same pattern as proc/type but with a 4-field
            # bundle (pos_0/1 + subidx + proc_idx).
            if (self.diagram_encoder is not None
                    and self.diagram_encoder.mode == "per_diagram"):
                d_pos0 = static_data.get("diag_pos_0")
                d_pos1 = static_data.get("diag_pos_1")
                d_subidx = static_data.get("diag_subidx")
                d_proc = static_data.get("diag_proc_idx")
                if d_pos0 is not None and d_pos1 is not None:
                    mask = d_pos1 < prefix_len
                    kwargs["diag_pos_0"] = d_pos0[mask].clone()
                    kwargs["diag_pos_1"] = d_pos1[mask].clone()
                    if d_subidx is not None:
                        kwargs["diag_subidx"] = d_subidx[mask].clone()
                    if d_proc is not None:
                        kwargs["diag_proc_idx"] = d_proc[mask].clone()

        elif self.exp_config.type_vectors:
            # amplitude.type_vectors (type vectors for text encodings): the type vectors
            # sit at the momentum slots, after <|event_start|>, so the cached prompt holds none;
            # refuse a layout where one would fall inside it (this prefix forward does not add them)
            type_pos_1 = static_data.get("type_pos_1")
            if type_pos_1 is not None and bool((type_pos_1 < prefix_len).any()):
                raise ValueError("type_vectors: a particle-type position lies inside the cached prefix "
                                 f"(prefix length {prefix_len})")

        # Mass adapter values: aligned with ``proc_pos`` entries. Filter to
        # the prefix region so the cached prefix carries the mass
        # conditioning; suffix-side mass_values are re-emitted per batch.
        if self.mass_adapter is not None:
            mass_values = static_data.get("mass_values")
            proc_pos_1 = static_data.get("proc_pos_1")
            if mass_values is not None and proc_pos_1 is not None:
                mask = proc_pos_1 < prefix_len
                kwargs["mass_values"] = mass_values[mask].clone()

        return kwargs

    def _downstream_modules(self):
        """Modules downstream of the pred-pos extraction.

        These are the only parameters that stay trainable after
        :meth:`freeze_backbone`. For Qwen2 this is the CFM head, the
        backbone-to-head projection, and the final RMSNorm applied to
        ``hidden_states`` before ``cond_proj`` (see the forward at
        :meth:`forward`, around the ``self.norm(hidden_states)`` call).

        The shared introspection helpers
        (:func:`src.utils.helpers._any_upstream_param_trainable`,
        :func:`src.utils.helpers.upstream_trainable_modules`) read this
        tuple to decide which parameters to consider "upstream".
        """
        return (self.head, self.cond_proj, self.norm)

    def _init_replacement_module(self, module):
        """Per-backbone init hook for replacement-modules ``init='fresh'``.

        Routes through HF's own ``_init_weights`` so the freshly-init
        copy uses the same distribution the pretraining checkpoint
        started from (``initializer_range`` for Linear, ``ones_`` for
        norms). Lives here per the per-backbone implementation rule.
        """
        self._init_weights(module)

    def freeze_backbone(
        self,
        *,
        keep_replacement_trainable: bool = False,
        keep_custom_embeddings_trainable: bool = False,
    ) -> None:
        """Blanket-freeze every parameter, then re-enable the downstream allowlist.

        The post-backbone norm is always re-enabled alongside ``head``
        and ``cond_proj`` — its compute is negligible, and training its
        affine parameters is effectively free. Use
        ``keep_replacement_trainable=True`` for the replacement-phase
        recipe, or the head-phase recipe (all ``False``, the default).

        The ``_backbone_frozen`` flag is derived from the final
        ``requires_grad`` state so it can never drift out of sync with
        reality. It gates the ``.detach()`` at the pred-pos extraction
        boundary in :meth:`forward`; when ``True``, backward over the
        pre-extract region is severed (no trainable upstream parameter
        needs the graph).
        """
        from src.networks.replacement import unfreeze_replacement
        from src.utils.helpers import (
            _CUSTOM_UPSTREAM_MODULES,
            _any_upstream_param_trainable,
        )
        for p in self.parameters():
            p.requires_grad = False
        for mod in self._downstream_modules():
            for p in mod.parameters():
                p.requires_grad = True
        if keep_replacement_trainable:
            unfreeze_replacement(self)
        if keep_custom_embeddings_trainable:
            for mod_name in _CUSTOM_UPSTREAM_MODULES:
                mod = getattr(self, mod_name, None)
                if mod is not None:
                    for p in mod.parameters():
                        p.requires_grad = True
        self._backbone_frozen = not _any_upstream_param_trainable(self)

    def unfreeze_backbone(self) -> None:
        """Reverse :meth:`freeze_backbone`.

        Re-enables every parameter, then re-applies the always-on freeze
        of the pretrained word-embedding table ``embed_tokens`` — that
        table stays fixed across every training recipe so the pretrained
        text-token representation is never disturbed.

        When replacement modules are installed, every wrapper's
        ``frozen`` submodule is re-pinned to ``requires_grad=False``.
        Otherwise the gather-scatter routing stops being meaningful (the
        frozen and trained branches would drift independently with no
        shared anchor); see ``src.networks.replacement``.
        """
        from src.networks.replacement import (
            has_replacement,
            freeze_replacement_frozen_branch,
        )
        for p in self.parameters():
            p.requires_grad = True
        if hasattr(self, "embed_tokens"):
            self.embed_tokens.requires_grad_(False)
        if has_replacement(self):
            freeze_replacement_frozen_branch(self)
        self._backbone_frozen = False

    def set_multi_dtype(
        self,
        momentum_embedding_dtype=torch.float32,
        base_dtype=torch.bfloat16,
        head_dtype=torch.float32,
    ):
        """Configure mixed-precision dtypes for different model components.

        The momentum embedding can run in full float32 for numerical stability
        (small continuous values), while the transformer body runs in bfloat16
        for speed, and the CFM head can use either precision.  Explicit dtype
        casting happens in forward() at the boundaries between components.
        """
        self.particle_embedding_dtype = momentum_embedding_dtype
        self.base_dtype = base_dtype
        self.head_dtype = head_dtype

        # Transformer body in bfloat16
        self.embed_tokens.to(base_dtype)
        self.special_token_embds.to(base_dtype)
        self.layers.to(base_dtype)
        self.rotary_emb.to(base_dtype)
        self.norm.to(base_dtype)

        self.process_embedding.to(base_dtype)
        self.type_embedding.to(base_dtype)
        if self.diagram_encoder is not None:
            # "float32" keeps the encoder in fp32 for numerical stability; its
            # output is cast back to the embedding-stream dtype at the
            # index_put boundary in DiagramEncoder.forward (mirrors the mass
            # adapter). "backbone" follows the transformer body (bf16 default).
            if self._diagram_encoder_compute_dtype == "float32":
                self.diagram_encoder.to(torch.float32)
            else:
                self.diagram_encoder.to(base_dtype)
        if self.mass_adapter is not None:
            # Mass adapter keeps its MLP in float32 internally for numerical
            # stability; the ``to(base_dtype)`` cast here only affects the
            # output-time cast-and-index_put. We deliberately do NOT cast the
            # Linear weights to base_dtype — the module handles the boundary
            # cast itself (see MassAdapter.forward).
            pass

        # Momentum embedding may stay in float32 for precision
        self.momentum_embedding.to(momentum_embedding_dtype)
        if self.alpha_s_embedding is not None:
            self.alpha_s_embedding.to(momentum_embedding_dtype)

        # CFM head and its conditioning projection
        self.cond_proj.to(head_dtype)
        self.head.to(head_dtype)

    def set_coordinates(self, coordinates):
        """Attach the coordinate system (e.g. Cartesian, spherical) used for momenta.

        The coordinate object handles transformations like angle-to-trigonometry
        conversion and periodicity wrapping, and is shared with the CFM head
        so that both training and sampling use consistent representations.
        """
        self.coordinates = coordinates
        self.head.coordinates = coordinates

    def set_attn_implementation(self, implementation: str):
        """Switch the attention kernel at runtime.

        Options:
          - flash_attention_2:  standard FlashAttention-2 (requires flash-attn).
          - packed_flash_attn:  variant that supports packed/variable-length
            sequences without padding, reducing wasted compute.
          - custom_flash_attn:  project-specific FlashAttention wrapper with
            additional flexibility (e.g. custom masking).
          - sdpa:               PyTorch native scaled-dot-product attention;
            the only option that supports a fp32 backbone (FlashAttention
            requires fp16 / bf16). No monkey-patch — HuggingFace dispatches
            sdpa natively.

        The chosen implementation is monkey-patched into the HuggingFace
        attention dispatch by the register_* helpers (no-op for sdpa).
        """
        if implementation not in [
            "flash_attention_2",
            "packed_flash_attn",
            "custom_flash_attn",
            "sdpa",
        ]:
            raise ValueError(f"Attention implementation {implementation} not recognized.")
        if implementation == "custom_flash_attn":
            register_custom_flash_attention()
        if implementation == "packed_flash_attn":
            register_packed_flash_attention()
        self.config._attn_implementation = implementation
        LOGGER.info(f"Set attention implementation to {self.config._attn_implementation}")

    # Modified from transformers.Qwen2Model
    def forward(
        self,
        # --- Standard transformer inputs ---
        input_ids: Optional[torch.LongTensor] = None,      # (batch, seq_len) token IDs; negative = momentum slot
        position_ids: Optional[torch.LongTensor] = None,    # explicit RoPE position IDs (auto-derived if None)
        past_key_values: Optional[Cache] = None,             # KV cache for autoregressive generation
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        # --- Physics-specific inputs ---
        momenta: Optional[torch.FloatTensor] = None,         # (batch, n_particles, 4) continuous 4-momenta
        momenta_pos_0: Optional[torch.LongTensor] = None,    # batch indices of momentum slots
        momenta_pos_1: Optional[torch.LongTensor] = None,    # sequence indices of momentum slots
        proc_idx: Optional[torch.LongTensor] | None = None,  # process class index (one-hot embedding lookup)
        proc_pos_0: Optional[torch.LongTensor] | None = None,
        proc_pos_1: Optional[torch.LongTensor] | None = None,
        type_idx: Optional[torch.LongTensor] = None,         # particle type index per momentum slot
        type_pos_0: Optional[torch.LongTensor] | None = None,
        type_pos_1: Optional[torch.LongTensor] | None = None,
        # Diagram-token per_diagram mode: one entry per <|diagram|> slot in the prompt.
        diag_pos_0: Optional[torch.LongTensor] = None,
        diag_pos_1: Optional[torch.LongTensor] = None,
        diag_subidx: Optional[torch.LongTensor] = None,      # which diagram within this process
        diag_proc_idx: Optional[torch.LongTensor] = None,    # proc_id per slot
        mass_values: Optional[torch.FloatTensor] = None,     # continuous scalar per proc_pos entry (mass adapter)
        # --- CFM training targets ---
        cfm_labels: Optional[torch.FloatTensor] = None,      # target velocity field v(x_t, t)
        xt: Optional[torch.FloatTensor] = None,              # noisy sample at time t (for CFM loss)
        t: Optional[torch.FloatTensor] = None,               # diffusion time in [0, 1]
        cfm_target: Optional[torch.FloatTensor] = None,      # raw CFM target (post phi-aug); kept for downstream uses
        xt_stack: Optional[torch.FloatTensor] = None,        # (k, N, D) — pre-drawn multi-noise states (full-phase)
        t_stack: Optional[torch.FloatTensor] = None,         # (k, N, 1) — pre-drawn multi-noise times
        cfm_labels_stack: Optional[torch.FloatTensor] = None,  # (k, N, D) — pre-drawn multi-noise labels
        # --- Prediction position indices ---
        pred_pos_0: Optional[torch.LongTensor] = None,       # batch indices of tokens whose hidden states predict momenta
        pred_pos_1: Optional[torch.LongTensor] = None,       # sequence indices of those tokens
        # --- Cached head-training shortcut ---
        momentum_states: Optional[torch.FloatTensor] = None,      # pre-computed pre-norm hidden states (skips backbone)
        return_backbone_only: bool = False,                  # if True, return momentum_states (pre norm/cond_proj)
        # --- Amplitude regression (AmplitudeHead only) ---
        amp_target: Optional[torch.FloatTensor] = None,      # (B,) standardised log|M|^2 per event
        log_alpha_s: Optional[torch.FloatTensor] = None,     # (B,) standardised log alpha_s (adapter / alpha_s token)
        momenta_event_idx: Optional[torch.LongTensor] = None,  # event of each momentum slot, momenta_pos order
        momenta_is_incoming: Optional[torch.BoolTensor] = None,  # per momentum slot (particle adapter)
        **kwargs,  # includes special-token position kwargs (e.g. event_start_pos_0, event_start_pos_1)
    ):
        """Forward pass: embed -> transform -> extract prediction states -> CFM head.

        The input sequence is a hybrid of text tokens and momentum placeholders:
            [text prompt tokens] [<|event_start|>] [p1] [p2] ... [pN]
        where each [pi] is a placeholder for a particle's 4-momentum.

        Two short-circuit paths are available:

        * ``return_backbone_only=True`` — run the backbone normally and return
          the per-particle hidden state *before* the LayerNorm + cond_proj
          projection. Used by ``Trainer.build_backbone_cache`` to populate the
          cached-head training cache.

        * ``momentum_states is not None`` — skip the backbone entirely and run only
          ``norm + cond_proj + head``. Used during cached head-only training
          phases. ``momentum_states`` is the tensor previously emitted by a
          ``return_backbone_only`` forward.

        Returns a dict with 'loss' (if cfm_labels provided), 'cond_states',
        and optionally 'past_key_values' for cached autoregressive generation.
        """
        if self._amplitude_head and momentum_states is not None:
            raise ValueError("cached head-only phases are CFM-only; the amplitude head "
                             "reads every momentum slot (run replacement / full phases)")
        if not self._amplitude_head and (amp_target is not None or momenta_event_idx is not None):
            raise ValueError("amplitude batch keys given to a model without an AmplitudeHead")
        if log_alpha_s is not None and not ((self.particle_adapter is not None
                                             and self.particle_adapter.log_alpha_s)
                                            or self.alpha_s_embedding is not None):
            raise ValueError("log_alpha_s given but neither the particle adapter nor the alpha_s token reads it")
        if momenta_is_incoming is not None and self.particle_adapter is None:
            raise ValueError("momenta_is_incoming given but the model has no particle adapter")

        # ----- Cached head-training shortcut: skip the entire backbone -----
        if momentum_states is not None:
            momentum_states = momentum_states.to(device=self.cond_proj.weight.device, dtype=self.head_dtype)
            momentum_states = self.norm(momentum_states)
            cond_states = self.cond_proj(momentum_states)

            with torch.autocast(enabled=False, device_type="cuda"):
                if cfm_labels is None:
                    loss = None
                else:
                    cfm_labels = cfm_labels.to(device=cond_states.device, dtype=self.head_dtype)
                    xt = xt.to(device=cond_states.device, dtype=self.head_dtype)
                    t = t.to(device=cond_states.device, dtype=self.head_dtype)
                    loss = self.head(xt, cond_states, t, cfm_labels)["loss"]

            return {
                "loss": loss,
                "cond_states": cond_states,
                "past_key_values": None,
            }

        if self.training:
            use_cache = False

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        # --- Step 1: Build the embedding sequence ---
        if momenta is not None:
            # Convert angular coordinates to sin/cos if configured (improves
            # learning for periodic variables like azimuthal angle phi).
            if self.exp_config.angles_to_trigonometry:
                momenta = self.head.coordinates.angles_to_trigonometry_pt(momenta)
            momenta = momenta.to(dtype=self.particle_embedding_dtype)
            # Text-token lookup on clamped ids (momentum positions are marked
            # by negative ids and will be overwritten below).
            input_ids_clamped = input_ids.clamp_min(0).clamp_max(self.vocab_size - 1).detach()
            inputs_embeds = self.embed_tokens(input_ids_clamped)
            # Disable autocast: momentum embedding uses explicit dtype control
            # to keep the linear projection in float32 for numerical stability.
            with torch.autocast(enabled=False, device_type="cuda"):
                inputs_embeds = self.momentum_embedding(
                    inputs_embeds,
                    momenta=momenta,
                    positions=(momenta_pos_0, momenta_pos_1),
                )
                if self.particle_adapter is not None:
                    if momenta_is_incoming is None or type_idx is None:
                        raise ValueError("the particle adapter needs momenta_is_incoming and "
                                         "type_idx for every momentum slot")
                    if type_idx.numel() != momenta_pos_1.numel():
                        raise ValueError("type_idx must align with the momentum slots")
                    inputs_embeds = self.particle_adapter(
                        inputs_embeds, (momenta_pos_0, momenta_pos_1), type_idx,
                        momenta_is_incoming,
                        None if log_alpha_s is None else log_alpha_s[momenta_event_idx])
        else:
            # No momenta provided (e.g. prefix-only forward during generation).
            # Clamp to valid range so sentinel (-1) and out-of-range special-token
            # ids don't crash embed_tokens; these positions are overwritten below
            # by the special-token / process / type embeddings.
            input_ids_clamped = input_ids.clamp_min(0).clamp_max(self.vocab_size - 1).detach()
            inputs_embeds = self.embed_tokens(input_ids_clamped)

        # Replace pretrained embeddings at special-token positions with our
        # learned embeddings (e.g. <|event_start|>; with the alpha_s token
        # plus w z(log alpha_s) of each event).
        for special_token, pos_args in self.special_token_pos_args.items():
            key0, key1 = pos_args
            if key0 in kwargs:
                special_token_pos0 = kwargs[key0]
                special_token_pos1 = kwargs[key1]
                vals = self._special_token_values(
                    special_token, special_token_pos0.size(0), log_alpha_s
                ).to(
                    device=inputs_embeds.device, dtype=inputs_embeds.dtype
                )
                inputs_embeds = inputs_embeds.index_put(
                    (special_token_pos0, special_token_pos1),
                    vals,
                    accumulate=False,
                )

        # When not using a natural-language user prompt, inject process and
        # particle-type information via additive embeddings.  These are added
        # (accumulated) at the designated positions in the embedding tensor.
        if not self.exp_config.use_usr_prompt:
            # mass_adapter or diagram_encoder may replace the categorical
            # one-hot process_embedding at proc_pos. Precedence: mass_adapter
            # > diagram_encoder > categorical (the first that's installed
            # owns the slot; the categorical is only added when none claim).
            # amplitude.onehot_process_vector (species only): false: no process
            # vector at <|event_start|>, the particle-type vectors below carry the process
            if (getattr(self.exp_config, "onehot_process_vector", True)
                    and not (self._mass_adapter_replaces_process or self._diagram_replaces_process)):
                inputs_embeds = self.process_embedding(
                    inputs_embeds=inputs_embeds,
                    idx=proc_idx,
                    positions=(proc_pos_0, proc_pos_1),
                )

            if self.exp_config.onehot_type_vectors:     # amplitude.onehot_type_vectors (one-hot without type vectors): false: process vector only
                inputs_embeds = self.type_embedding(
                    inputs_embeds=inputs_embeds,
                    idx=type_idx,
                    positions=(type_pos_0, type_pos_1),
                )
        elif self.exp_config.type_vectors and momenta is not None:
            # amplitude.type_vectors (type vectors for text encodings): a prompt
            # encoding gets the one-hot encoding's particle-type vector e_a at every momentum slot
            # (incoming and outgoing; type_pos = momenta_pos, type_idx = particles.json id), not the
            # process vector. A prompt-only forward (building the prefix-KV cache) has no slot.
            # type_embedding returns its input unchanged without positions: refuse; one type per slot
            if type_idx is None or type_pos_0 is None or type_pos_1 is None:
                raise ValueError("type_vectors: the batch has no type_idx / type_pos_0 / type_pos_1")
            if type_idx.numel() != momenta_pos_1.numel():
                raise ValueError("type_vectors: type_idx must align with the momentum slots")
            inputs_embeds = self.type_embedding(
                inputs_embeds=inputs_embeds,
                idx=type_idx,
                positions=(type_pos_0, type_pos_1),
            )

        # Mass adapter runs regardless of prompt mode; injects a continuous
        # embedding derived from ``mass_values`` at the ``proc_pos`` positions.
        if self.mass_adapter is not None:
            inputs_embeds = self.mass_adapter(
                inputs_embeds=inputs_embeds,
                mass_values=mass_values,
                positions=(proc_pos_0, proc_pos_1),
            )

        # Diagram-token: per-process Feynman-diagram conditioning. In
        # ``pooled`` and ``pooled_external`` modes the per-process vector
        # is co-located with the process token at ``proc_pos_*``. In
        # ``per_diagram`` mode the per-diagram CLS readouts are injected
        # at ``D_count(p)`` distinct ``<|diagram|>`` slots (``diag_pos_*``)
        # — see the diagram-token note.
        if self.diagram_encoder is not None:
            if self.diagram_encoder.mode in ("pooled", "pooled_external"):
                inputs_embeds = self.diagram_encoder(
                    inputs_embeds=inputs_embeds,
                    idx=proc_idx,
                    positions=(proc_pos_0, proc_pos_1),
                )
            else:  # per_diagram
                inputs_embeds = self.diagram_encoder(
                    inputs_embeds=inputs_embeds,
                    idx=diag_proc_idx,
                    positions=(diag_pos_0, diag_pos_1),
                    sub_idx=diag_subidx,
                )

        # Cast embeddings from momentum dtype to transformer-body dtype if needed
        if self.particle_embedding_dtype != self.base_dtype:
            inputs_embeds = inputs_embeds.to(self.base_dtype)

        # --- Step 2: Prepare positional information for RoPE ---
        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device,
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        hidden_states = inputs_embeds

        # Compute rotary position embeddings (RoPE) for all positions
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # Position-selective replacement masks are installed and cleared by the
        # caller (see ``Trainer._install_replacement_routing``). Strip the
        # precomputed mask from kwargs so decoder layers don't see an
        # unexpected kwarg.
        kwargs.pop("physics_position_mask", None)

        # --- Step 3: Run through all Qwen2 decoder layers ---
        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                **kwargs,
            )

        # --- Amplitude regression (exp_type=amplitude): read out every momentum
        # slot instead of the pred positions; one prediction per event.
        if self._amplitude_head:
            if momenta is None:
                # Prompt-only forward (build_prefix_kv_cache): the decoder
                # layers above have filled past_key_values in place; there is
                # no momentum slot to read out.
                if amp_target is not None or momenta_event_idx is not None:
                    raise ValueError("amplitude targets given without momenta")
                return {"loss": None, "prediction": None, "cond_states": None,
                        "past_key_values": past_key_values if use_cache else None}
            return self._amplitude_forward(
                hidden_states, momenta_pos_0, momenta_pos_1,
                amp_target, momenta_event_idx, return_backbone_only)

        # --- Step 4: Extract hidden states at prediction positions ---
        # pred_pos selects the token just *before* each momentum slot, whose
        # hidden state carries the autoregressive context for generating
        # the next particle's momentum via the CFM head.
        hidden_states = hidden_states[pred_pos_0, pred_pos_1]

        # Sever the autograd graph when nothing upstream needs a gradient.
        # ``_backbone_frozen`` is True iff every upstream module (layers
        # including any replacement copies, rotary_emb, embed_tokens, and the
        # custom embedding modules) has ``requires_grad=False``; see
        # :func:`src.utils.helpers._any_upstream_param_trainable` for the
        # exact condition. During a replacement phase the replacement copies
        # *do* need a gradient, so the flag is False and we must NOT detach here —
        # otherwise loss → head → cond_proj → norm → hidden_states stops
        # at the detach and no replacement / embedding gradient ever flows.
        if self._backbone_frozen:
            hidden_states = hidden_states.detach()

        # Caller wants the pre-norm/pre-cond_proj momentum_states for caching.
        # Return them in the backbone's base dtype for compact storage.
        if return_backbone_only:
            return hidden_states

        if self.base_dtype != self.head_dtype:
            hidden_states = hidden_states.to(self.head_dtype)
        hidden_states = self.norm(hidden_states)

        # Project transformer hidden states to CFM conditioning dimension
        cond_states = self.cond_proj(hidden_states)

        # --- Step 5: CFM head (loss computation or conditioning output) ---
        # Autocast disabled: the CFM head manages its own precision to ensure
        # stable ODE integration during sampling.
        full_k = int(getattr(self, "_full_noise_repeats", 1))
        full_chunk = int(getattr(self, "_full_noise_chunk", 8))
        with torch.autocast(enabled=False, device_type="cuda"):
            if full_k > 1 and xt_stack is not None:
                xt_stack_cast = xt_stack.to(device=cond_states.device, dtype=self.head_dtype)
                t_stack_cast = t_stack.to(device=cond_states.device, dtype=self.head_dtype)
                cfm_labels_stack_cast = cfm_labels_stack.to(
                    device=cond_states.device, dtype=self.head_dtype
                )
                # Optionally use a torch.compile-d head for the (now-large
                # at high full_k) chunked replay. Lazily compiled once and
                # cached; shares params with self.head so grads land in the
                # same place. Sampling keeps the eager self.head.
                head_for_loss = self.head
                if getattr(self, "_compile_cfm_head", False):
                    if getattr(self, "_compiled_cfm_head", None) is None:
                        # Store un-registered so this compiled view of self.head does
                        # NOT enter state_dict (nn.Module would otherwise register it
                        # and duplicate head.* as _compiled_cfm_head.*). Params stay
                        # tracked via self.head; the wrapper shares them.
                        object.__setattr__(
                            self, "_compiled_cfm_head",
                            torch.compile(self.head, dynamic=True),
                        )
                    head_for_loss = self._compiled_cfm_head
                loss = multi_noise_cfm_loss(
                    cond_states, xt_stack_cast, t_stack_cast, cfm_labels_stack_cast,
                    head_for_loss, full_k, chunk_size=full_chunk,
                )
            elif cfm_labels is None:
                # Inference mode: no loss, just return conditioning states
                loss = None
            else:
                # Training mode: compute flow-matching loss
                # loss = ||v_theta(x_t, t | cond) - (x_1 - x_0)||^2
                cfm_labels = cfm_labels.to(device=cond_states.device, dtype=self.head_dtype)
                xt = xt.to(device=cond_states.device, dtype=self.head_dtype)
                t = t.to(device=cond_states.device, dtype=self.head_dtype)
                loss = self.head(xt, cond_states, t, cfm_labels)["loss"]

        return {
            "loss": loss,
            "cond_states": cond_states,
            "past_key_values": past_key_values if use_cache else None,
        }

    def _special_token_values(self, name: str, n: int,
                              log_alpha_s: Optional[torch.FloatTensor]) -> torch.Tensor:
        """The input vectors written at the n positions of special token ``name``:
        its learned vector b, and at <|event_start|> with the alpha_s token
        b + w z(log alpha_s), one per event (the collate's event order). A
        prompt-only forward (prefix KV cache, cut before <|event_start|>) has no
        such position and needs no log alpha_s."""
        vals = self.special_token_embds[name](None).expand(n, -1)
        if name != "event_start" or self.alpha_s_embedding is None or n == 0:
            return vals
        if log_alpha_s is None:
            raise ValueError("the alpha_s token needs log_alpha_s of every event (AmplitudeData collate)")
        return self.alpha_s_embedding(vals, log_alpha_s.to(vals.device))

    def _amplitude_forward(self, hidden_states, momenta_pos_0, momenta_pos_1,
                           amp_target, momenta_event_idx, return_backbone_only):
        """Amplitude readout: final norm and cond_proj at every momentum slot,
        then the AmplitudeHead's per-event readout. Returns the per-event
        squared error as ``loss`` (the trainer averages it) and ``prediction``,
        the standardised log|M|^2 of each event."""
        if momenta_event_idx is None:
            raise ValueError("the amplitude head needs momenta_event_idx (AmplitudeData collate)")
        if return_backbone_only:
            raise ValueError("return_backbone_only (cached head phases) is CFM-only")
        states = hidden_states[momenta_pos_0, momenta_pos_1]
        if self._backbone_frozen:
            states = states.detach()
        if self.base_dtype != self.head_dtype:
            states = states.to(self.head_dtype)
        cond_states = self.cond_proj(self.norm(states))
        n_events = (int(amp_target.shape[0]) if amp_target is not None
                    else int(momenta_event_idx.max()) + 1)
        with torch.autocast(enabled=False, device_type="cuda"):
            prediction = self.head(cond_states.to(self.head_dtype), momenta_event_idx, n_events)
            loss = (None if amp_target is None
                    else (prediction - amp_target.to(prediction.dtype)) ** 2)
        return {"loss": loss, "prediction": prediction, "cond_states": cond_states,
                "past_key_values": None}

    @torch.inference_mode()
    def prepare_sampling(
        self,
        proc_id: int,
        batch_size: int,
        device,
        dtype: torch.dtype,
        static_input: dict,
        special_tokens_pos: dict,
        use_usr_prompt: bool = False,
        safe_prefix_len: int | None = None,
    ) -> dict:
        """Prepare everything needed for sampling a given process.

        Computes the prefix KV cache (batch=1), and pre-allocates all
        batch-constant tensors so sample() has zero per-call overhead.
        """
        if self.exp_config.type_vectors:
            # amplitude.type_vectors (type vectors for text encodings): regression only
            raise NotImplementedError("type_vectors (amplitude regression) is not wired into sampling")
        # pred_pos_1 contains the sequence positions where each particle's
        # momentum is predicted (i.e. the token just before each momentum slot).
        input_ids_template = static_input["input_ids"]
        pred_pos_1_template = static_input["pred_pos_1"]
        seq_ids = pred_pos_1_template.detach().to("cpu").tolist()

        input_ids = input_ids_template.to(device).unsqueeze(0)  # (1, seq_len)
        # prefix_len: number of text tokens before the first prediction position.
        # Everything up to and including this position forms the "prefix" that
        # is identical across all batch elements and can be cached once.
        prefix_len = seq_ids[0]

        # --- Prefix forward pass (batch=1) ---
        # Run the full transformer on the text prefix once, producing a KV cache
        # that will be expanded to batch_size later.
        single_batch_ids = torch.zeros(1, dtype=torch.long, device=device)
        single_mult_idx = torch.full((1,), proc_id, dtype=torch.long, device=device)
        pred_pos_1_first = torch.full((1,), seq_ids[0], dtype=torch.long, device=device)

        # Use the unbatched per-sample template from ``static_input`` instead
        # of slicing the batch-replicated ``special_tokens_pos`` with [:1].
        # The slice silently dropped all but the first occurrence of any
        # special token that appears more than once per sample (e.g. the
        # D_count <|diagram|> slots in per_diagram mode), so only the first
        # diagram slot received its learned ``special_token_embds`` write in
        # the prefix forward — a train/sample asymmetry the encoder then
        # added its CLS readout on top of, corrupting D-1 of D slots.
        single_token_kwargs = {}
        for tok in self.special_token_id:
            single_token_kwargs[tok + "_pos_0"] = static_input[tok + "_pos_0"].to(device)
            single_token_kwargs[tok + "_pos_1"] = static_input[tok + "_pos_1"].to(device)

        # Filter process/type embedding positions to those within the prefix region.
        # Momentum-token positions lie beyond the prefix and are handled per-step.
        def _filter_to_prefix(pos_0, pos_1, idx=None):
            mask = pos_1 <= prefix_len
            filtered_0 = pos_0[mask]
            filtered_1 = pos_1[mask]
            filtered_idx = idx[mask] if idx is not None else None
            return filtered_0, filtered_1, filtered_idx

        raw_proc_pos_0 = static_input.get("proc_pos_0", torch.tensor([], dtype=torch.long)).to(device)
        raw_proc_pos_1 = static_input.get("proc_pos_1", torch.tensor([], dtype=torch.long)).to(device)
        prefix_proc_pos_0, prefix_proc_pos_1, _ = _filter_to_prefix(raw_proc_pos_0, raw_proc_pos_1)

        # Mass-adapter conditioning: filter mass_values to the prefix region
        # so they ride along with the proc_pos entries actually processed by
        # the prefix forward. Per-step (post-prefix) injection is not needed
        # when ``add_process_token_to_momentum_token=False`` (the default).
        prefix_mass_values = None
        if self.mass_adapter is not None:
            raw_mass_values = static_input.get("mass_values")
            if raw_mass_values is not None:
                raw_mass_values = raw_mass_values.to(device)
                mask = raw_proc_pos_1 <= prefix_len
                prefix_mass_values = raw_mass_values[mask]

        raw_type_pos_0 = static_input.get("type_pos_0", torch.tensor([], dtype=torch.long)).to(device)
        raw_type_pos_1 = static_input.get("type_pos_1", torch.tensor([], dtype=torch.long)).to(device)
        raw_type_idx = static_input.get("type_idx", torch.tensor([], dtype=torch.long)).to(device)
        prefix_type_pos_0, prefix_type_pos_1, prefix_type_idx = _filter_to_prefix(
            raw_type_pos_0, raw_type_pos_1, raw_type_idx
        )

        # Diagram-token per_diagram mode: filter the diag triple to the
        # prefix region. Sampling rebuilds the prefix-KV cache per call, so
        # there's no staleness even when the encoder is trainable — the
        # K/V at diag positions in this per-call cache is fresh by
        # construction. Force-uncached applies to the training-time
        # persistent cache, handled separately by helpers.upstream_trainable_modules.
        prefix_diag_pos_0 = None
        prefix_diag_pos_1 = None
        prefix_diag_subidx = None
        prefix_diag_proc_idx = None
        if (self.diagram_encoder is not None
                and self.diagram_encoder.mode == "per_diagram"):
            raw_diag_pos_0 = static_input.get("diag_pos_0", torch.tensor([], dtype=torch.long)).to(device)
            raw_diag_pos_1 = static_input.get("diag_pos_1", torch.tensor([], dtype=torch.long)).to(device)
            raw_diag_subidx = static_input.get("diag_subidx", torch.tensor([], dtype=torch.long)).to(device)
            raw_diag_proc = static_input.get("diag_proc_idx", torch.tensor([], dtype=torch.long)).to(device)
            mask = raw_diag_pos_1 <= prefix_len
            prefix_diag_pos_0 = raw_diag_pos_0[mask]
            prefix_diag_pos_1 = raw_diag_pos_1[mask]
            prefix_diag_subidx = raw_diag_subidx[mask] if raw_diag_subidx.numel() > 0 else raw_diag_subidx
            prefix_diag_proc_idx = raw_diag_proc[mask] if raw_diag_proc.numel() > 0 else raw_diag_proc

        # Install the replacement routing for the prefix forward
        # so it is numerically identical to a training-time forward over
        # the same tokens. The mask is sliced from the static template
        # produced by ``gen_static_data`` (the same field training reads).
        # See plan: train/sample equivalence requires mask install at
        # every forward, not the historical ``mode='all'`` reset.
        from src.networks.replacement import (
            install_position_routing_from_mask,
            clear_position_routing,
        )
        full_physics_mask = static_input.get("physics_position_mask")
        prefix_physics_mask = (
            full_physics_mask[: prefix_len + 1].to(device)
            if full_physics_mask is not None else None
        )
        if prefix_physics_mask is not None:
            install_position_routing_from_mask(
                self, prefix_physics_mask, expected_shape=(1, prefix_len + 1),
            )
        try:
            prefix_out = self(
                input_ids=input_ids[:, :prefix_len + 1],
                momenta_pos_0=None,
                momenta_pos_1=None,
                pred_pos_0=single_batch_ids,
                pred_pos_1=pred_pos_1_first,
                momenta=None,
                past_key_values=None,
                use_cache=True,
                proc_idx=single_mult_idx,
                proc_pos_0=prefix_proc_pos_0,
                proc_pos_1=prefix_proc_pos_1,
                type_pos_0=prefix_type_pos_0,
                type_pos_1=prefix_type_pos_1,
                type_idx=prefix_type_idx,
                mass_values=prefix_mass_values,
                diag_pos_0=prefix_diag_pos_0,
                diag_pos_1=prefix_diag_pos_1,
                diag_subidx=prefix_diag_subidx,
                diag_proc_idx=prefix_diag_proc_idx,
                **single_token_kwargs,
            )
        finally:
            if prefix_physics_mask is not None:
                clear_position_routing(self)

        # ---- Optional sampling-time drift sanity check ----
        # Quantifies GPU non-determinism on the cached prefix KV by running
        # the same prefix forward a second time and comparing the layer-0
        # keys. Off by default; enable via cfg.evaluation.sampling_drift_check.
        if getattr(self, "_sampling_drift_check", False):
            if prefix_physics_mask is not None:
                install_position_routing_from_mask(
                    self, prefix_physics_mask, expected_shape=(1, prefix_len + 1),
                )
            try:
                check_out = self(
                    input_ids=input_ids[:, :prefix_len + 1],
                    momenta_pos_0=None,
                    momenta_pos_1=None,
                    pred_pos_0=single_batch_ids,
                    pred_pos_1=pred_pos_1_first,
                    momenta=None,
                    past_key_values=None,
                    use_cache=True,
                    proc_idx=single_mult_idx,
                    proc_pos_0=prefix_proc_pos_0,
                    proc_pos_1=prefix_proc_pos_1,
                    type_pos_0=prefix_type_pos_0,
                    type_pos_1=prefix_type_pos_1,
                    type_idx=prefix_type_idx,
                    mass_values=prefix_mass_values,
                    **single_token_kwargs,
                )
            finally:
                if prefix_physics_mask is not None:
                    clear_position_routing(self)
            try:
                k0 = prefix_out["past_key_values"].layers[0].keys
                k1 = check_out["past_key_values"].layers[0].keys
                drift = ((k0 - k1).abs() / (k0.abs() + 1e-6)).max().item()
                threshold = float(getattr(self, "_sampling_drift_threshold", 1e-2))
                LOGGER.info(f"[Sampling] proc_id={proc_id} prefix-KV drift = {drift:.3e}")
                if drift > threshold:
                    LOGGER.warning(
                        f"[Sampling] proc_id={proc_id} prefix-KV drift {drift:.3e} "
                        f"exceeds threshold {threshold:.1e} — sampling cache "
                        "may not be representative across runs."
                    )
            except Exception as exc:
                LOGGER.warning(f"[Sampling] drift check failed: {exc}")
            del check_out

        # --- Pre-allocate batch-constant tensors ---
        # These are reused at every autoregressive step to avoid per-step allocation.
        batch_ids = torch.arange(batch_size, device=device)
        step_pos_1 = torch.zeros(batch_size, dtype=torch.long, device=device)  # always 0: single-token steps
        step_type_idx = torch.empty(batch_size, dtype=torch.long, device=device)

        # Pre-slice the input_ids for each particle step (the placeholder token
        # between consecutive momentum slots), avoiding repeated indexing.
        n_particles = len(seq_ids)
        step_ids_per_particle = [
            input_ids[:, int(seq_ids[p] + 1) : int(seq_ids[p] + 2)].expand(batch_size, -1)
            for p in range(n_particles - 1)
        ]

        # Derive per-particle step embedding data from static_input to match training.
        # type_idx: use the actual particle type IDs (e.g. top=0, W=1, b=2),
        # not sequential indices, so the type embedding is consistent. Cast
        # to long so the per-step ``step_type_idx.fill_`` works without a
        # dtype mismatch (``raw_type_idx`` is int32 in static_data).
        step_type_idx_values = (
            raw_type_idx.to(torch.long) if raw_type_idx.numel() > 0 else None
        )

        # Process embedding injection at momentum tokens is optional.  When
        # add_process_token_to_momentum_token is False, the process identity
        # was only injected at <|event_start|> in the prefix — we must not
        # re-inject it during per-particle autoregressive steps.
        add_proc_to_momentum = self.exp_config.vector_embedding_config.add_process_token_to_momentum_token
        step_proc_idx = (
            torch.full((batch_size,), proc_id, dtype=torch.long, device=device)
            if add_proc_to_momentum else None
        )

        # Prepare ODE solver constants on the head
        self.head.prepare_sampling(device, dtype)

        out = {
            "prefix_kv": prefix_out["past_key_values"],
            "prefix_cond": prefix_out["cond_states"].unsqueeze(1),  # (1, 1, cond_dim)
            "input_ids": input_ids,
            "seq_ids": seq_ids,
            "batch_ids": batch_ids,
            "step_pos_1": step_pos_1,
            "step_type_idx": step_type_idx,
            "step_type_idx_values": step_type_idx_values,
            "step_proc_idx": step_proc_idx,
            "step_ids_per_particle": step_ids_per_particle,
            "n_particles": n_particles,
            "prefix_len": prefix_len,
        }

        # Opt-in (``evaluation.sample_with_train_attn``) — "Layout B": run each
        # particle's conditioning through the TRAINING hydragen prefix-attn
        # path so the sampled velocity field matches training. Cut the prefix
        # at ``safe_prefix_len`` (text only — ``event_start`` moves into the
        # SUFFIX exactly as training/test-MSE), build the text-prefix K/V with
        # the same frozen routing ``build_prefix_kv_cache`` uses, and expose
        # the suffix template ([event_start, momentum slots]) tiled to the
        # sampling batch. ``_suffix_forward_train_attn`` consumes these. Off ⇒
        # keys absent ⇒ default ``SharedPrefixDynamicCache`` + flash decode.
        if getattr(self, "_sample_with_train_attn", False):
            from src.data.static_data import StaticData, SuffixStaticData
            from src.networks.replacement import (
                install_position_routing_from_mask,
                clear_position_routing,
            )
            if safe_prefix_len is None:
                # Physical cut (matches get_prefix_lengths_per_process(model=None)):
                # earliest pred / momentum position.
                safe_prefix_len = int(min(
                    int(pred_pos_1_template.min().item()),
                    int(static_input["momenta_pos_1"].min().item()),
                ))
            P = int(safe_prefix_len)

            # Text-only prefix forward (positions 0..P-1) under a frozen
            # (all-False) routing mask — byte-equivalent to the prefix
            # ``build_prefix_kv_cache`` produces for test-MSE.
            prefix_kwargs = self.build_prefix_kwargs(static_input, P)
            prefix_kwargs = {
                k: (v.to(device) if torch.is_tensor(v) else v)
                for k, v in prefix_kwargs.items()
            }
            zero_mask = torch.zeros(1, P, dtype=torch.bool, device=device)
            install_position_routing_from_mask(self, zero_mask, expected_shape=(1, P))
            try:
                pref_out = self(
                    **prefix_kwargs,
                    pred_pos_0=torch.zeros(1, dtype=torch.long, device=device),
                    pred_pos_1=torch.full((1,), P - 1, dtype=torch.long, device=device),
                    past_key_values=None,
                    use_cache=True,
                )
            finally:
                clear_position_routing(self)
            pkv = pref_out["past_key_values"].layers
            out["prefix_k_shared"] = [
                lyr.keys.squeeze(0).permute(1, 0, 2).contiguous() for lyr in pkv
            ]
            out["prefix_v_shared"] = [
                lyr.values.squeeze(0).permute(1, 0, 2).contiguous() for lyr in pkv
            ]
            out["shared_prefix_P"] = P

            # Suffix template (event_start + momentum slots), sliced at P and
            # renumbered — the exact slice training/test-MSE use.
            suffix = SuffixStaticData.from_full(
                StaticData(static_input),
                safe_prefix_len=P,
                special_tokens_id=self.special_token_id,
            ).data
            S = int(suffix["input_ids"].numel())
            tiled, suffix_physics_mask = self._tile_suffix_template(
                suffix, batch_size, S, device
            )
            out["suffix_S"] = S
            # Number of momentum INPUT slots in the suffix. With
            # ``strip_last_event_token`` (variable-length parton procs) the last
            # particle is predicted but never fed back as an input, so this is
            # ``n_particles - 1``; for DY (no strip) it equals ``n_particles``.
            # ``_suffix_forward_train_attn`` feeds exactly this many momenta.
            out["suffix_n_momenta"] = int(suffix["momenta_pos_1"].numel())
            out["shared_prefix_B"] = batch_size
            out["suffix_kwargs"] = tiled
            out["suffix_physics_mask"] = suffix_physics_mask

        return out

    def _tile_suffix_template(self, suffix: dict, B: int, S: int, device) -> tuple[dict, "torch.Tensor | None"]:
        """Tile a single-event ``SuffixStaticData`` template to the packed
        ``(1, B*S)`` sampling batch, event-major — mirroring the suffix-only
        collate's single-process fast path (``partonlevel/data.py``).

        Returns ``(kwargs, physics_mask)`` where ``kwargs`` holds the
        batch-constant forward kwargs (everything except the per-step
        ``momenta`` and ``pred_pos``) and ``physics_mask`` is the ``(1, B*S)``
        routing mask to install once in :meth:`sample`.
        """
        batch_off = (torch.arange(B, device=device, dtype=torch.long) * S).unsqueeze(1)

        def _to_dev(t):
            return t.to(device) if torch.is_tensor(t) else t

        def tile_pos1(template):
            t = _to_dev(template).to(torch.int64)
            if t.numel() == 0:
                return t.clone()
            return (t.unsqueeze(0) + batch_off).reshape(-1)

        def tile_scalar(template):
            return _to_dev(template).repeat(B)

        kw: dict = {}
        # Packed per-token tensors: repeat (RoPE positions reset per event).
        kw["input_ids"] = _to_dev(suffix["input_ids"]).repeat(B).unsqueeze(0)
        kw["position_ids"] = _to_dev(suffix["position_ids"]).repeat(B).unsqueeze(0)
        # Special tokens (event_start, …) — learned embedding injected here.
        for tok in self.special_token_id.keys():
            if suffix.get(tok + "_pos_1") is not None:
                kw[tok + "_pos_0"] = tile_scalar(suffix[tok + "_pos_0"])
                kw[tok + "_pos_1"] = tile_pos1(suffix[tok + "_pos_1"])
        # Momentum slots.
        kw["momenta_pos_0"] = tile_scalar(suffix["momenta_pos_0"])
        kw["momenta_pos_1"] = tile_pos1(suffix["momenta_pos_1"])
        # Process / type / mass conditioning (bypassed under use_usr_prompt;
        # present for the DY no-prompt configs).
        if not self.exp_config.use_usr_prompt:
            for name in ("proc", "type"):
                if suffix.get(name + "_pos_1") is not None:
                    kw[name + "_pos_0"] = tile_scalar(suffix[name + "_pos_0"])
                    kw[name + "_pos_1"] = tile_pos1(suffix[name + "_pos_1"])
                    if suffix.get(name + "_idx") is not None:
                        kw[name + "_idx"] = tile_scalar(suffix[name + "_idx"])
        if suffix.get("mass_values") is not None:
            kw["mass_values"] = tile_scalar(suffix["mass_values"])

        physics_mask = None
        if suffix.get("physics_position_mask") is not None:
            physics_mask = _to_dev(suffix["physics_position_mask"]).repeat(B).unsqueeze(0)
        return kw, physics_mask

    @staticmethod
    def _expand_cache(cache: DynamicCache, batch_size: int) -> DynamicCache:
        """Wrap a batch=1 DynamicCache into a SharedPrefixDynamicCache.

        Sampling at large prefix length used to OOM here: the original
        path called ``.expand(B, ...).contiguous()`` per layer, which
        eagerly materialised a per-layer ``(B, H_kv, P, d)`` tensor on
        GPU. With ``n_layers=24, B=10000, P=1000`` that's ~120 GB of
        cache memory persistent for the whole generation loop.

        The shared-prefix cache holds the prefix as ``(1, H_kv, P, d)``
        per layer (reference, no copy), grows a per-batch suffix
        ``(B, H_kv, t, d)`` per layer, and materialises the joined
        K/V only inside each attention call (transient, freed before
        the next layer runs). Numerically equivalent to the eager
        path under FA-deterministic. ``batch_size`` is consumed by the
        per-step ``key_states`` shape passed to ``update``, not at
        cache-construction time, so it isn't passed here.

        See ``src/networks/shared_prefix_cache.py``.
        """
        from src.networks.shared_prefix_cache import SharedPrefixDynamicCache
        return SharedPrefixDynamicCache(cache)

    @torch.inference_mode()
    def sample(
        self,
        shape,
        device,
        dtype: torch.dtype,
        sampling_ctx: dict,
        **kwargs,
    ) -> torch.FloatTensor:
        """Autoregressively generate particle momenta using CFM + KV-cached transformer.

        For each particle p in [0, n_particles):
          1. Sample base noise x0[:, p] from the coordinate system's prior.
          2. Solve the ODE dx/dt = v_theta(x_t, t | cond) from t=0 to t=1
             using the CFM head's ODE solver, conditioned on cond_next.
          3. Feed the generated momentum back into the transformer (single-
             token step) to extend the KV cache and produce cond_next for
             the next particle.

        Args:
            shape:        (batch_size, n_particles, output_dim)
            sampling_ctx: dict returned by prepare_sampling() with prefix KV
                          cache, pre-allocated tensors, and per-particle data.

        Returns:
            events_pred: (batch_size, n_particles, 4) generated 4-momenta.
        """
        batch_size, n_particles, output_dim = shape

        # Draw base samples (noise) from the coordinate system's prior distribution
        x0 = self.coordinates.get_base_samples_pt(
            (batch_size, n_particles, output_dim), device, dtype
        )
        events_pred = torch.zeros(batch_size, n_particles, 4, dtype=dtype, device=device)

        # If output_dim == 3, we predict only 3-vector components and append the
        # on-shell mass afterwards (for particles with known invariant mass).
        predict_3vector = output_dim == 3
        on_shell_logm2_normalized = sampling_ctx.get("on_shell_logm2_normalized", None)

        # Unpack pre-allocated tensors (no allocation here)
        batch_ids = sampling_ctx["batch_ids"]
        step_pos_1 = sampling_ctx["step_pos_1"]
        step_type_idx = sampling_ctx["step_type_idx"]
        step_type_idx_values = sampling_ctx["step_type_idx_values"]
        step_proc_idx = sampling_ctx["step_proc_idx"]
        step_ids_per_particle = sampling_ctx["step_ids_per_particle"]

        from src.networks.replacement import (
            install_position_routing_from_mask,
            clear_position_routing,
        )
        use_train_attn = getattr(self, "_sample_with_train_attn", False)
        if use_train_attn:
            # Layout B: per-particle conditioning is recomputed via the
            # hydragen suffix forward (``_suffix_forward_train_attn``) — no KV
            # cache / prefix_cond. Install the suffix routing mask once
            # (event_start + momenta; all-True for DY).
            past = None
            cond_next = None
            suffix_physics_mask = sampling_ctx["suffix_physics_mask"]
            if suffix_physics_mask is not None:
                install_position_routing_from_mask(
                    self, suffix_physics_mask,
                    expected_shape=(1, int(suffix_physics_mask.shape[-1])),
                )
        else:
            # Default decode: expand the prefix KV cache, seed conditioning
            # from the prefix, install the (B, 1) per-step physics mask.
            past = self._expand_cache(sampling_ctx["prefix_kv"], batch_size)
            cond_next = sampling_ctx["prefix_cond"].expand(batch_size, -1, -1).contiguous()
            step_physics_mask = torch.ones(
                batch_size, 1, dtype=torch.bool, device=device
            )
            install_position_routing_from_mask(
                self, step_physics_mask, expected_shape=(batch_size, 1),
            )
        try:
            # --- Autoregressive particle generation loop ---
            return self._sample_inner_loop(
                n_particles, batch_size, x0, events_pred,
                predict_3vector, on_shell_logm2_normalized, past, cond_next,
                batch_ids, step_pos_1, step_type_idx,
                step_type_idx_values, step_proc_idx, step_ids_per_particle,
                sampling_ctx,
                **kwargs,
            )
        finally:
            clear_position_routing(self)

    @torch.inference_mode()
    def _sample_inner_loop(
        self,
        n_particles: int,
        batch_size: int,
        x0,
        events_pred,
        predict_3vector: bool,
        on_shell_logm2_normalized,
        past,
        cond_next,
        batch_ids,
        step_pos_1,
        step_type_idx,
        step_type_idx_values,
        step_proc_idx,
        step_ids_per_particle,
        sampling_ctx,
        **kwargs,
    ):
        use_train_attn = getattr(self, "_sample_with_train_attn", False)
        for p in range(n_particles):
            if use_train_attn:
                # Layout B: recompute particle p's conditioning through the
                # TRAINING hydragen suffix forward (cond read at the pred for
                # suffix-pos p). Works for p=0 too — event_start is now the
                # first suffix token. ``events_pred[:, :p]`` are filled and
                # ``[:, p:]`` are finite zeros, which the suffix causal mask
                # makes irrelevant to the pred at suffix-pos p.
                cond_next = self._suffix_forward_train_attn(
                    events_pred, p, sampling_ctx,
                ).unsqueeze(1)

            current_noise = x0[:, p : p + 1, :]  # (batch, 1, output_dim)

            # Solve the CFM ODE: transport noise -> momentum, conditioned on cond_next
            next_particle = self.head.sample(current_noise, cond_next, **kwargs)

            # Handle on-shell mass constraint: if predicting only 3-vector,
            # append the known (normalized) log(m^2) as the 4th component.
            # ``on_shell_logm2_normalized`` is a 1-D device tensor — indexing
            # with ``[p]`` returns a 0-D tensor we can broadcast / assign
            # without a GPU->CPU sync (the earlier ``.item()`` call was a
            # blocking sync every particle).
            if predict_3vector and on_shell_logm2_normalized is not None:
                logm2_col = on_shell_logm2_normalized[p].view(1, 1, 1).expand(
                    batch_size, 1, 1
                )
                next_particle = torch.cat([next_particle, logm2_col], dim=-1)
            elif (
                not predict_3vector
                and on_shell_logm2_normalized is not None
            ):
                # 4-vector mode: overwrite mass dim with correct normalized on-shell logm2
                next_particle[:, 0, 3] = on_shell_logm2_normalized[p]

            # Wrap periodic coordinates (e.g. azimuthal angle phi) back to valid range
            next_particle = self.coordinates.handle_periodicity_pt(next_particle)
            events_pred[:, p : p + 1, :] = next_particle

            # Default decode only: feed the generated momentum back to extend
            # the KV cache and produce particle p+1's conditioning. (Layout B
            # recomputes conditioning at the TOP of the loop instead, so this
            # whole block is skipped when the flag is on.)
            if (not use_train_attn) and p < n_particles - 1:
                # Use actual particle type ID from static_input, not sequential index p.
                # ``fill_`` accepts a 0-D tensor directly, avoiding the per-particle
                # GPU->CPU sync that the ``int(...item())`` path forced.
                if step_type_idx_values is not None:
                    step_type_idx.fill_(step_type_idx_values[p])
                else:
                    step_type_idx.fill_(p)

                # Single-token forward step: feed the generated momentum back into
                # the transformer to extend the KV cache and get the conditioning
                # hidden state for the next particle.
                step_out = self(
                    input_ids=step_ids_per_particle[p],
                    momenta_pos_0=batch_ids,
                    momenta_pos_1=step_pos_1,
                    pred_pos_0=batch_ids,
                    pred_pos_1=step_pos_1,
                    momenta=next_particle,
                    past_key_values=past,
                    use_cache=True,
                    # proc: only inject at momentum tokens if trained that way;
                    # for add_process_token_to_momentum_token=False, proc lives only
                    # in the prefix (at event_start) — do not re-inject here.
                    proc_idx=step_proc_idx,
                    proc_pos_0=batch_ids if step_proc_idx is not None else None,
                    proc_pos_1=step_pos_1 if step_proc_idx is not None else None,
                    type_idx=step_type_idx,
                    type_pos_0=batch_ids,
                    type_pos_1=step_pos_1,
                    # Note: special token kwargs (event_start) are NOT
                    # passed here — they live in the prefix, not in per-particle steps.
                )
                past = step_out["past_key_values"]
                cond_next = step_out["cond_states"].unsqueeze(1)

        return events_pred

    @torch.inference_mode()
    def _suffix_forward_train_attn(self, events_pred, target_p, sampling_ctx):
        """Layout B: conditioning for particle ``target_p`` via the TRAINING
        hydragen prefix-attention path.

        Runs the FULL suffix ``[event_start, p0, p1, …]`` (S tokens, pre-tiled
        to the packed ``(1, B*S)`` batch in ``prepare_sampling`` /
        ``_tile_suffix_template``) attending to the cached text prefix through
        the same hydragen kernel training/test-MSE use, and reads the
        conditioning at the pred for suffix-pos ``target_p``. Momenta for
        not-yet-generated particles are left at finite zero (``events_pred``
        zero-init); the suffix causal mask (``_hydragen_inner`` triu) makes
        them irrelevant to the pred at ``target_p`` — so this is correct even
        with the later slots unfilled. Makes EVERY particle's conditioning
        (including particle 0 = e⁺, whose pred sits at ``event_start``)
        bit-consistent with training, unlike the prefix-side flash decode
        Layout A used for particle 0.

        Runs under the same ``inference_mode`` as the test-MSE forward, which
        already exercises this hydragen path. The (1, B*S) routing mask is
        installed once in :meth:`sample`, not here.

        Args:
            events_pred: ``(B, n_particles, 4)`` 4-momenta; ``[:, :target_p]``
                filled, ``[:, target_p:]`` finite zeros.
            target_p: particle index whose conditioning to read (pred at
                suffix-pos ``target_p``).
            sampling_ctx: ``prepare_sampling`` dict (Layout B keys
                ``prefix_k_shared``/``prefix_v_shared``/``shared_prefix_P``/
                ``suffix_S``/``suffix_kwargs``).
        Returns:
            ``(B, cond_dim)`` conditioning for particle ``target_p``.
        """
        device = events_pred.device
        B, n_particles, _ = events_pred.shape
        S = int(sampling_ctx["suffix_S"])
        P = int(sampling_ctx["shared_prefix_P"])
        # Number of momentum INPUT slots in the suffix. With
        # ``strip_last_event_token`` (variable-length parton procs) the last
        # particle is predicted but never an input, so M = n_particles - 1; for
        # DY (no strip) M = n_particles. Feed only the first M particles' momenta
        # — the last (n_particles - M) are predicted-only and have no input slot;
        # their conditioning is read at their pred position, which still exists.
        M = int(sampling_ctx["suffix_n_momenta"])
        kw = sampling_ctx["suffix_kwargs"]

        # Momenta at the M input momentum slots, event-major (matches the
        # collate's ``torch.cat([ev[:-1] ...])`` packing and the tiled
        # ``momenta_pos``). Ungenerated later slots stay finite-zero and are
        # causally masked by the suffix triu.
        momenta = events_pred[:, :M, :].reshape(B * M, 4).unsqueeze(0)
        batch_ids = torch.arange(B, device=device, dtype=torch.long)

        out = self(
            **kw,                                     # input_ids, position_ids,
                                                      # momenta_pos, proc/type/mass,
                                                      # event_start special-token positions
            momenta=momenta,
            pred_pos_0=torch.zeros(B, dtype=torch.long, device=device),
            pred_pos_1=batch_ids * S + int(target_p),   # pred at suffix-pos target_p
            cache_position=kw["position_ids"].squeeze(0),
            past_key_values=None,
            use_cache=False,
            # ---- hydragen prefix-attention markers: route through
            # _prefix_packed_flash_attention_forward's split branch with the
            # cached text-prefix supplied as a shared (P, H_kv, d). ----
            prefix_k_shared=sampling_ctx["prefix_k_shared"],
            prefix_v_shared=sampling_ctx["prefix_v_shared"],
            use_split_attention=True,
            shared_prefix_B=B,
            shared_prefix_P=P,
            shared_prefix_S=S,
            prefix_attention_kernel=getattr(
                self, "_sample_prefix_attention_kernel", "hydragen_dq_triton"
            ),
        )
        return out["cond_states"]      # (B, cond_dim)
