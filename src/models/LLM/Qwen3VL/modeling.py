"""
Core model definition for the Qwen3-VL event generator.

This module defines the three model classes that make up the JetLLM Qwen3-VL
backend:

* ``Qwen3VLTextModelMod`` -- a modified ``Qwen3VLTextModel`` that replaces
  the standard forward pass with one suited for physics event generation.
  Instead of predicting next-token logits over a vocabulary, it:

  1. Injects **process-type** and **particle-type** embeddings into the
     hidden-state sequence (via learned one-hot vector embeddings).
  2. Injects **special-token embeddings** (
     ``<|event_start|>``) at their designated positions.
  3. Optionally merges **deepstack visual features** from the vision
     encoder into the first *N* transformer layers (the "deepstack"
     mechanism lets image information influence early layers).
  4. Extracts hidden states at **prediction positions** (one per output
     particle) and projects them through a linear layer (``cond_proj``)
     to produce conditioning vectors for the CFM head.
  5. Runs the **CFM head** (``AdaLNCFMHead``) to compute the flow-matching
     loss or, at inference time, to return the conditioning vectors for
     ODE sampling.

* ``Qwen3VLModelMod`` -- thin wrapper around ``Qwen3VLModel`` that wires
  in ``Qwen3VLTextModelMod`` as the language model and optionally builds
  the pretrained ViT vision encoder from the checkpoint config.

* ``EventGeneratorQwen3VL`` -- the top-level model that adds the custom
  embedding layers, the CFM head, and the autoregressive sampling loop.

**How the vision-language model is repurposed for physics:**

The pretrained Qwen3-VL transformer was designed for image/video QA, but
here its sequence-modelling capacity is reused for particle-physics event
generation.  The "image" input is a rasterised **Feynman diagram** that
encodes the topology of the scattering process.  The vision encoder
converts the diagram into patch embeddings that are scattered into the
text sequence at ``image_token_id`` positions, giving the transformer
access to the process topology.  The "text" part of the sequence carries
continuous **4-momentum embeddings** instead of discrete word tokens,
enabling the model to condition each particle's kinematics on the full
event history.

**Frozen vs. trainable parameters** are configured externally (the
training harness typically freezes the pretrained layers and only trains
the custom embeddings, ``cond_proj``, and the CFM head).
"""

import inspect
from typing import Optional, Unpack

import torch
from torch import nn

from transformers.cache_utils import DynamicCache
from transformers.generation.utils import GenerationMixin
from transformers.cache_utils import Cache
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.utils.generic import TransformersKwargs

from src.utils.logger import LOGGER

try:
    from flash_attn import flash_attn_func
    _flash_supports_window_size = "window_size" in list(inspect.signature(flash_attn_func).parameters)
    LOGGER.info(f"FlashAttention successfully imported. Window size support: {_flash_supports_window_size}")
except ImportError:
    LOGGER.info("FlashAttention not installed.")

from src.models.base_config import EventGenerationConfig
from src.models.LLM.Qwen3VL.configuration import ConfigQwen3VL
from src.networks.base_modules.token_embd import TokenEmbd
from src.models.LLM.embedding import AlphaSTokenEmbedding, MomentumEmbedding, OneHotVectorEmbedding
from src.models.LLM.mass_adapter import MassAdapter
from src.models.LLM.particle_adapter import ParticleAdapter
from src.networks.diagram_encoder import DiagramEncoder
from src.networks.adacfm import AdaLNCFMHead
from src.networks.amplitude_head import AmplitudeHead
from src.networks.multi_noise_cfm import multi_noise_cfm_loss
from transformers import (
    Qwen3VLModel,
    Qwen3VLTextModel,
    Qwen3VLVisionModel,
)
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import BaseModelOutputWithDeepstackFeatures

from src.models.LLM.utils.packed_flash_attention import (
    register_custom_flash_attention,
    register_packed_flash_attention,
)


class Qwen3VLTextModelMod(Qwen3VLTextModel):
    """Modified Qwen3-VL text model for physics event generation.

    Replaces the standard causal-LM forward pass with a pipeline that:

    1. Adds **process** and **particle-type** embeddings to the hidden
       states (via ``parent_VL_model.process_embedding`` and
       ``parent_VL_model.type_embedding``).
    2. Inserts **special-token embeddings** at designated positions.
    3. Runs the transformer decoder layers, optionally injecting
       **deepstack visual features** (from the Feynman-diagram image
       encoder) into the first *N* layers.
    4. Extracts hidden states at the **prediction positions** (one per
       output particle), projects them to CFM conditioning vectors, and
       computes the flow-matching loss via the CFM head.

    The method receives a ``parent_VL_model`` reference (the top-level
    ``EventGeneratorQwen3VL``) so it can access the custom embeddings and
    the head without duplicating them.
    """

    def forward(
        self,
        parent_VL_model,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        input_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        # -- Physics-specific arguments --
        momenta_pos_0: Optional[torch.LongTensor] = None,   # Batch indices for momentum tokens
        momenta_pos_1: Optional[torch.LongTensor] = None,   # Sequence indices for momentum tokens
        pred_pos_0: Optional[torch.LongTensor] = None,      # Batch indices for prediction positions
        pred_pos_1: Optional[torch.LongTensor] = None,      # Sequence indices for prediction positions
        proc_idx: Optional[torch.LongTensor] = None,        # Process class indices (one-hot encoded)
        proc_pos_0: Optional[torch.LongTensor] = None,
        proc_pos_1: Optional[torch.LongTensor] = None,
        type_idx: Optional[torch.LongTensor] = None,        # Particle type indices
        type_pos_0: Optional[torch.LongTensor] = None,
        type_pos_1: Optional[torch.LongTensor] = None,
        # Diagram-token per_diagram mode: one entry per <|diagram|> slot in the prompt.
        diag_pos_0: Optional[torch.LongTensor] = None,
        diag_pos_1: Optional[torch.LongTensor] = None,
        diag_subidx: Optional[torch.LongTensor] = None,
        diag_proc_idx: Optional[torch.LongTensor] = None,
        mass_values: Optional[torch.FloatTensor] = None,    # Continuous scalar per proc_pos entry (mass adapter)
        cfm_labels: Optional[torch.FloatTensor] = None,     # Target velocity field for CFM loss
        xt: Optional[torch.FloatTensor] = None,             # Noised sample x_t on the flow path
        t: Optional[torch.FloatTensor] = None,              # Flow-matching time parameter in [0,1]
        cfm_target: Optional[torch.FloatTensor] = None,     # Raw CFM target (post phi-aug); kept for downstream uses
        xt_stack: Optional[torch.FloatTensor] = None,       # (k, N, D) pre-drawn multi-noise states
        t_stack: Optional[torch.FloatTensor] = None,        # (k, N, 1) pre-drawn multi-noise times
        cfm_labels_stack: Optional[torch.FloatTensor] = None,  # (k, N, D) pre-drawn multi-noise labels
        visual_pos_masks: Optional[torch.Tensor] = None,    # Boolean mask: True at image token positions
        deepstack_visual_embeds: Optional[list[torch.Tensor]] = None,  # Per-layer visual features
        return_backbone_only: bool = False,                 # Return pre-norm momentum_states for caching
        # -- Amplitude regression (AmplitudeHead only) --
        amp_target: Optional[torch.FloatTensor] = None,     # (B,) standardised log|M|^2 per event
        momenta_event_idx: Optional[torch.LongTensor] = None,  # event of each momentum slot
        has_momenta: bool = True,                           # False for a prompt-only (prefix-cache) forward
        log_alpha_s: Optional[torch.FloatTensor] = None,    # (B,) standardised log alpha_s (alpha_s token)
        **kwargs: Unpack[TransformersKwargs],
    ):
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        # -----------------------------------------------------------------
        # Step 1: Inject physics-specific embeddings into the hidden states.
        # When the model is NOT using a natural-language user prompt
        # (use_usr_prompt=False), we add:
        #   - Process embedding: tells the model which scattering process
        #     (e.g. pp -> ttbar) this event belongs to.
        #   - Particle-type embedding: tells the model the identity of each
        #     particle in the sequence (e.g. top quark, gluon, ...).
        # These are additive one-hot vector embeddings scattered at the
        # designated positions.
        # -----------------------------------------------------------------
        if not parent_VL_model.exp_config.use_usr_prompt:
            mass_skip = getattr(parent_VL_model, "_mass_adapter_replaces_process", False)
            diag_skip = getattr(parent_VL_model, "_diagram_replaces_process", False)
            if not (mass_skip or diag_skip):
                inputs_embeds = parent_VL_model.process_embedding(
                    inputs_embeds=inputs_embeds,
                    idx=proc_idx,
                    positions=(proc_pos_0, proc_pos_1),
                )

            if parent_VL_model.exp_config.onehot_type_vectors:     # amplitude.onehot_type_vectors (one-hot without type vectors): false: process vector only
                inputs_embeds = parent_VL_model.type_embedding(
                    inputs_embeds=inputs_embeds,
                    idx=type_idx,
                    positions=(type_pos_0, type_pos_1),
                )
        elif parent_VL_model.exp_config.type_vectors and has_momenta:
            # amplitude.type_vectors (type vectors for text encodings): a prompt
            # encoding gets the one-hot encoding's particle-type vector e_a at every momentum slot
            # (incoming and outgoing; type_pos = momenta_pos, type_idx = particles.json id), not the
            # process vector. The special-token write below touches <|event_start|> only, not these
            # slots. A prompt-only forward (building the prefix-KV cache) has no slot.
            # type_embedding returns its input unchanged without positions: refuse; one type per slot
            if type_idx is None or type_pos_0 is None or type_pos_1 is None:
                raise ValueError("type_vectors: the batch has no type_idx / type_pos_0 / type_pos_1")
            if momenta_pos_1 is None or type_idx.numel() != momenta_pos_1.numel():
                raise ValueError("type_vectors: type_idx must align with the momentum slots")
            inputs_embeds = parent_VL_model.type_embedding(
                inputs_embeds=inputs_embeds,
                idx=type_idx,
                positions=(type_pos_0, type_pos_1),
            )

        # Cast to the transformer's working dtype if the embedding layer
        # uses a different precision (e.g. float32 embeddings with bfloat16
        # transformer body).
        if parent_VL_model.particle_embedding_dtype != parent_VL_model.base_dtype:
            inputs_embeds = inputs_embeds.to(parent_VL_model.base_dtype)

        # -----------------------------------------------------------------
        # Step 2: Scatter learned special-token embeddings into the sequence.
        # Each special token (e.g. <|event_start|>) has a
        # learned embedding vector (``TokenEmbd``) that replaces whatever
        # the text embedding layer produced at that position.  The position
        # indices are passed through ``**kwargs`` as ``<name>_pos_0`` and
        # ``<name>_pos_1``.
        # -----------------------------------------------------------------
        if kwargs:
            for (
                special_token,
                pos_args,
            ) in parent_VL_model.special_token_pos_args.items():
                key0, key1 = pos_args
                if key0 in kwargs:
                    special_token_pos0 = kwargs[key0]
                    special_token_pos1 = kwargs[key1]
                    # Broadcast the single learned embedding to every
                    # occurrence in the batch and write it in-place (with
                    # the alpha_s token, plus w z(log alpha_s) per event at
                    # <|event_start|>).
                    vals = parent_VL_model._special_token_values(
                        special_token, special_token_pos0.size(0), log_alpha_s
                    ).to(
                        device=inputs_embeds.device, dtype=inputs_embeds.dtype
                    )
                    inputs_embeds = inputs_embeds.index_put(
                        (special_token_pos0, special_token_pos1),
                        vals,
                        accumulate=False,
                    )

        # Mass adapter must run *after* the special-token scatter because
        # the scatter uses ``accumulate=False`` at event_start and would
        # otherwise wipe the mass embedding. (Note: Qwen3VL's ordering of
        # process/type vs. special_tokens is reversed relative to Qwen2
        # — that's a pre-existing asymmetry; we match the Qwen2 *intent*
        # here by injecting the mass embedding on top of the
        # special-token embedding.)
        if getattr(parent_VL_model, "mass_adapter", None) is not None:
            inputs_embeds = parent_VL_model.mass_adapter(
                inputs_embeds=inputs_embeds,
                mass_values=mass_values,
                positions=(proc_pos_0, proc_pos_1),
            )

        # Diagram-token: pooled mode co-locates at proc_pos_*; per_diagram
        # mode injects per-diagram CLS readouts at D_count(p) distinct
        # <|diagram|> slots.
        _diag_enc = getattr(parent_VL_model, "diagram_encoder", None)
        if _diag_enc is not None:
            if _diag_enc.mode in ("pooled", "pooled_external"):
                inputs_embeds = _diag_enc(
                    inputs_embeds=inputs_embeds,
                    idx=proc_idx,
                    positions=(proc_pos_0, proc_pos_1),
                )
            else:  # per_diagram
                inputs_embeds = _diag_enc(
                    inputs_embeds=inputs_embeds,
                    idx=diag_proc_idx,
                    positions=(diag_pos_0, diag_pos_1),
                    sub_idx=diag_subidx,
                )

        if cache_position is None:
            past_seen_tokens = (
                past_key_values.get_seq_length() if past_key_values is not None else 0
            )
            cache_position = torch.arange(
                past_seen_tokens,
                past_seen_tokens + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        # No explicit causal mask: FlashAttention (or SDPA) handles
        # causality internally, and Qwen3-VL does not use a 4D mask.
        causal_mask = None

        hidden_states = inputs_embeds

        # Qwen3-VL uses *3D* position_ids with shape (3, batch, seq_len),
        # encoding (temporal, height, width) for multi-modal RoPE.  When
        # the caller provides a simpler 1D/2D tensor (pure text or during
        # autoregressive step decoding) we expand it to the expected shape
        # by replicating the same position along all three axes.
        if (parent_VL_model._amplitude_head and position_ids.dim() == 2
                and position_ids.shape[-1] == hidden_states.shape[1]):
            # Amplitude path: keep the given positions (copied to all three
            # axes). On the prefix-cached path the suffix is packed with the
            # prompt K/V attached in the attention, not in past_key_values, so
            # the count below would place event b's tokens at packed offsets
            # instead of after its own prompt (P_b + s, as the collate emits).
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
        elif position_ids.dim() <= 2:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            pos = torch.arange(past_seen_tokens, past_seen_tokens + hidden_states.shape[1], device=hidden_states.device)
            position_ids = pos.view(1, 1, -1).expand(3, hidden_states.shape[0], -1)

        # Compute Rotary Position Embeddings (RoPE) from the 3D position_ids.
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # The decoder layers expect a 2D text_position_ids (batch, seq_len)
        # for building attention bias / position-dependent masks.
        text_position_ids = position_ids[0]

        # -----------------------------------------------------------------
        # Step 3: Run transformer decoder layers.
        # After each of the first N layers (where N = number of deepstack
        # features from the vision encoder), the deepstack visual embeddings
        # are additively fused into the hidden states at image-token
        # positions.  This gives early layers direct access to visual
        # information from the Feynman-diagram image.
        # -----------------------------------------------------------------
        
        # -----------------------------------------------------------------
        # Step 3: Run transformer decoder layers.
        # -----------------------------------------------------------------
        
        # Gradient checkpointing is incompatible with HF autoregressive KV caching.
        if self.gradient_checkpointing and self.training:
            use_cache = False
            
            # Replacement checkpointing anchor. Force gradients on to bridge the frozen embeddings.
            if not hidden_states.requires_grad:
                hidden_states.requires_grad_(True)

        all_self_attns = () if output_attentions else None
        
        for i_layer, decoder_layer in enumerate(self.layers):
            
            if self.gradient_checkpointing and self.training:
                # use_reentrant=True strictly rejects kwargs.
                # We wrap the layer in a closure to sneak the kwargs past the checkpoint engine.
                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        return module(
                            *inputs,
                            attention_mask=causal_mask,
                            position_embeddings=position_embeddings,
                            position_ids=text_position_ids,
                            past_key_values=past_key_values,
                            output_attentions=output_attentions,
                            use_cache=use_cache,
                            cache_position=cache_position,
                            **kwargs,
                        )
                    return custom_forward

                layer_outputs = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(decoder_layer),
                    hidden_states,
                    use_reentrant=True,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_embeddings=position_embeddings,
                    position_ids=text_position_ids,
                    past_key_values=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    **kwargs,
                )

            if type(layer_outputs) is tuple:
                hidden_states = layer_outputs[0]
            else:
                hidden_states = layer_outputs

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

            # Add visual features to the hidden states of first several layers
            if deepstack_visual_embeds is not None and i_layer in range(
                len(deepstack_visual_embeds)
            ):
                hidden_states = self._deepstack_process(
                    hidden_states,
                    visual_pos_masks,
                    deepstack_visual_embeds[i_layer],
                )

        # Amplitude regression (exp_type=amplitude): read out every momentum
        # slot instead of the pred positions; one prediction per event. The
        # final norm is applied after extraction, in the head dtype, as in
        # Qwen2 (norming the bf16 stream here would round the head input).
        if parent_VL_model._amplitude_head:
            if not has_momenta:
                # Prompt-only forward (build_prefix_kv_cache): the decoder layers
                # above have filled past_key_values in place; no slot to read out.
                if amp_target is not None or momenta_event_idx is not None:
                    raise ValueError("amplitude targets given without momenta")
                return {"loss": None, "prediction": None, "cond_states": None,
                        "past_key_values": past_key_values if use_cache else None}
            return parent_VL_model._amplitude_forward(
                hidden_states, momenta_pos_0, momenta_pos_1,
                amp_target, momenta_event_idx, return_backbone_only)

        # Final RMS-norm before extracting conditioning vectors.
        hidden_states = self.norm(hidden_states)

        # -----------------------------------------------------------------
        # Step 4: Extract hidden states at the *prediction positions*.
        # Each prediction position corresponds to one output particle
        # whose 4-momentum will be generated by the CFM head.
        # -----------------------------------------------------------------
        momentum_states = hidden_states[pred_pos_0, pred_pos_1]

        # Sever the autograd graph when nothing upstream needs a gradient.
        # ``_backbone_frozen`` is True iff every upstream module (layers
        # including any replacement copies, rotary_emb, embed_tokens, the
        # custom embedding modules and the vision tower) has
        # ``requires_grad=False``; see
        # :func:`src.utils.helpers._any_upstream_param_trainable` for the
        # exact condition. During a replacement phase the replacement copies
        # *do* need a gradient, so the flag is False and we must NOT detach here —
        # otherwise loss → head → cond_proj → momentum_states stops at
        # the detach and no replacement / embedding gradient ever flows.
        if getattr(parent_VL_model, "_backbone_frozen", False):
            momentum_states = momentum_states.detach()

        # Caller wants the pre-projection momentum_states (already post-norm
        # for Qwen3VL since the norm runs *before* extraction here).
        if return_backbone_only:
            return momentum_states

        # Cast to the head's working dtype if different from the backbone.
        if parent_VL_model.base_dtype != parent_VL_model.head_dtype:
            momentum_states = momentum_states.to(parent_VL_model.head_dtype)

        # Project from transformer hidden_size to the CFM head's cond_dim.
        cond_states = parent_VL_model.cond_proj(momentum_states)

        # -----------------------------------------------------------------
        # Step 5: Compute the CFM loss (training) or skip (inference).
        # Autocast is disabled here to ensure the head runs in the exact
        # dtype configured by set_multi_dtype (typically float32 for
        # numerical stability of the ODE velocity field).
        # -----------------------------------------------------------------
        full_k = int(getattr(parent_VL_model, "_full_noise_repeats", 1))
        full_chunk = int(getattr(parent_VL_model, "_full_noise_chunk", 8))
        with torch.autocast(enabled=False, device_type="cuda"):
            if full_k > 1 and xt_stack is not None:
                xt_stack_cast = xt_stack.to(
                    device=cond_states.device, dtype=parent_VL_model.head_dtype
                )
                t_stack_cast = t_stack.to(
                    device=cond_states.device, dtype=parent_VL_model.head_dtype
                )
                cfm_labels_stack_cast = cfm_labels_stack.to(
                    device=cond_states.device, dtype=parent_VL_model.head_dtype
                )
                # Optionally use a torch.compile-d head for the chunked
                # replay (lazily compiled + cached; shares params with the
                # eager head; sampling keeps eager).
                head_for_loss = parent_VL_model.head
                if getattr(parent_VL_model, "_compile_cfm_head", False):
                    if getattr(parent_VL_model, "_compiled_cfm_head", None) is None:
                        # Store un-registered (see Qwen2 modeling): keeps the compiled
                        # head out of state_dict so it can't duplicate head.*.
                        object.__setattr__(
                            parent_VL_model, "_compiled_cfm_head",
                            torch.compile(parent_VL_model.head, dynamic=True),
                        )
                    head_for_loss = parent_VL_model._compiled_cfm_head
                batch_loss = multi_noise_cfm_loss(
                    cond_states,
                    xt_stack_cast,
                    t_stack_cast,
                    cfm_labels_stack_cast,
                    head_for_loss,
                    full_k,
                    chunk_size=full_chunk,
                )
            elif cfm_labels is None:
                # Inference mode: no loss, just return conditioning vectors.
                batch_loss = None
            else:
                cfm_labels = cfm_labels.to(device=cond_states.device, dtype=parent_VL_model.head_dtype)
                xt = xt.to(device=cond_states.device, dtype=parent_VL_model.head_dtype)
                t = t.to(device=cond_states.device, dtype=parent_VL_model.head_dtype)
                # head(xt, cond, t, target) returns {"loss": MSE between
                # predicted and target velocity field v(x_t, t | cond)}.
                batch_loss = parent_VL_model.head(xt, cond_states, t, cfm_labels)["loss"]

        return CausalLMOutputWithPast(
            loss=batch_loss,
            logits=cond_states,
            past_key_values=past_key_values if use_cache else None,
        )


class Qwen3VLModelMod(Qwen3VLModel):
    """Modified Qwen3VLModel that uses ``Qwen3VLTextModelMod`` as language model.

    Accepts a ``ConfigQwen3VL`` (which acts as both the top-level and text
    config) with an optional ``vision_config`` sub-config for the ViT-based
    vision encoder.

    The vision encoder processes Feynman-diagram images and produces:
    * ``pooler_output`` -- patch embeddings scattered into the text sequence
      at ``image_token_id`` positions.
    * ``deepstack_features`` -- intermediate ViT features that are injected
      into the first *N* transformer decoder layers.
    """

    def __init__(self, config: ConfigQwen3VL):
        # Skip Qwen3VLModel.__init__ to avoid it re-creating the language
        # model with the standard class; call the grandparent (PreTrainedModel)
        # directly.
        super(Qwen3VLModel, self).__init__(config)

        # Build the ViT vision encoder only when a vision_config is present
        # (i.e. when using Feynman-diagram image inputs).
        vision_cfg = config.vision_config
        if vision_cfg is not None:
            if isinstance(vision_cfg, dict):
                vision_cfg = Qwen3VLVisionConfig(**vision_cfg)
            self.visual = Qwen3VLVisionModel._from_config(vision_cfg)
        else:
            self.visual = None

        # Use ConfigQwen3VL itself as the text config -- it already carries
        # all transformer hyper-parameters (hidden_size, num_layers, ...).
        self.language_model = Qwen3VLTextModelMod(config)
        self.rope_deltas = None
        self.post_init()


class EventGeneratorQwen3VL(Qwen3VLModelMod, GenerationMixin):
    """Top-level Qwen3-VL event generator: backbone + embeddings + CFM head.

    This class composes:

    * The **Qwen3-VL backbone** (``Qwen3VLModelMod``), which includes the
      pretrained causal transformer and (optionally) the ViT vision encoder
      for Feynman-diagram images.
    * **Custom embedding layers** that map continuous particle momenta and
      discrete physics labels into the transformer's hidden space:

      - ``momentum_embedding`` -- projects 4-momenta to ``hidden_size`` and
        shares the token embedding matrix (``embed_tokens``) with the
        pretrained LLM so that text tokens and momentum tokens live in the
        same representation space.
      - ``process_embedding`` -- one-hot vector embedding that identifies
        the scattering process (e.g. pp -> ttbar vs. pp -> ZZ).
      - ``type_embedding`` -- one-hot vector embedding that identifies each
        particle type in the event.

    * A **conditioning projection** (``cond_proj``) that maps transformer
      hidden states to the CFM head's conditioning dimension.
    * The **CFM head** (``AdaLNCFMHead``), an adaptive-LayerNorm MLP that
      predicts the velocity field v(x_t, t | cond) for Conditional Flow
      Matching.

    At training time the model takes a batch of events, noises the target
    momenta along a linear flow path, and regresses the velocity field.
    At inference time ``prepare_sampling`` + ``sample`` run an autoregressive
    loop where each particle's conditioning is obtained from a cached prefix
    forward pass and an ODE integrator in the CFM head generates the
    momentum.
    """
    config_class = ConfigQwen3VL

    # Replacement-modules presets. Resolved by
    # ``src.networks.replacement.resolve_replacement_target_modules``.
    # Norm leaves include the per-attention ``q_norm`` / ``k_norm``
    # (Qwen3 architecture-specific) in addition to the per-decoder-layer
    # RMSNorms. The post-backbone ``language_model.norm`` is excluded
    # because it lives in the downstream allowlist.
    REPLACEMENT_TARGET_PRESETS: dict[str, tuple[str, ...]] = {
        "linear_only": (
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ),
        "norm_only": (
            "input_layernorm", "post_attention_layernorm",
            "q_norm", "k_norm",
        ),
        "all": (
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
            "input_layernorm", "post_attention_layernorm",
            "q_norm", "k_norm",
        ),
        "none": (),
    }

    # Leaves whose input is per-head ``(B, S, num_heads, head_dim)``
    # rather than per-token ``(B, S, hidden)``. The replacement wrapper
    # uses this set to pick ``routing_kind="per_head"`` for these
    # leaves, so the gather/scatter routes by sequence position only
    # (every head of a position lands on the same branch). All other
    # leaves default to ``routing_kind="flat"``. See
    # ``transformers/models/qwen3_vl/modeling_qwen3_vl.py`` lines
    # 471-472 for the call sites that establish the per-head shape.
    REPLACEMENT_PER_HEAD_LEAVES: tuple[str, ...] = ("q_norm", "k_norm")

    def __init__(self, config: ConfigQwen3VL, head, **kwargs):
        Qwen3VLModelMod.__init__(self, config)

        self.exp_config: EventGenerationConfig = config.exp_config

        self.vocab_size = config.vocab_size

        # --- Custom embedding layers for physics inputs ---

        # MomentumEmbedding: learned linear projection from 4-momenta into
        # hidden space. Text-token embeddings are computed separately via
        # self.embed_tokens (tied to language_model.embed_tokens) and passed
        # to momentum_embedding which overwrites the momentum slot positions.
        # This separation lets replacement phases freeze embed_tokens independently
        # of the (trainable) momentum projection.
        self.momentum_embedding: MomentumEmbedding = MomentumEmbedding(
            config, self.exp_config, **kwargs
        )

        # Process embedding: additive one-hot embedding that encodes which
        # physics scattering process this event belongs to.
        self.process_embedding: OneHotVectorEmbedding = OneHotVectorEmbedding(
            num_classes=self.exp_config.vector_embedding_config.num_processes,
            hidden_size=config.hidden_size
        )

        # Particle-type embedding: additive one-hot embedding that encodes
        # the identity of each final-state particle (top, W, gluon, ...).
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

        # Diagram-token encoder: optional per-process Feynman-diagram conditioning.
        # Co-located with the process token at the proc_pos_* slot
        # (additive via index_put(accumulate=True)). See
        # the diagram-token note.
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

        # Particle adapter (amplitude experiment): quantum numbers per momentum
        # slot, as in Qwen2. Built before post_init so its layers get the HF init.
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

        # --- CFM head and conditioning projection ---
        self.head: AdaLNCFMHead = head
        # Linear projection: transformer hidden_size -> CFM conditioning dim.
        self.cond_proj = nn.Linear(config.hidden_size, self.head.cond_dim)
        # Amplitude experiment: the head regresses log|M|^2 per event from the
        # momentum slots (see _amplitude_forward) instead of CFM per particle.
        self._amplitude_head: bool = isinstance(head, AmplitudeHead)
        if self.particle_adapter is not None and not self._amplitude_head:
            raise ValueError("particle_adapter is part of the amplitude experiment (AmplitudeHead); "
                             "its slot flags come from the amplitude collate")

        # --- Learned embeddings for special tokens ---
        # Each special token gets its own ``TokenEmbd`` parameter so its
        # representation is decoupled from the pretrained vocabulary.
        self.special_token_embds = nn.ModuleDict({
            tok["name"]: TokenEmbd([1, config.hidden_size])
            for tok in self.exp_config.special_token
        })
        self.special_token_id = {
            tok["name"]: tok["token_id"] for tok in self.exp_config.special_token
        }
        # Map each special token name to the kwargs keys that carry its
        # (batch_idx, seq_idx) positions during forward().
        self.special_token_pos_args = {
            tok["name"]: [tok["name"] + "_pos_0", tok["name"] + "_pos_1"]
            for tok in self.exp_config.special_token
        }

        # --- Mixed-precision dtype bookkeeping ---
        # set_multi_dtype() can later assign different dtypes to the
        # embedding layer, the transformer body, and the CFM head.
        self.particle_embedding_dtype = self.dtype
        self.base_dtype = self.dtype
        self.head_dtype = self.dtype

        self.post_init()
        self.head.post_init()

        # alpha_s token (amplitude experiment, amplitude.alpha_s_input=event_token):
        # log alpha_s of the event added to the <|event_start|> vector, e = b + w z,
        # as in Qwen2. Built after post_init so w keeps its own start (AlphaSTokenEmbedding).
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
        # amplitude.onehot_process_vector (species only): Qwen2 only (no one-hot
        # Qwen3-VL run); refused here rather than an untested path
        if not getattr(self.exp_config, "onehot_process_vector", True):
            raise NotImplementedError("onehot_process_vector=false (species only) is implemented for the "
                                      "Qwen2 backbone only")

        # Set to True by ``freeze_backbone()``. The text-model forward checks
        # this flag and ``.detach()``s the post-extraction momentum_states so that
        # backward never crosses into the frozen backbone (an extra safeguard
        # under torch.compile + DDP static_graph).
        self._backbone_frozen: bool = False

        # Position-mask mode for replacement — same contract as
        # Qwen2's outer model: set by Trainer.run_phase or the resume
        # install path; ``resolve_replacement_mask_mode`` raises if a
        # read fires while replacement is installed but the mode
        # was never set.
        self._replacement_mask_mode: str | None = None

    def build_prefix_kwargs(
        self, static_data: dict, prefix_len: int
    ) -> dict:
        """Build the exact kwargs dict needed to compute this backbone's
        prefix KV cache via ``self.forward``.

        Multimodal extension of ``EventGeneratorQwen2.build_prefix_kwargs``:
        includes image pixel tensor, patch grid and precomputed
        ``image_mask`` (sliced to the prefix region). Without these the
        vision tower is skipped during prefix-KV build (gated on
        ``pixel_values is not None``) and Feynman-diagram conditioning
        never enters the cached KV.
        """
        kwargs: dict = {
            "input_ids": static_data["input_ids"][:prefix_len].unsqueeze(0).clone(),
        }

        image = static_data.get("image")
        image_grid = static_data.get("image_grid")
        image_mask = static_data.get("image_mask")
        if image is not None:
            kwargs["pixel_values"] = image.clone()
        if image_grid is not None:
            kwargs["image_grid_thw"] = image_grid.clone()
        if image_mask is not None:
            kwargs["image_mask"] = image_mask[:prefix_len].unsqueeze(0).clone()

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
            # prefix region. With diag tokens placed before <|event_start|>
            # and the encoder marked force-uncached, the prefix mask will
            # always be all-False at production cache cuts — so this is a
            # no-op for the normal training path. Kept for symmetry with
            # the proc/type filter so the cache builder still gets a
            # well-typed (possibly empty) kwargs entry.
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
        :meth:`freeze_backbone`. For Qwen3-VL this is the CFM head, the
        backbone-to-head projection, and the inner language model's
        final RMSNorm — the ``self.norm`` applied in the text model's
        forward before hidden states leave the backbone and reach
        ``cond_proj``.

        The shared introspection helpers
        (:func:`src.utils.helpers._any_upstream_param_trainable`,
        :func:`src.utils.helpers.upstream_trainable_modules`) read this
        tuple to decide which parameters to consider "upstream". Every
        other submodule on the outer model — notably ``self.visual``
        (the Qwen3-VL ViT) — is upstream and gets frozen by the blanket
        pass in :meth:`freeze_backbone`.
        """
        return (self.head, self.cond_proj, self.language_model.norm)

    def _init_replacement_module(self, module):
        """Per-backbone init hook for replacement-modules ``init='fresh'``.

        Routes through the inner language model's ``_init_weights`` so
        the freshly-init copy uses the text-side init scheme. Lives here
        per the per-backbone implementation rule.
        """
        self.language_model._init_weights(module)

    def freeze_backbone(
        self,
        *,
        keep_replacement_trainable: bool = False,
        keep_custom_embeddings_trainable: bool = False,
    ) -> None:
        """Blanket-freeze every parameter, then re-enable the downstream allowlist.

        The blanket pass covers ``self.visual`` automatically — no
        explicit enumeration required. The post-backbone norm
        (``self.language_model.norm``) is always re-enabled alongside
        ``head`` and ``cond_proj`` because its compute is negligible and
        training its affine parameters is effectively free. Use
        ``keep_replacement_trainable=True`` for the replacement-phase
        recipe, or the head-phase recipe (all ``False``, the default).

        The ``_backbone_frozen`` flag is derived from the final
        ``requires_grad`` state so it can never drift out of sync with
        reality. It gates the ``.detach()`` at the pred-pos extraction
        boundary in the forward; when ``True``, backward over the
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

        Re-enables every parameter — including ``self.visual`` — then
        re-applies the always-on freeze of the pretrained word-embedding
        table ``language_model.embed_tokens``. That table stays fixed
        across every training recipe so the pretrained text-token
        representation is never disturbed.

        When replacement modules are installed, every wrapper's
        ``frozen`` submodule is re-pinned to ``requires_grad=False``.
        Otherwise the gather-scatter routing stops being meaningful;
        see ``src.networks.replacement``.
        """
        from src.networks.replacement import (
            has_replacement,
            freeze_replacement_frozen_branch,
        )
        for p in self.parameters():
            p.requires_grad = True
        if hasattr(self.language_model, "embed_tokens"):
            self.language_model.embed_tokens.requires_grad_(False)
        if has_replacement(self):
            freeze_replacement_frozen_branch(self)
        self._backbone_frozen = False

    @property
    def embed_tokens(self):
        return self.language_model.embed_tokens

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, new_embeddings):
        self.language_model.set_input_embeddings(new_embeddings)

    def set_multi_dtype(
        self,
        momentum_embedding_dtype=torch.float32,
        base_dtype=torch.bfloat16,
        head_dtype=torch.float32,
    ):
        """Configure mixed-precision dtypes for the three model stages.

        Parameters
        ----------
        momentum_embedding_dtype : torch.dtype
            Dtype for the momentum embedding projection (often float32 to
            preserve small kinematic differences).
        base_dtype : torch.dtype
            Dtype for the transformer backbone and text/process/type
            embeddings (typically bfloat16 for speed).
        head_dtype : torch.dtype
            Dtype for the CFM head and conditioning projection (float32
            for numerical stability of the ODE integration).
        """
        self.particle_embedding_dtype = momentum_embedding_dtype
        self.base_dtype = base_dtype
        self.head_dtype = head_dtype

        # Transformer backbone in base_dtype (bfloat16)
        self.embed_tokens.to(base_dtype)
        self.special_token_embds.to(base_dtype)
        self.language_model.layers.to(base_dtype)
        self.language_model.rotary_emb.to(base_dtype)
        self.language_model.norm.to(base_dtype)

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
            # stability; the module handles the boundary cast itself (see
            # MassAdapter.forward). Deliberately no cast here.
            pass

        # Momentum embedding may use higher precision
        self.momentum_embedding.to(momentum_embedding_dtype)
        if self.alpha_s_embedding is not None:
            self.alpha_s_embedding.to(momentum_embedding_dtype)

        # CFM head in head_dtype (float32) for stable ODE solving
        self.cond_proj.to(head_dtype)
        self.head.to(head_dtype)

    def _special_token_values(self, name: str, n: int,
                              log_alpha_s: Optional[torch.FloatTensor]) -> torch.Tensor:
        """The input vectors written at the n positions of special token ``name``
        (called from the text-model forward): its learned vector b, and at
        <|event_start|> with the alpha_s token b + w z(log alpha_s), one per event
        (the collate's event order). A prompt-only forward (prefix KV cache, cut
        before <|event_start|>) has no such position and needs no log alpha_s."""
        vals = self.special_token_embds[name](None).expand(n, -1)
        if name != "event_start" or self.alpha_s_embedding is None or n == 0:
            return vals
        if log_alpha_s is None:
            raise ValueError("the alpha_s token needs log_alpha_s of every event (AmplitudeData collate)")
        return self.alpha_s_embedding(vals, log_alpha_s.to(vals.device))

    def _amplitude_forward(self, hidden_states, momenta_pos_0, momenta_pos_1,
                           amp_target, momenta_event_idx, return_backbone_only):
        """Amplitude readout, called from the text model after the decoder
        layers (before its final norm): final norm and cond_proj at every
        momentum slot, then the AmplitudeHead's per-event readout. Same as
        EventGeneratorQwen2._amplitude_forward: per-event squared error as
        ``loss``, standardised log|M|^2 as ``prediction``."""
        if momenta_event_idx is None:
            raise ValueError("the amplitude head needs momenta_event_idx (AmplitudeData collate)")
        if return_backbone_only:
            raise ValueError("return_backbone_only (cached head phases) is CFM-only")
        states = hidden_states[momenta_pos_0, momenta_pos_1]
        if self._backbone_frozen:
            states = states.detach()
        if self.base_dtype != self.head_dtype:
            states = states.to(self.head_dtype)
        cond_states = self.cond_proj(self.language_model.norm(states))
        n_events = (int(amp_target.shape[0]) if amp_target is not None
                    else int(momenta_event_idx.max()) + 1)
        with torch.autocast(enabled=False, device_type="cuda"):
            prediction = self.head(cond_states.to(self.head_dtype), momenta_event_idx, n_events)
            loss = (None if amp_target is None
                    else (prediction - amp_target.to(prediction.dtype)) ** 2)
        return {"loss": loss, "prediction": prediction, "cond_states": cond_states,
                "past_key_values": None}

    def set_coordinates(self, coordinates):
        """Set the coordinate system (e.g. Cartesian, (pT, eta, phi, m)) for both model and head."""
        self.coordinates = coordinates
        self.head.coordinates = coordinates

    def set_attn_implementation(self, implementation: str):
        # See Qwen2/modeling.py:set_attn_implementation for the contract.
        # ``sdpa`` is the only fp32-backbone-safe choice (the three flash
        # variants require fp16 / bf16).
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

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        # -- Continuous physics inputs --
        momenta: Optional[torch.FloatTensor] = None,        # Particle 4-momenta (batch, n_mom, 4)
        momenta_pos_0: Optional[torch.LongTensor] = None,
        momenta_pos_1: Optional[torch.LongTensor] = None,
        # -- Discrete physics labels --
        proc_idx: Optional[torch.LongTensor] = None,
        proc_pos_0: Optional[torch.LongTensor] = None,
        proc_pos_1: Optional[torch.LongTensor] = None,
        type_idx: Optional[torch.LongTensor] = None,
        type_pos_0: Optional[torch.LongTensor] = None,
        type_pos_1: Optional[torch.LongTensor] = None,
        mass_values: Optional[torch.FloatTensor] = None,    # Continuous scalar per proc_pos (mass adapter)
        # -- CFM training targets --
        cfm_labels: Optional[torch.FloatTensor] = None,     # Target velocity field
        xt: Optional[torch.FloatTensor] = None,             # Noised sample
        t: Optional[torch.FloatTensor] = None,              # Flow time
        cfm_target: Optional[torch.FloatTensor] = None,     # Raw CFM target (post phi-aug); kept for downstream uses
        xt_stack: Optional[torch.FloatTensor] = None,       # (k, N, D) pre-drawn multi-noise states
        t_stack: Optional[torch.FloatTensor] = None,        # (k, N, 1) pre-drawn multi-noise times
        cfm_labels_stack: Optional[torch.FloatTensor] = None,  # (k, N, D) pre-drawn multi-noise labels
        # -- Output selection --
        pred_pos_0: Optional[torch.LongTensor] = None,
        pred_pos_1: Optional[torch.LongTensor] = None,
        # -- Image inputs (Feynman diagrams) --
        pixel_values: Optional[torch.Tensor] = None,        # Raw pixel data for the vision encoder
        image_grid_thw: Optional[torch.LongTensor] = None,  # (T, H, W) grid for each image
        image_mask: Optional[torch.BoolTensor] = None,      # Pre-computed mask for image token positions
        # -- Cached head-training shortcut --
        momentum_states: Optional[torch.FloatTensor] = None,     # Pre-computed (post-norm) hidden states
        return_backbone_only: bool = False,                 # Return momentum_states from this forward
        # -- Amplitude regression (AmplitudeHead only) --
        amp_target: Optional[torch.FloatTensor] = None,      # (B,) standardised log|M|^2 per event
        log_alpha_s: Optional[torch.FloatTensor] = None,     # (B,) standardised log alpha_s (adapter / alpha_s token)
        momenta_event_idx: Optional[torch.LongTensor] = None,  # event of each momentum slot, momenta_pos order
        momenta_is_incoming: Optional[torch.BoolTensor] = None,  # per momentum slot (particle adapter)
        **kwargs,
    ):
        """Forward pass for training (with CFM loss) or conditioning (without).

        The method builds the input embeddings by combining text token
        embeddings with continuous momentum embeddings, scatters image
        embeddings from the vision encoder at image-placeholder positions,
        and delegates to the modified text model which runs the transformer
        + CFM head.

        Two short-circuit paths are available, mirroring Qwen2:
        ``return_backbone_only=True`` returns the per-particle ``momentum_states``
        from the language model (used to populate a head-training cache),
        and ``momentum_states is not None`` skips the entire backbone and runs
        only ``cond_proj + head``.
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
            cond_states = self.cond_proj(momentum_states)

            with torch.autocast(enabled=False, device_type="cuda"):
                if cfm_labels is None:
                    batch_loss = None
                else:
                    cfm_labels = cfm_labels.to(device=cond_states.device, dtype=self.head_dtype)
                    xt = xt.to(device=cond_states.device, dtype=self.head_dtype)
                    t = t.to(device=cond_states.device, dtype=self.head_dtype)
                    batch_loss = self.head(xt, cond_states, t, cfm_labels)["loss"]

            return CausalLMOutputWithPast(
                loss=batch_loss,
                logits=cond_states,
                past_key_values=None,
            )

        if self.training:
            use_cache = False

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        # Build input embeddings: look up text-token embeddings via
        # self.embed_tokens, then hand them to MomentumEmbedding which
        # overwrites the momentum slot positions with linearly-projected
        # 4-momentum vectors.
        if momenta is not None:
            if self.exp_config.angles_to_trigonometry:
                momenta = self.head.coordinates.angles_to_trigonometry_pt(momenta)
            momenta = momenta.to(dtype=self.particle_embedding_dtype)
            # Clamp negative (momentum) ids to valid vocab range; they will
            # be overwritten below.
            input_ids_clamped = input_ids.clamp_min(0).clamp_max(self.vocab_size - 1).detach()
            inputs_embeds = self.embed_tokens(input_ids_clamped)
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
            inputs_embeds = self.embed_tokens(input_ids)

        # -----------------------------------------------------------------
        # Process Feynman-diagram images through the vision encoder.
        # The ViT produces:
        #   - image_embeds (pooler_output): patch embeddings that replace
        #     the image placeholder tokens in the text sequence.
        #   - deepstack_image_embeds: per-layer intermediate features that
        #     are additively injected into the first N transformer layers
        #     (the "deepstack" mechanism for early visual grounding).
        # -----------------------------------------------------------------
        deepstack_image_embeds = None
        if pixel_values is not None:
            image_outputs: BaseModelOutputWithDeepstackFeatures = (
                self.get_image_features(pixel_values, image_grid_thw, return_dict=True)
            )
            image_embeds = image_outputs.pooler_output
            deepstack_image_embeds = image_outputs.deepstack_features
            image_embeds = torch.cat(image_embeds, dim=0).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            # Build image mask on the fly if not pre-computed by the caller.
            if image_mask is None:
                image_mask = (input_ids == self.config.image_token_id)
            # Scatter vision embeddings into the text sequence at the
            # positions previously occupied by image placeholder tokens.
            # Scatter vision embeddings into the text sequence at the
            # positions previously occupied by image placeholder tokens.
            # Out-of-place index_put to prevent autograd from cloning the tensor
            inputs_embeds = inputs_embeds.index_put((image_mask,), image_embeds)

        # Package visual masks and deepstack features for the text model.
        visual_pos_masks = None
        deepstack_visual_embeds = None
        if image_mask is not None:
            visual_pos_masks = image_mask
            deepstack_visual_embeds = deepstack_image_embeds

        # Position-selective replacement masks are installed and cleared by the
        # caller (see ``Trainer._install_replacement_routing``). Strip the
        # precomputed mask from kwargs so the inner forward doesn't see
        # an unexpected kwarg.
        kwargs.pop("physics_position_mask", None)

        outputs = self.language_model.forward(
            parent_VL_model=self,
            inputs_embeds=inputs_embeds,
            input_ids=input_ids,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            momenta_pos_0=momenta_pos_0,
            momenta_pos_1=momenta_pos_1,
            pred_pos_0=pred_pos_0,
            pred_pos_1=pred_pos_1,
            proc_idx=proc_idx,
            proc_pos_0=proc_pos_0,
            proc_pos_1=proc_pos_1,
            type_idx=type_idx,
            type_pos_0=type_pos_0,
            type_pos_1=type_pos_1,
            mass_values=mass_values,
            cfm_labels=cfm_labels,
            xt=xt,
            t=t,
            cfm_target=cfm_target,
            xt_stack=xt_stack,
            t_stack=t_stack,
            cfm_labels_stack=cfm_labels_stack,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            return_backbone_only=return_backbone_only,
            amp_target=amp_target,
            momenta_event_idx=momenta_event_idx,
            has_momenta=momenta is not None,
            log_alpha_s=log_alpha_s,
            **kwargs,
        )

        # When the inner text model returned the raw momentum_states (for caching),
        # propagate them through unchanged so the trainer can store them.
        return outputs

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
        """Prepare the KV-cache and per-step tensors for autoregressive sampling.

        The sampling strategy is:
        1. Run a **prefix forward pass** over the static part of the
           sequence (system prompt + user prompt + possible Feynman-diagram
           image tokens + ``<|event_start|>``).  This populates a KV-cache
           so the prefix never needs to be recomputed.
        2. Return pre-allocated tensors and the cached KV so that
           ``sample()`` can iterate over particles one at a time, appending
           each generated momentum to the cache.

        Parameters
        ----------
        proc_id : int
            Global ``proc_id`` (registry-assigned, see ``processes.json``)
            of the physics process being sampled.
        batch_size : int
            Number of events to generate in parallel.
        static_input : dict
            Output of ``StaticDataQwen3VL.gen_static_inputs`` -- contains
            ``input_ids``, position info, and optional image tensors.
        special_tokens_pos : dict
            ``{<tok>_pos_0: ..., <tok>_pos_1: ...}`` for each special token.

        Returns
        -------
        dict
            Sampling context consumed by ``sample()``.
        """
        if self.exp_config.type_vectors:
            # amplitude.type_vectors (type vectors for text encodings): regression only
            raise NotImplementedError("type_vectors (amplitude regression) is not wired into sampling")
        # ``safe_prefix_len`` is only ever non-None when
        # ``evaluation.sample_with_train_attn`` (Layout-B) is on, which
        # ``sample_process`` passes uniformly to every backbone. The
        # Layout-B branch at the end of this method consumes it; the
        # default decode path ignores it.
        input_ids_template = static_input["input_ids"]
        pred_pos_1_template = static_input["pred_pos_1"]
        # seq_ids lists the sequence positions where each particle's
        # momentum token sits (the "prediction positions").
        seq_ids = pred_pos_1_template.detach().to("cpu").tolist()

        input_ids = input_ids_template.to(device).unsqueeze(0)  # (1, seq_len)
        # Everything before the first prediction position is the "prefix".
        prefix_len = seq_ids[0]

        # --- Prefix forward pass (batch=1) ---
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

        def _filter_to_prefix(pos_0, pos_1, idx=None):
            """Keep only positions that fall within the prefix (up to and including prefix_len)."""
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
        # prefix region. Per-call sampling cache is rebuilt fresh, so the
        # encoder runs once here and its outputs are reused for all
        # subsequent particle steps via the cache.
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

        # Prepare Feynman-diagram image inputs for the prefix forward pass.
        # The image is only processed once (here); the resulting embeddings
        # are cached inside the KV-cache for all subsequent particle steps.
        # ``image_mask`` is precomputed by ``StaticDataQwen3VL.gen_static_inputs``
        # — just slice it to the prefix region rather than rebuilding it on
        # every sampling call.
        pixel_values = None
        image_grid_thw = None
        image_mask = None
        if "image" in static_input and static_input["image"] is not None:
            pixel_values = static_input["image"].to(device)
            if pixel_values.dim() == 3:
                pixel_values = pixel_values.unsqueeze(0)
            static_image_mask = static_input.get("image_mask")
            if static_image_mask is not None:
                image_mask = static_image_mask[: prefix_len + 1].to(device).unsqueeze(0)
            else:
                prefix_input_ids = input_ids[:, : prefix_len + 1]
                image_mask = (prefix_input_ids == self.config.image_token_id)
        if "image_grid" in static_input and static_input["image_grid"] is not None:
            image_grid_thw = static_input["image_grid"].to(device)
            if image_grid_thw.dim() == 1:
                image_grid_thw = image_grid_thw.unsqueeze(0)

        # Install replacement routing for the prefix forward so
        # it is numerically identical to a training-time forward over
        # the same tokens (see plan: train/sample equivalence).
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
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                image_mask=image_mask,
                **single_token_kwargs,
            )
        finally:
            if prefix_physics_mask is not None:
                clear_position_routing(self)

        # ---- Optional sampling-time drift sanity check ----
        # Same diagnostic as Qwen2: rerun the prefix forward and compare
        # layer-0 keys to measure GPU non-determinism. Off by default.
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
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    image_mask=image_mask,
                    **single_token_kwargs,
                )
            finally:
                if prefix_physics_mask is not None:
                    clear_position_routing(self)
            try:
                k0 = prefix_out.past_key_values.layers[0].keys
                k1 = check_out.past_key_values.layers[0].keys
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

        # --- Pre-allocate batch-constant tensors for the step loop ---
        batch_ids = torch.arange(batch_size, device=device)
        # step_pos_1 is always 0 during autoregressive decoding because each
        # step feeds a single token whose position within the *step* is 0.
        step_pos_1 = torch.zeros(batch_size, dtype=torch.long, device=device)
        step_type_idx = torch.empty(batch_size, dtype=torch.long, device=device)

        n_particles = len(seq_ids)
        # For each particle transition (p -> p+1), the "step input_ids" is
        # the single token that sits between consecutive prediction positions
        # in the template.  We pre-expand it to (batch_size, 1).
        step_ids_per_particle = [
            input_ids[:, int(seq_ids[p] + 1) : int(seq_ids[p] + 2)].expand(batch_size, -1)
            for p in range(n_particles - 1)
        ]

        # Cast to long so the per-step ``step_type_idx.fill_`` works without a
        # dtype mismatch (``raw_type_idx`` is int32 in static_data).
        step_type_idx_values = (
            raw_type_idx.to(torch.long) if raw_type_idx.numel() > 0 else None
        )

        # Optionally attach the process ID to every momentum token (so the
        # model sees the process embedding at each autoregressive step).
        add_proc_to_momentum = self.exp_config.vector_embedding_config.add_process_token_to_momentum_token
        step_proc_idx = (
            torch.full((batch_size,), proc_id, dtype=torch.long, device=device)
            if add_proc_to_momentum else None
        )

        # Let the CFM head set up its ODE solver buffers.
        self.head.prepare_sampling(device, dtype)

        out = {
            "prefix_kv": prefix_out.past_key_values,
            "prefix_cond": prefix_out.logits.unsqueeze(1),
            "input_ids": input_ids,
            "seq_ids": seq_ids,
            "batch_ids": batch_ids,
            "step_pos_1": step_pos_1,
            "step_type_idx": step_type_idx,
            "step_type_idx_values": step_type_idx_values,
            "step_proc_idx": step_proc_idx,
            "step_ids_per_particle": step_ids_per_particle,
            "n_particles": n_particles,
        }

        # Opt-in (``evaluation.sample_with_train_attn``) — "Layout B": run each
        # particle's conditioning through the TRAINING hydragen prefix-attn
        # path so the sampled velocity field matches training/test-MSE. Cut the
        # prefix at ``safe_prefix_len`` (text + image — ``event_start`` moves
        # into the SUFFIX exactly as training/test-MSE), build the prefix K/V
        # with the same frozen routing ``build_prefix_kv_cache`` uses, and
        # expose the suffix template ([event_start, momentum slots]) tiled to
        # the sampling batch. ``_suffix_forward_train_attn`` consumes these.
        # Off ⇒ keys absent ⇒ default ``SharedPrefixDynamicCache`` + flash
        # decode. Mirrors ``EventGeneratorQwen2.prepare_sampling``; the only
        # backbone-specific difference is that the prefix forward returns a
        # ``CausalLMOutputWithPast`` (``pref_out.past_key_values``) and that
        # the suffix is text-only (no ``pixel_values`` / ``image_mask`` — the
        # prefix's image-KV, if any, is already baked into ``prefix_k_shared``).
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

            # Prefix forward (positions 0..P-1, text + any image) under a
            # frozen (all-False) routing mask — byte-equivalent to the prefix
            # ``build_prefix_kv_cache`` produces for test-MSE. ``build_prefix_kwargs``
            # (Qwen3-VL override) carries ``pixel_values`` / ``image_grid_thw`` /
            # ``image_mask`` so the cached prefix K/V include the Feynman-diagram
            # conditioning; for text-only DY these keys are simply absent.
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
            pkv = pref_out.past_key_values.layers
            out["prefix_k_shared"] = [
                lyr.keys.squeeze(0).permute(1, 0, 2).contiguous() for lyr in pkv
            ]
            out["prefix_v_shared"] = [
                lyr.values.squeeze(0).permute(1, 0, 2).contiguous() for lyr in pkv
            ]
            out["shared_prefix_P"] = P

            # Suffix template (event_start + momentum slots), sliced at P and
            # renumbered — the exact slice training/test-MSE use. Image fields
            # are dropped by ``SuffixStaticData.from_full`` (``_PREFIX_ONLY_KEYS``).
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

        Identical to ``EventGeneratorQwen2._tile_suffix_template``: the suffix
        is text-only (image fields were dropped by
        ``SuffixStaticData.from_full``), so no ``pixel_values`` / ``image_mask``
        are emitted here. The 2-D ``position_ids`` is carried for parity with
        the test-MSE collate; the Qwen3-VL text-model forward rebuilds the 3-D
        mRoPE tensor from a flat ``arange`` regardless of its values (see
        :meth:`_suffix_forward_train_attn`).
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

        At large prefix length (image-prompt prefixes can be hundreds
        to thousands of tokens) the previous eager-broadcast path
        materialised a per-layer ``(B, H_kv, P, d)`` tensor at sampling
        start, persistent for the whole autoregressive loop. The
        shared-prefix cache keeps the prefix as ``(1, H_kv, P, d)`` per
        layer and grows only the per-batch suffix; the joined K/V is
        materialised transiently inside each attention call. Same kernel
        inputs as before, much smaller persistent footprint.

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
        """Autoregressively sample a full event (all particles).

        For each particle *p* in the event:

        1. Draw base noise ``x0[:, p]`` from the coordinate system's base
           distribution.
        2. Use the CFM head's ODE integrator to transport the noise to the
           target distribution, conditioned on ``cond_next`` (the
           transformer hidden state at the previous prediction position).
        3. Optionally override the mass component with the known on-shell
           value (if the particle mass is fixed by the physics).
        4. Feed the generated momentum back through the transformer as a
           single autoregressive step to obtain the conditioning vector for
           the *next* particle.

        Parameters
        ----------
        shape : tuple
            ``(batch_size, n_particles, output_dim)`` -- the target event
            shape.
        sampling_ctx : dict
            Context dict returned by ``prepare_sampling``.
        **kwargs
            Forwarded to ``self.head.sample`` (e.g. number of ODE steps).

        Returns
        -------
        events_pred : torch.FloatTensor
            Generated events with shape ``(batch_size, n_particles, 4)``.
        """
        batch_size, n_particles, output_dim = shape

        # Sample base noise for all particles at once.
        x0 = self.coordinates.get_base_samples_pt(
            (batch_size, n_particles, output_dim), device, dtype
        )
        events_pred = torch.zeros(batch_size, n_particles, 4, dtype=dtype, device=device)

        # If output_dim == 3 the model predicts only (pT, eta, phi) and the
        # mass is filled from the known on-shell value.
        predict_3vector = output_dim == 3
        on_shell_logm2_normalized = sampling_ctx.get("on_shell_logm2_normalized", None)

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
            # from the prefix, install the (B, 1) per-step physics mask. Each
            # step appends a single physics token; the per-step mask is
            # uniformly True across the (batch_size, 1) input. Sample matches
            # train.
            past = self._expand_cache(sampling_ctx["prefix_kv"], batch_size)
            cond_next = sampling_ctx["prefix_cond"].expand(batch_size, -1, -1).contiguous()
            step_physics_mask = torch.ones(
                batch_size, 1, dtype=torch.bool, device=device
            )
            install_position_routing_from_mask(
                self, step_physics_mask, expected_shape=(batch_size, 1),
            )
        try:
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

            # ODE integration: transport noise -> target distribution.
            next_particle = self.head.sample(current_noise, cond_next, **kwargs)

            # For on-shell particles whose mass is known, override the mass
            # component with the exact value (either appended as a 4th dim
            # or written into the existing 4th column). The 0-D tensor
            # slice is consumed directly — the earlier ``.item()`` calls
            # were blocking GPU->CPU syncs every particle.
            if predict_3vector and on_shell_logm2_normalized is not None:
                logm2_col = on_shell_logm2_normalized[p].view(1, 1, 1).expand(
                    batch_size, 1, 1
                )
                next_particle = torch.cat([next_particle, logm2_col], dim=-1)
            elif (
                not predict_3vector
                and on_shell_logm2_normalized is not None
            ):
                next_particle[:, 0, 3] = on_shell_logm2_normalized[p]

            # Wrap periodic coordinates (e.g. azimuthal angle phi) to their
            # canonical range.
            next_particle = self.coordinates.handle_periodicity_pt(next_particle)
            events_pred[:, p : p + 1, :] = next_particle

            # Default decode only: feed the generated momentum back to extend
            # the KV cache and produce particle p+1's conditioning. (Layout B
            # recomputes conditioning at the TOP of the loop instead, so this
            # whole block is skipped when the flag is on.)
            if (not use_train_attn) and p < n_particles - 1:
                # ``fill_`` with a 0-D tensor avoids the per-particle
                # GPU->CPU sync that ``int(...item())`` forced.
                if step_type_idx_values is not None:
                    step_type_idx.fill_(step_type_idx_values[p])
                else:
                    step_type_idx.fill_(p)

                step_out = self(
                    input_ids=step_ids_per_particle[p],
                    momenta_pos_0=batch_ids,
                    momenta_pos_1=step_pos_1,
                    pred_pos_0=batch_ids,
                    pred_pos_1=step_pos_1,
                    momenta=next_particle,
                    past_key_values=past,
                    use_cache=True,
                    proc_idx=step_proc_idx,
                    proc_pos_0=batch_ids if step_proc_idx is not None else None,
                    proc_pos_1=step_pos_1 if step_proc_idx is not None else None,
                    type_idx=step_type_idx,
                    type_pos_0=batch_ids,
                    type_pos_1=step_pos_1,
                )
                past = step_out.past_key_values
                cond_next = step_out.logits.unsqueeze(1)

        return events_pred

    @torch.inference_mode()
    def _suffix_forward_train_attn(self, events_pred, target_p, sampling_ctx):
        """Layout B: conditioning for particle ``target_p`` via the TRAINING
        hydragen prefix-attention path (Qwen3-VL).

        Runs the FULL suffix ``[event_start, p0, p1, …]`` (S tokens, pre-tiled
        to the packed ``(1, B*S)`` batch in ``prepare_sampling`` /
        ``_tile_suffix_template``) attending to the cached text/image prefix
        through the same hydragen kernel training/test-MSE use, and reads the
        conditioning at the pred for suffix-pos ``target_p``. Momenta for
        not-yet-generated particles are left at finite zero (``events_pred``
        zero-init); the suffix causal mask makes them irrelevant to the pred
        at ``target_p``.

        Mirrors ``EventGeneratorQwen2._suffix_forward_train_attn`` with two
        backbone-specific differences:

        * **Return value**: the Qwen3-VL forward returns a
          ``CausalLMOutputWithPast`` whose ``logits`` field carries
          ``cond_states`` (see ``Qwen3VLTextModelMod.forward``), so we read
          ``out.logits`` rather than ``out["cond_states"]``.

        * **mRoPE position_ids**: the Qwen3-VL text-model forward auto-expands
          any ``position_ids`` of dim ≤ 2 into the 3-D ``(3, B, S)`` mRoPE
          tensor by rebuilding a flat ``arange(past_seen, past_seen + seqlen)``
          — it ignores the *values* of the passed 2-D tensor. We pass
          ``past_key_values=None`` (the prefix rides ``prefix_k_shared``, not a
          cache), so ``past_seen == 0`` and every packed suffix token at index
          ``b*S + s`` is rotated at position ``b*S + s``. This is exactly what
          the Qwen3-VL test-MSE suffix forward does (same forward, same
          ``past_key_values=None`` + 2-D ``position_ids`` → same auto-expand),
          so Layout-B sampling reproduces the test-MSE field it is meant to
          match. (NB this differs from Qwen2, where the 2-D
          ``[P..P+S-1]``-per-event positions survive into RoPE unchanged.)

        The suffix is text-only: no ``pixel_values`` / ``image_grid_thw`` /
        ``image_mask`` are passed, so the vision tower and deepstack fusion are
        skipped — the prefix's image-KV (if any) is already baked into
        ``prefix_k_shared``.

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
        return out.logits      # (B, cond_dim)
