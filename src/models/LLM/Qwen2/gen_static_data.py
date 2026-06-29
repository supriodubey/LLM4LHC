"""
Static input generation for the Qwen2 event generator.

This module pre-computes all batch-invariant tensors needed for training and
inference: input_ids templates, position indices for special tokens, momentum
slots, process/type embeddings, and prediction positions.

The "static" data is generated once per physics process and reused across all
events in a dataset.  It encodes the full input-sequence structure:

  [chat template tokens] [user prompt tokens]
  [generation prompt tokens] [<|event_start|>] [p1] [p2] ... [pN]

where [pi] are negative-ID placeholders for particle momenta.

Key outputs:
  - input_ids:          the template token sequence with momentum placeholders
  - momenta_pos_0/1:    (batch, seq) indices of momentum placeholder positions
  - proc_pos_0/1:       positions where process embedding is added
  - type_pos_0/1:       positions where particle-type embedding is added
  - pred_pos_0/1:       positions whose hidden state conditions the CFM head
                         for predicting the *next* particle's momentum
  - special token positions (event_start_pos_0/1)
"""

from typing import Any
import logging

import torch
import json
import math

from transformers import PreTrainedTokenizer

from src.data.static_data import StaticData
from src.models.base_config import VectorEmbeddingConfig
from src.utils.logger import LOGGER

from typing import Optional


class StaticDataQwen2(StaticData):
    """Pre-compute batch-invariant input tensors for the Qwen2 event generator."""

    @classmethod
    @torch.no_grad()
    def gen_static_inputs(
        cls,
        processor,
        special_tokens_id: dict,
        event_length: int,
        vector_embd_config: VectorEmbeddingConfig,
        proc_id: Optional[int],
        type_idx: Optional[list[int]],
        mass_value: Optional[float] = None,
        pad_sequence: bool = False,
        minimalistic_chat_template: bool = False,
        user_prompt: str = "",
        strip_last_event_token: bool = True,  # last token is not used for autoregressive generation
        diagram_count: Optional[int] = None,  # per_diagram mode: how many <|diagram|> tokens to inject (one per real diagram)
        logger: Optional[logging.Logger] = None,
    ) -> dict:
        """Generate the static input template for a given process configuration.

        Args:
            processor:          EventProcessor wrapping the Qwen2 tokenizer.
            special_tokens_id:  Dict mapping token names to IDs (e.g. event_start -> 151937).
            event_length:       Number of particles in the event.
            vector_embd_config: Config for process/type embedding injection.
            proc_id:            Integer ID of the physics process.
            type_idx:           List of particle-type IDs, one per particle.
            pad_sequence:       If True, pad to a multiple of 8 for GPU efficiency.
            minimalistic_chat_template: If True, skip chat-template wrapping.
            user_prompt:        Natural language description of the process.
            strip_last_event_token: If True, remove the last momentum placeholder
                (the model predicts it but does not need it as input).

        Returns:
            Dict of tensors: input_ids, position indices for all token types.
        """
        # Per-process callers pass a child logger so the (verbose) template
        # dump lands in logs/processes/{name}.log; all other callers fall
        # through to the main LOGGER.
        log = logger if logger is not None else LOGGER
        log.info(f"Generating static input")

        # Create a dummy event tensor with the right number of particles.
        # strip_last_event_token removes one slot because the last particle is
        # predicted but does not appear as input to the transformer (there is
        # no "next token" after it that needs conditioning).
        event_dummy = torch.zeros(event_length - 1) if strip_last_event_token else torch.zeros(event_length)

        # Build the text prompt.  The full chat template includes a system /
        # user role pair; the minimalistic version just has the event markers
        # (useful when process identity is communicated via embeddings, not
        # text).  The system message is left empty — earlier versions injected
        # a learned ``<|sys_prompt|>`` placeholder there, but it sat at a tiny
        # sequence position, dragged the prefix-KV cache cut down to ~3
        # tokens, and turned out to be a footgun.  Without it the system role
        # is just an empty string, and the only learned special token is
        # ``<|event_start|>``.
        # Per-diagram mode: insert D_count(p) copies of <|diagram|> between
        # <|event_start|> and <|event|>. The "diagram" special token is
        # registered up-front by construct_model.py whenever the mode is
        # active, so its appearance in special_tokens_id is the trigger.
        diagram_fragment = ""
        if "diagram" in special_tokens_id:
            if diagram_count is None:
                raise ValueError(
                    "<|diagram|> special token is registered (per_diagram mode) "
                    "but diagram_count was not passed to gen_static_inputs. "
                    "Plumb diagram_count from PartonData.init_static_data."
                )
            if diagram_count <= 0:
                raise ValueError(
                    f"per_diagram mode requires at least one diagram per process; "
                    f"proc_id={proc_id} has diagram_count={diagram_count}."
                )
            diagram_fragment = "<|diagram|>" * int(diagram_count)
        elif diagram_count is not None:
            raise ValueError(
                f"diagram_count={diagram_count} was passed but <|diagram|> is "
                f"not in special_tokens_id (model was not constructed in "
                f"per_diagram mode). Drop diagram_count or rebuild the model."
            )

        if not minimalistic_chat_template:
            base_message = [
                {"role": "system", "content": ""},
            ]
            base_message.append({"role": "user", "content": user_prompt})
            base_prompt = processor.tokenizer.apply_chat_template(
                base_message, tokenize=False, add_generation_prompt=True
            )
            # Append the optional diagram slots, the event-start marker, and
            # the <|event|> placeholder. Diagram slots sit *before*
            # <|event_start|> so they fall on the trainable-suffix side of
            # the prefix-KV cache cut (forced uncached — see helpers.py
            # ``_FORCE_UNCACHED_UPSTREAM_MODULES``).
            base_prompt += f"{diagram_fragment}<|event_start|><|event|>"
        else:
            base_prompt = f"{diagram_fragment}<|event_start|><|event|>"

        # Tokenize the prompt; <|event|> becomes negative placeholder IDs
        inputs = processor(base_prompt, [event_dummy], return_tensors="pt")
        input_ids = inputs["input_ids"].squeeze(dim=0)

        log.info(f"Prompt before replacing tokens: {json.dumps(base_prompt)}")
        log.info(f"input_ids: {json.dumps(input_ids.tolist())}")
        log.info(f"Sequence length: {input_ids.size(0)}")

        # Optional padding: round sequence length up to a multiple of 8.
        # This avoids recompilation of CUDA kernels for varying sequence lengths
        # and improves GPU utilisation with tensor cores.
        if pad_sequence:
            tokenizer: PreTrainedTokenizer = processor.tokenizer
            seq_length = len(input_ids)
            padded_seq_length = math.ceil(seq_length / 8) * 8
            log.info(
                f"Sequence length: {json.dumps(seq_length)}, padded_sequence_length: {padded_seq_length}"
            )

            processor.tokenizer.padding_side = "right"
            pad_config = {
                "padding": "max_length",
                "max_length": padded_seq_length,
            }

            log.info(f"Padding config has been set to: {json.dumps(pad_config)}")

            padded = tokenizer.pad(
                {"input_ids": input_ids}, **pad_config, return_tensors="pt"
            )
            input_ids = padded["input_ids"]
            if input_ids.dim() > 1:
                input_ids = input_ids.squeeze(0)

        log.info(f"prompt={json.dumps(base_prompt)}")
        log.info(f"Sequence length: {len(input_ids)}")
        log.info(f"input_ids: {json.dumps(input_ids.tolist())}")
        log.info(f"event_tokens={torch.sum(input_ids < 0)}")

        output: dict[str, Any] = {
            "input_ids": input_ids
        }

        # Add a batch dimension for consistent 2D indexing (batch, seq)
        batched_input_ids = input_ids.unsqueeze(0)

        # --- Locate special tokens (e.g. <|event_start|>) ---
        # Store their (batch, seq) positions so the model can replace their
        # embeddings with learned vectors during forward().
        for tok, tok_id in special_tokens_id.items():
            token_mask = batched_input_ids == tok_id
            pos_0, pos_1 = torch.nonzero(token_mask, as_tuple=True)
            output[tok + "_pos_0"] = pos_0
            output[tok + "_pos_1"] = pos_1

        # --- Locate momentum placeholder positions ---
        # Negative IDs (but > -1e9 to exclude padding) mark particle momentum slots.
        momenta_pos = torch.nonzero(
            (batched_input_ids < 0) & (batched_input_ids > -int(1e9)),
            as_tuple=True,
        )
        output["momenta_pos_0"] = momenta_pos[0]
        output["momenta_pos_1"] = momenta_pos[1]

        if vector_embd_config.use_vector_embedding:
            # --- Process embedding positions ---
            # The process embedding is always added at the <|event_start|> token.
            # Optionally, it is also added at every momentum token position
            # (controlled by add_process_token_to_momentum_token).
            output["proc_pos_0"] = output["event_start_pos_0"]
            output["proc_pos_1"] = output["event_start_pos_1"]
            if vector_embd_config.add_process_token_to_momentum_token:
                output["proc_pos_0"] = torch.cat([output["proc_pos_0"], output["momenta_pos_0"]])
                output["proc_pos_1"] = torch.cat([output["proc_pos_1"], output["momenta_pos_1"]])
            assert proc_id is not None
            # All process-embedding positions get the same process ID
            output["proc_idx"] = torch.full((output["proc_pos_0"].numel(),), proc_id, dtype=torch.int32)

            # Mass adapter: one scalar per proc_pos entry, broadcast from the
            # dataset's ``mass_value``. Emitted regardless of whether the
            # adapter is enabled in the model — the collator just moves it
            # through, and the model forward only reads it if ``mass_adapter``
            # is instantiated.
            if mass_value is not None:
                output["mass_values"] = torch.full(
                    (output["proc_pos_0"].numel(),), float(mass_value), dtype=torch.float32
                )

            # --- Particle-type embedding positions ---
            # Each momentum slot gets a type embedding identifying the particle
            # (e.g. top quark, W boson, b quark) at that position.
            output["type_pos_0"] = output["momenta_pos_0"]
            output["type_pos_1"] = output["momenta_pos_1"]
            n_type_pos = output["type_pos_0"].numel()
            assert type_idx is not None and len(type_idx) >= n_type_pos
            output["type_idx"] = torch.tensor(type_idx[:n_type_pos], dtype=torch.int32)

            # --- Diagram-token positions (per_diagram mode only) ---
            # The `<|diagram|>` token positions were auto-populated above
            # under "diagram_pos_0" / "diagram_pos_1" by the special_tokens
            # loop. We re-publish them as `diag_pos_*` so the encoder wiring
            # matches the proc/type naming convention and add the per-slot
            # `diag_subidx` (which diagram within this process) + a
            # `diag_proc_idx` matched in length to the positions.
            if "diagram_pos_0" in output:
                n_diag = output["diagram_pos_0"].numel()
                assert n_diag == diagram_count, (
                    f"diagram-token tokenisation produced {n_diag} positions "
                    f"but diagram_count={diagram_count}"
                )
                output["diag_pos_0"] = output["diagram_pos_0"]
                output["diag_pos_1"] = output["diagram_pos_1"]
                output["diag_subidx"] = torch.arange(n_diag, dtype=torch.int64)
                output["diag_proc_idx"] = torch.full((n_diag,), proc_id, dtype=torch.int64)

        # --- Prediction positions ---
        # These are the sequence positions whose transformer hidden states will
        # be extracted and fed to the CFM head.  A prediction position is the
        # token immediately *before* a momentum placeholder: its hidden state
        # carries all the autoregressive context needed to generate that particle.
        #
        # Found by looking for positions where the *next* token is a momentum
        # placeholder (negative ID).
        pred_pos = torch.nonzero(
            (batched_input_ids[:, 1:] < 0) & (batched_input_ids[:, 1:] > -int(1e9)),
            as_tuple=True,
        )
        if strip_last_event_token:
            # When the last momentum token was stripped from the input, we still
            # need a prediction position for it.  This is the last token in the
            # sequence: either the last momentum token (if >= 2 particles) or
            # the <|event_start|> token (if only 1 particle).
            if momenta_pos[0].numel() > 0:
                last_pred_0 = momenta_pos[0][-1:]
                last_pred_1 = momenta_pos[1][-1:]
            else:
                last_pred_0 = output["event_start_pos_0"][-1:]
                last_pred_1 = output["event_start_pos_1"][-1:]
            output["pred_pos_0"] = torch.cat([pred_pos[0], last_pred_0])
            output["pred_pos_1"] = torch.cat([pred_pos[1], last_pred_1])
        else:
            output["pred_pos_0"] = pred_pos[0]
            output["pred_pos_1"] = pred_pos[1]

        # Absolute position IDs for RoPE (0, 1, 2, ..., seq_len-1)
        output["position_ids"] = torch.arange(input_ids.numel())

        # --- Precomputed physics position mask ---
        # 1D bool vector of length seq_len; ``True`` at positions that
        # should run the trained copy under the ``physics_only`` policy
        # and ``False`` elsewhere. This is a per-template invariant so
        # we build it once here; the collate packs it alongside the rest
        # of the per-sample data and the model forward reads it directly
        # instead of rebuilding it from the position kwargs every step.
        seq_len = int(input_ids.numel())
        physics_mask = torch.zeros(seq_len, dtype=torch.bool)
        physics_mask[output["momenta_pos_1"]] = True
        physics_mask[output["pred_pos_1"]] = True
        for tok in special_tokens_id.keys():
            pos1 = output.get(f"{tok}_pos_1")
            if pos1 is not None and pos1.numel() > 0:
                physics_mask[pos1] = True
        output["physics_position_mask"] = physics_mask

        return output

