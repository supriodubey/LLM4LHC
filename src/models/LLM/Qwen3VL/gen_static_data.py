"""
Static data generation for Qwen3-VL with image input support.

This module provides ``StaticDataQwen3VL``, which builds the **static input
tensors** that describe the token-level layout of a single event for a
given physics process.  "Static" means these tensors are identical across
all events of the same process and can be pre-computed once before
training or sampling begins.

The static inputs include:
* ``input_ids`` -- the tokenised prompt template with placeholder negative
  IDs at momentum-token positions (replaced at runtime by continuous
  embeddings).
* Position indices for special tokens, momentum tokens, process / particle-
  type embeddings, and prediction positions.
* Optionally, the Feynman-diagram image tensor and its patch grid so that
  the vision encoder can process the diagram.

When an image is provided the prompt is constructed using the Qwen3-VL
chat template with ``{"type": "image"}`` entries; image placeholder tokens
(``<|image_pad|>``) are expanded to match the number of ViT patches for
each image (accounting for the 2x2 merge performed by the vision encoder).

When no image is present, the class delegates entirely to the base
``StaticDataQwen2`` implementation.
"""

from typing import Any, Optional
import logging

import json
import math
import torch

from transformers import PreTrainedTokenizer

from src.data.static_data import StaticData
from src.models.base_config import VectorEmbeddingConfig
from src.models.LLM.Qwen2.gen_static_data import StaticDataQwen2
from src.utils.logger import LOGGER


class StaticDataQwen3VL(StaticDataQwen2):
    """Static input builder for the Qwen3-VL event generator.

    Inherits from ``StaticDataQwen2`` and overrides ``gen_static_inputs``
    to handle the extra ``image`` and ``image_grid`` arguments.  The core
    logic (position bookkeeping, padding, prediction-position extraction)
    is shared with the parent class.
    """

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
        strip_last_event_token: bool = True,
        image: Optional[torch.Tensor] = None,
        image_grid: Optional[torch.Tensor] = None,
        diagram_count: Optional[int] = None,
        logger: Optional[logging.Logger] = None,
    ) -> dict:
        """Build static input tensors for one physics process.

        Parameters
        ----------
        processor : EventProcessor
            Tokenizer + event processor.
        special_tokens_id : dict
            ``{"event_start": <id>, ...}``
        event_length : int
            Number of particles in the event.
        vector_embd_config : VectorEmbeddingConfig
            Controls process and particle-type embedding setup.
        proc_id : int | None
            Integer index of the physics process.
        type_idx : list[int] | None
            Per-particle type indices.
        pad_sequence : bool
            If ``True``, right-pad the sequence to a multiple of 8 for
            efficient GPU execution.
        user_prompt : str
            Natural-language user prompt inserted before the event data.
        strip_last_event_token : bool
            If ``True``, the last event (momentum) placeholder is removed
            from the input and its position is added to ``pred_pos``
            instead, because the model only *predicts* at that position.
        image : torch.Tensor | None
            Pre-processed Feynman-diagram pixel tensor for the vision
            encoder.  When ``None``, falls back to the text-only path.
        image_grid : torch.Tensor | None
            ``(num_images, 3)`` tensor of ``(T, H, W)`` patch-grid
            dimensions for each image.

        Returns
        -------
        dict
            Keys include ``input_ids``, ``pred_pos_0/1``, ``momenta_pos_0/1``,
            ``image``, ``image_grid``, and optionally process / type position
            tensors.
        """
        # Per-process callers pass a child logger so the (verbose) template
        # dump lands in logs/processes/{name}.log; all other callers fall
        # through to the main LOGGER.
        log = logger if logger is not None else LOGGER

        # No image: delegate to base Qwen2 implementation (text-only path).
        if image is None:
            return super().gen_static_inputs(
                processor=processor,
                special_tokens_id=special_tokens_id,
                event_length=event_length,
                vector_embd_config=vector_embd_config,
                proc_id=proc_id,
                type_idx=type_idx,
                mass_value=mass_value,
                pad_sequence=pad_sequence,
                minimalistic_chat_template=minimalistic_chat_template,
                user_prompt=user_prompt,
                strip_last_event_token=strip_last_event_token,
                diagram_count=diagram_count,
                logger=logger,
            )

        if minimalistic_chat_template:
            raise ValueError(
                "Image input is not supported with minimalistic_chat_template=True"
            )

        log.info("Generating static input with image support")

        # Per-diagram mode: D_count(p) copies of <|diagram|> between
        # <|event_start|> and <|event|>. Same trigger as the Qwen2 path:
        # presence of the "diagram" special token in special_tokens_id.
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

        # event_dummy is a zero-tensor placeholder for particle momenta.
        # The processor replaces each element with a negative sentinel ID
        # that the model later recognises as a momentum-embedding position.
        event_dummy = torch.zeros(event_length - 1) if strip_last_event_token else torch.zeros(event_length)

        # Determine number of images from grid shape.
        # image_grid has shape (num_images, 3) with columns (T, H, W) --
        # the temporal, height, and width dimensions of the ViT patch grid.
        num_images = image_grid.shape[0] if image_grid.dim() == 2 else 1

        # ---------------------------------------------------------------
        # Build the chat-template prompt.  The Qwen3-VL tokenizer expects
        # a structured message list where each image is an entry of type
        # "image".  The tokenizer then inserts image-placeholder tokens
        # (``<|image_pad|>``) that will later be replaced by ViT patch
        # embeddings.
        # ---------------------------------------------------------------
        # System role left empty — earlier versions injected a learned
        # ``<|sys_prompt|>`` placeholder there, but it sat at a tiny
        # sequence position (~3) and pulled the prefix-KV cache cut to
        # nearly zero. Without it the only learned special token is
        # ``<|event_start|>``.
        system_prompt = ""
        usr_content = [{"type": "text", "text": user_prompt}]
        for _ in range(num_images):
            usr_content.append({"type": "image"})
        base_message = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": usr_content},
        ]
        base_prompt = processor.tokenizer.apply_chat_template(
            base_message, tokenize=False, add_generation_prompt=True
        )
        # Append the optional diagram slots before the event-start marker
        # so they sit on the trainable-suffix side of the prefix-KV cache
        # cut (forced uncached — see helpers.py ``_FORCE_UNCACHED_UPSTREAM_MODULES``).
        base_prompt += f"{diagram_fragment}<|event_start|><|event|>"

        image_token = (
            "<|image_pad|>"
            if not hasattr(processor.tokenizer, "image_token")
            else processor.tokenizer.image_token
        )

        # ---------------------------------------------------------------
        # Expand each image placeholder to the correct number of tokens.
        # The vision encoder produces (T * H * W) patches per image, but
        # the 2x2 spatial merge reduces the count by a factor of 4.
        #
        # To avoid accidentally expanding the wrong placeholder when there
        # are multiple images, we first replace each one with a unique
        # sentinel string and then expand the sentinels independently.
        # ---------------------------------------------------------------
        sentinels = [f"\x00IMG{i}\x00" for i in range(num_images)]
        for s in sentinels:
            base_prompt = base_prompt.replace(image_token, s, 1)

        for img_idx, s in enumerate(sentinels):
            if image_grid.dim() == 2:
                grid_t, grid_h, grid_w = image_grid[img_idx]
            else:
                grid_t, grid_h, grid_w = image_grid
            num_patches = int(grid_t) * int(grid_h) * int(grid_w)
            # merge_size=2 means every 2x2 block of patches is merged into
            # one token, so the number of image tokens is num_patches / 4.
            num_image_tokens = num_patches // 4
            base_prompt = base_prompt.replace(s, image_token * num_image_tokens)

        inputs = processor(base_prompt, [event_dummy], return_tensors="pt")
        input_ids = inputs["input_ids"].squeeze(dim=0)

        log.info(f"Prompt before replacing tokens: {json.dumps(base_prompt)}")
        log.info(f"input_ids: {json.dumps(input_ids.tolist())}")
        log.info(f"Sequence length: {input_ids.size(0)}")

        # Optionally pad the sequence to the next multiple of 8 for
        # efficient tensor-core utilisation on NVIDIA GPUs.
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

            padded = tokenizer.pad(
                {"input_ids": input_ids}, **pad_config, return_tensors="pt"
            )
            input_ids = padded["input_ids"]
            if input_ids.dim() > 1:
                input_ids = input_ids.squeeze(0)

        log.info(f"prompt={json.dumps(base_prompt)}")
        log.info(f"Sequence length: {len(input_ids)}")
        log.info(f"event_tokens={torch.sum(input_ids < 0)}")

        # ---------------------------------------------------------------
        # Build the output dictionary with all position tensors needed by
        # the model's forward() / prepare_sampling() methods.
        # ---------------------------------------------------------------
        output: dict[str, Any] = {
            "input_ids": input_ids,
            "image": image,           # Feynman-diagram pixel tensor
            "image_grid": image_grid, # Patch grid (T, H, W) per image
        }

        # Add a batch dimension for position-finding with torch.nonzero.
        batched_input_ids = input_ids.unsqueeze(0)

        # Locate each special token in the sequence.
        for tok, tok_id in special_tokens_id.items():
            token_mask = batched_input_ids == tok_id
            pos_0, pos_1 = torch.nonzero(token_mask, as_tuple=True)
            output[tok + "_pos_0"] = pos_0
            output[tok + "_pos_1"] = pos_1

        # Momentum (event) positions are encoded as negative IDs (but > -1e9
        # to distinguish them from padding sentinels).
        momenta_pos = torch.nonzero(
            (batched_input_ids < 0) & (batched_input_ids > -int(1e9)),
            as_tuple=True,
        )
        output["momenta_pos_0"] = momenta_pos[0]
        output["momenta_pos_1"] = momenta_pos[1]

        # Build process and particle-type position tensors when vector
        # embeddings are enabled.
        if vector_embd_config.use_vector_embedding:
            output["proc_pos_0"] = output["event_start_pos_0"]
            output["proc_pos_1"] = output["event_start_pos_1"]
            if vector_embd_config.add_process_token_to_momentum_token:
                output["proc_pos_0"] = torch.cat([output["proc_pos_0"], output["momenta_pos_0"]])
                output["proc_pos_1"] = torch.cat([output["proc_pos_1"], output["momenta_pos_1"]])
            assert proc_id is not None
            output["proc_idx"] = torch.full((output["proc_pos_0"].numel(),), proc_id, dtype=torch.int32)

            # Mass adapter: one scalar per proc_pos entry, broadcast from
            # the dataset's ``mass_value``. Emitted regardless of whether
            # the adapter is enabled in the model — the collator just
            # moves it through, and the model forward only reads it if
            # ``mass_adapter`` is instantiated.
            if mass_value is not None:
                output["mass_values"] = torch.full(
                    (output["proc_pos_0"].numel(),), float(mass_value), dtype=torch.float32
                )

            output["type_pos_0"] = output["momenta_pos_0"]
            output["type_pos_1"] = output["momenta_pos_1"]
            n_type_pos = output["type_pos_0"].numel()
            assert type_idx is not None and len(type_idx) >= n_type_pos
            output["type_idx"] = torch.tensor(type_idx[:n_type_pos], dtype=torch.int32)

            # Diagram-token positions (per_diagram mode only) — same shape and
            # semantics as the Qwen2 path.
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

        # Prediction positions: the model predicts particle p's momentum at
        # the sequence position *before* p's momentum placeholder (i.e. one
        # token to the left).  We find these by looking for negative IDs in
        # the shifted sequence ([:, 1:]).
        pred_pos = torch.nonzero(
            (batched_input_ids[:, 1:] < 0) & (batched_input_ids[:, 1:] > -int(1e9)),
            as_tuple=True,
        )
        if strip_last_event_token:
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

        output["position_ids"] = torch.arange(input_ids.numel())

        # Precomputed image_mask. Identical per process (prompt template is
        # fixed), so compute once here and let the collate / model forward
        # consume it directly — saves a per-batch mask rebuild on CPU and
        # matches the physics_position_mask precomputation pattern below.
        image_token_str = getattr(processor.tokenizer, "image_token", "<|image_pad|>")
        image_token_id = processor.tokenizer.convert_tokens_to_ids(image_token_str)
        if image_token_id is not None:
            output["image_mask"] = (input_ids == image_token_id)

        # --- Precomputed physics position mask (physics_only policy) ---
        # 1D bool vector: ``True`` at positions that should run the
        # trained copy. Built once per static-data template so the collate
        # can pack it and the model forward can read it directly.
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


__all__ = ["StaticDataQwen3VL"]
