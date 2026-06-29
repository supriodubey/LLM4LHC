"""
Processor for converting text prompts + particle events into model inputs.

EventProcessor wraps a Qwen2 tokenizer and handles the conversion of hybrid
inputs (text strings containing <|event|> placeholders + particle momentum
tensors) into a single input_ids tensor that the EventGeneratorQwen2 model
can consume.

The key concept is the <|event|> placeholder in the text prompt.  When the
processor encounters it, it replaces it with a sequence of negative token IDs
(one per particle).  These negative IDs act as sentinel values that the
MomentumEmbedding layer recognises as momentum slots -- instead of looking up
a word embedding, it uses the corresponding row from the continuous momenta
tensor.

Example prompt flow:
  text:  "Generate event: <|event|>"
  events: tensor of shape (n_particles, 4)

  After processing:
    input_ids = [tok1, tok2, ..., -1, -1, -1, ...]
                 ^^^^^^^^^^^^^^   ^^^^^^^^^^^^^^^
                  text tokens      momentum placeholders (one per particle)
"""

import re
from typing import List, Optional, Union

import torch
import numpy as np

from transformers.feature_extraction_utils import BatchFeature
from transformers.processing_utils import ProcessorMixin
from transformers.tokenization_utils_base import (
    PaddingStrategy,
    TextInput,
    TruncationStrategy,
)

from transformers.utils import TensorType, logging

import transformers


class EventProcessor(ProcessorMixin):
    """HuggingFace-compatible processor that tokenizes text and interleaves momentum placeholders.

    Inherits from ProcessorMixin so it can be saved/loaded via save_pretrained()
    and auto-discovered by AutoProcessor with the appropriate auto_map entry.
    """

    attributes = ["tokenizer"]
    tokenizer_class = ("Qwen2Tokenizer", "Qwen2TokenizerFast")

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.chat_template = None  # Not using chat templates for event generation

    def __call__(
        self,
        text: Union[TextInput, List[TextInput]],
        events: torch.FloatTensor = None,
        padding: Union[bool, str, PaddingStrategy] = False,
        truncation: Union[bool, str, TruncationStrategy] = None,
        max_length=None,
        return_tensors: Optional[Union[str, TensorType]] = TensorType.PYTORCH,
    ) -> BatchFeature:
        """Tokenize text and interleave momentum placeholder IDs for events.

        Args:
            text:   Prompt string(s) containing <|event|> placeholders.
            events: Particle momentum tensors; their count determines how many
                    negative placeholder IDs are inserted.
        """
        inputs = self._convert(
            events,
            text,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            return_tensors=return_tensors,
        )
        return inputs

    def _convert(
        self,
        events,
        texts,
        padding=False,
        truncation=None,
        max_length=None,
        return_tensors=None,
    ):
        """Core conversion logic: split text around <|event|>, tokenize pieces, interleave placeholders.

        If no events are provided, falls back to plain tokenization (useful for
        text-only inputs like system prompts during testing).
        """
        if not len(events):
            # No events: pure text tokenization
            model_inputs = self.tokenizer(
                texts,
                return_tensors=return_tensors,
                padding=padding,
                truncation=truncation,
                max_length=max_length,
            )
            return BatchFeature(data={**model_inputs})

        if isinstance(texts, str):
            texts = [texts]
        assert isinstance(texts, list)
        if len(texts) > 0:
            assert isinstance(texts[0], str)

        # Split each text at <|event|> markers and tokenize each piece separately.
        # E.g. "prefix <|event|> suffix" -> [tokenize("prefix "), tokenize(" suffix")]
        pattern = r"<\|event\|>"
        prompt_pieces = [
            [
                self.tokenizer(prompt_piece).input_ids
                for prompt_piece in re.split(pattern, text)
            ]
            for text in texts
        ]

        # Create negative placeholder IDs for the event (one per particle).
        # These will be recognised by MomentumEmbedding as momentum slots.
        event_ids_pad = [[self.set_event_ids(1, len(events[0]))]]

        def _interleave_lists(a, b):
            """Interleave two lists element-wise: [a0, b0, a1, b1, ...]."""
            if len(a) > len(b):
                b.append([])
            return [element for pair in zip(a, b) for element in pair]

        # Stitch tokenized text pieces and event placeholders back together
        # into a single flat list of token IDs per batch element.
        input_ids = []
        for _prompt_piece, _event_ids_pad in zip(prompt_pieces, event_ids_pad):
            _input_ids = []
            for x in _interleave_lists(_prompt_piece, _event_ids_pad):
                _input_ids.extend(x)
            input_ids.append(_input_ids)

        input_ids = torch.tensor(input_ids, dtype=torch.long)

        return BatchFeature(
            data={
                "input_ids": input_ids,
            }
        )

    def set_event_ids(self, iid, event_shape):
        """Create a list of negative placeholder IDs for momentum slots.

        Each placeholder is -iid (typically -1).  The MomentumEmbedding layer
        identifies these negative values in input_ids and replaces them with
        continuous momentum embeddings instead of looking up word embeddings.

        Args:
            iid:         Positive integer used as the placeholder magnitude.
            event_shape: Number of particles (momentum slots) to create.

        Returns:
            List of length event_shape, each element being -iid.
        """
        return [-iid] * event_shape
