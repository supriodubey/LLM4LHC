"""
Learnable token embedding.

Provides a fixed-shape learnable embedding tensor that is returned
regardless of the input. This is used to inject special tokens into
the LLM's sequence (e.g. a [CFM] token that signals the start of
continuous particle generation). The input x is ignored -- the
embedding is purely a learned parameter broadcast to all samples.
"""

import torch
from torch import nn


class TokenEmbd(nn.Module):
    """Learnable embedding parameter returned as-is on every forward call.

    The input is ignored; the same learned tensor is always returned.
    This is typically used for special tokens (e.g. a prompt token
    prepended to the LLM input sequence).

    Args:
        shape: Shape of the embedding tensor, e.g. [1, hidden_dim] for a
            single token or [n_tokens, hidden_dim] for multiple.
    """

    def __init__(
        self,
        shape: list[int]
    ):
        super().__init__()

        self.token_embd = nn.Parameter(torch.empty(shape))
        torch.nn.init.normal_(self.token_embd)  # initialize from N(0, 1)

    def forward(self, x: torch.FloatTensor) -> torch.FloatTensor:
        """Return the learnable embedding (input x is ignored)."""
        return self.token_embd

