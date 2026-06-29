"""
Gaussian Fourier Projection (GFP) for time embedding.

Maps a scalar input (typically the flow time t in [0,1]) to a
high-dimensional sinusoidal embedding using random Fourier features.
This is the standard positional encoding approach from score-based
diffusion models (Song et al., 2021) that enables the network to
distinguish different noise levels / flow times.

The random frequencies are drawn once at initialization from N(0, scale^2)
and are *not* learned (requires_grad=False). The scale parameter controls
the frequency range: larger scale means higher frequencies, allowing the
network to resolve finer time differences.

Used in the CFM head (adacfm.py) as the first layer of the time embedding.
"""

import math
import torch


class GaussianFourierProjection(torch.nn.Module):
    """Project a scalar input to a sinusoidal embedding via random Fourier features.

    Output dimension is embed_dim (split evenly between sin and cos components).

    Args:
        embed_dim: Total embedding dimension (must be even).
        input_dim: Dimension of the input (default 1 for scalar time).
        scale: Standard deviation of the random frequency matrix. Controls
            the bandwidth of the Fourier features.
    """

    def __init__(self, embed_dim, input_dim=1, scale=30.0):
        super().__init__()
        # Random frequencies, frozen (not learned) -- following standard practice
        self.weights = torch.nn.Parameter(
            scale * torch.randn(input_dim, embed_dim // 2), requires_grad=False
        )
        # 2*pi as a (non-persistent) buffer rather than a Python float in
        # forward. A bare ``2 * math.pi`` scalar makes torch.compile's
        # Dynamo lift it as a "freevar" and assert
        # (``lift_tracked_freevar_to_input``) when tracing this module —
        # the reason the CFM head historically had to run eager. As a
        # tensor it traces cleanly, so the head can be compiled.
        # ``persistent=False`` keeps it out of state_dict, so existing
        # checkpoints (which never stored it) load unchanged, and the math
        # is identical to ``2 * math.pi * (t @ W)``.
        self.register_buffer(
            "two_pi", torch.tensor(2.0 * math.pi), persistent=False
        )

    def forward(self, t):
        # Project input to frequency space: t @ W gives (batch, embed_dim // 2)
        projection = self.two_pi * torch.matmul(t, self.weights)
        # Concatenate sin and cos to get the full embedding
        embedding = torch.cat([torch.sin(projection), torch.cos(projection)], dim=-1)
        return embedding
