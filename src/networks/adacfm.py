"""
Adaptive LayerNorm Conditional Flow Matching (AdaLN-CFM) head.

This module implements the CFM head that generates particle kinematics
(e.g. pt, eta, phi, mass) by learning a velocity field v(x, t) and
integrating an ODE from t=0 (noise) to t=1 (data).

Conditional Flow Matching (CFM) works as follows:
  - During training, we interpolate between noise x0 and data x1 at a
    random time t in [0, 1]:  x_t = (1-t)*x0 + t*x1.
    The network learns to predict the velocity v = x1 - x0.
    The training loss is MSE between predicted and true velocity.
  - During sampling, we draw x0 ~ N(0, 1) and integrate the learned
    velocity field from t=0 to t=1 using an ODE solver (e.g. Dopri5).

The head is conditioned on the LLM's hidden state output via Adaptive
Layer Normalization (AdaLN): the conditioning vector modulates each
layer's activations through learned shift, scale, and gate parameters.
This is the same conditioning mechanism used in Diffusion Transformers (DiT).
"""

import torch
from torch import nn
from torchdiffeq import odeint

import src.utils.coordinates as c
from src.networks.base_modules.gfp import GaussianFourierProjection

from typing import Optional

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    Unlike standard LayerNorm, RMSNorm does not re-center activations
    (no mean subtraction), only rescales by the RMS. This is cheaper
    and empirically works as well for transformer-style architectures.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))  # learnable per-channel gain

    def forward(self, x):
        # rsqrt(mean(x^2) + eps) gives 1/RMS; multiply to normalize
        norm_x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm_x * self.scale


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network (Shazeer 2020).

    Computes: out = W3 * (SiLU(W1 * x) * W2 * x).
    The gating mechanism (W2 branch) modulates the activated branch,
    giving better training dynamics than plain FFN. The hidden dimension
    defaults to 8/3 * in_features (roughly matching parameter count of a
    standard 4x FFN after accounting for the extra gating projection).
    """

    def __init__(self, in_features, hidden_features=None, out_features=None, bias=False):
        super().__init__()
        out_features = out_features or in_features
        if hidden_features is None:
            # 4 * 2/3 ~ 2.67x, compensates for the extra gating projection
            hidden_features = int(in_features * 4 * 2 / 3)

        self.w1 = nn.Linear(in_features, hidden_features, bias=bias)  # activation branch
        self.w2 = nn.Linear(in_features, hidden_features, bias=bias)  # gate branch
        self.w3 = nn.Linear(hidden_features, out_features, bias=bias)  # output projection

    def forward(self, x):
        # SiLU-gated linear unit: element-wise product of activated and gated paths
        return self.w3(torch.nn.functional.silu(self.w1(x)) * self.w2(x))


class BaseCFMHead(nn.Module):
    """Base class for Conditional Flow Matching heads.

    Provides shared infrastructure for all CFM head variants:
      - Time embedding via Gaussian Fourier Projection + MLP
      - Coordinate handling (optionally expanding angles to sin/cos pairs)
      - ODE-based sampling using torchdiffeq
      - Weight initialization with optional zero-init for selected layers

    Args:
        sampling_config: ODE solver settings (method, steps, rtol, atol).
        cond_dim: Dimension of the conditioning vector from the LLM.
        hidden_dim: Width of the internal MLP / DiT blocks.
        angles_to_trigonometry: If True, expand angular features (phi, etc.)
            into (sin, cos) pairs before feeding into the network. This
            increases state_dim beyond output_dim.
        coordinates: Coordinate system object that knows which features
            are angles.
        output_dim: Number of output features per particle (e.g. 4 for
            pt, eta, phi, mass).
        time_embed_dim: Dimension of the flow-time embedding.
        time_embed_scale: Scale of the Gaussian Fourier random frequencies.
        initializer_range: Std for truncated-normal weight init.
    """

    def __init__(self,
        sampling_config: dict,
        cond_dim: int,
        hidden_dim: int,
        angles_to_trigonometry: bool = False,
        coordinates: c.BaseCoordinates = None,
        coordinates_num_angles: int = None,
        output_dim: int = 4,
        time_embed_dim: int = 32,
        time_embed_scale: float = 10.0,
        initializer_range: float = 0.02,
        **kwargs
    ):
        super().__init__()
        self.cond_dim = cond_dim
        self.hidden_dim = hidden_dim

        self.initializer_range = initializer_range

        self.angles_to_trigonometry = angles_to_trigonometry
        self.coordinates = coordinates

        self.sampling_config = sampling_config

        self.output_dim = output_dim

        # Determine State Dimension: output_dim + extra dims from trig expansion
        # When angles_to_trigonometry is True, each angle becomes (sin, cos),
        # adding num_angles extra features to the input representation.
        self.state_dim = output_dim
        if self.angles_to_trigonometry:
            if self.coordinates is not None:
                self.state_dim += self.coordinates.num_angles
            else:
                self.state_dim += coordinates_num_angles

        # Time embedding: maps scalar t in [0,1] to a rich representation
        # via random Fourier features followed by a small MLP
        self.time_embed_dim = time_embed_dim
        self.time_embed = nn.Sequential(
            GaussianFourierProjection(time_embed_dim, input_dim=1, scale=time_embed_scale),
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim)
        )

        # Tracks which Linear layers should be zero-initialized (e.g. AdaLN
        # modulators and the final output projection for stable training start)
        self._zero_linear_modules = set()

    def _init_weights(self, module):
        """Initialize weights: zero-init for selected modules, truncated normal otherwise."""
        if isinstance(module, nn.Linear):
            if module in self._zero_linear_modules:
                # Zero-init ensures AdaLN starts as identity and output starts at zero
                nn.init.constant_(module.weight, 0)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            else:
                std = getattr(self, 'initializer_range', 0.02)
                nn.init.trunc_normal_(module.weight, std=std)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(
        self,
        x: torch.FloatTensor,
        cond: torch.FloatTensor,
        t: torch.FloatTensor,
        labels: Optional[torch.FloatTensor] = None,
    ):
        """Predict the velocity field v(x, t | cond).

        Subclasses return a dict with ``v_pred`` (the predicted velocity) and
        ``loss`` (per-sample MSE when ``labels`` is given, else ``None``).
        ``labels`` is the true velocity ``x1 - x0`` used for the training loss.
        """
        raise NotImplementedError

    def prepare_sampling(self, device, dtype):
        """Pre-compute and cache ODE solver settings. Call once before sampling loops."""
        method = self.sampling_config.get('method', 'dopri5')
        options = {}
        # Fixed-step solvers need an explicit step size
        if method in ['euler', 'midpoint', 'rk4']:
            steps = self.sampling_config.get('steps', 100)
            options['step_size'] = 1.0 / steps

        # Use the head's actual parameter dtype for the ODE time span, NOT
        # the caller's dtype. The two can differ when backend.model_dtype.rest
        # is wider than backend.dtype (e.g. rest=float64 with the dataset
        # tensor dtype kept at float32) — and gfp.py's matmul(t, weights)
        # raises if t and weights disagree.
        head_dtype = next(self.parameters()).dtype
        self._sampling_t_span = torch.tensor([0.0, 1.0], dtype=head_dtype, device=device)
        self._sampling_method = method
        self._sampling_options = options if options else None
        self._sampling_rtol = self.sampling_config.get('rtol', 1e-5)
        self._sampling_atol = self.sampling_config.get('atol', 1e-5)

    @torch.inference_mode()
    def sample(self, x0: torch.Tensor, cond: torch.Tensor, **kwargs) -> torch.Tensor:
        """Generate particles by integrating the learned velocity field.

        Solves the ODE dx/dt = v(x, t; cond) from t=0 to t=1, starting
        from noise x0 ~ N(0, 1). Returns the final state x1 which
        represents the generated particle kinematics.

        Args:
            x0: Initial noise tensor, shape (batch, particles, state_dim).
            cond: Conditioning vector from the LLM, shape (batch, cond_dim).

        Returns:
            Generated particle features at t=1, same shape as x0.
        """
        # Cast x0 and cond into the head's parameter dtype once, so that the
        # ODE state and the head's internal tensors agree throughout
        # integration. Same reason as in prepare_sampling: rest=float64 with
        # backend.dtype=float32 mixes dtypes otherwise. Cast the result back
        # to the caller's expected dtype on return.
        head_dtype = next(self.parameters()).dtype
        orig_dtype = x0.dtype
        x0 = x0.to(head_dtype)
        cond = cond.to(head_dtype)

        def velocity(t, xt_curr):
            # Expand scalar ODE time to match batch dimensions
            t_batch = t.view(1, 1).expand(cond.shape[0], 1, 1)
            return self(xt_curr, cond, t_batch)["v_pred"]

        # odeint returns trajectory at all time points; take the last (t=1)
        result = odeint(
            velocity,
            x0,
            self._sampling_t_span,
            rtol=self._sampling_rtol,
            atol=self._sampling_atol,
            method=self._sampling_method,
            options=self._sampling_options,
        )[-1]
        return result.to(orig_dtype)


class DiTBlock(nn.Module):
    """Diffusion Transformer (DiT) block with Adaptive Layer Normalization.

    Each block applies:
      1. RMSNorm on the input
      2. AdaLN modulation: the style vector (time + LLM conditioning)
         produces shift, scale, and gate via a learned linear projection.
         - scale and shift modulate the normalized activations:
           h = norm(x) * (1 + scale) + shift
         - gate modulates the block output before the residual connection
      3. SwiGLU feed-forward network
      4. Gated residual connection: x + gate * FFN(h)

    Zero-initializing the ada_modulator output layer means that at the
    start of training, shift=scale=gate=0, so the block acts as identity.
    """

    def __init__(self, hidden_dim: int, style_dim: int, dropout: float = 0.0):
        super().__init__()

        self.norm = RMSNorm(hidden_dim)
        self.ff = SwiGLU(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        # Projects the style vector to 3 * hidden_dim to produce shift, scale, gate
        self.ada_modulator = nn.Sequential(
            nn.SiLU(),
            nn.Linear(style_dim, 3 * hidden_dim)
        )

    def forward(self, x, style):
        # Predict per-channel shift, scale, gate from the conditioning style
        shift, scale, gate = self.ada_modulator(style).chunk(3, dim=-1)
        h = self.norm(x)
        h = h * (1 + scale) + shift  # AdaLN modulation
        h = self.ff(h)
        h = self.dropout(h)
        return x + (gate * h)  # gated residual connection


class AdaLNCFMHead(BaseCFMHead):
    """Concrete CFM head using Adaptive LayerNorm DiT blocks.

    Architecture:
      1. Input projection: state_dim -> hidden_dim
      2. N DiT blocks, each conditioned on style = concat(time_emb, LLM_cond)
      3. Final AdaLN + output projection: hidden_dim -> output_dim

    The style vector is the concatenation of:
      - The flow time embedding (encodes where we are in [0,1])
      - The LLM's hidden state for the current particle token

    Args:
        n_layers: Number of DiT blocks.
        dropout: Dropout probability inside DiT blocks.
        zero_init_output: If True, zero-initialize the final AdaLN and
            output projection so the network initially predicts zero velocity.
    """

    def __init__(
        self,
        n_layers: int = 8,
        dropout: float = 0.0,
        zero_init_output: bool = True,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.n_layers = n_layers
        self.zero_init_output = zero_init_output
        # Style = time embedding + LLM conditioning vector
        self.style_dim = self.time_embed_dim + self.cond_dim

        # Project particle features (possibly trig-expanded) into hidden space
        self.input_proj = nn.Linear(self.state_dim, self.hidden_dim)

        self.blocks = nn.ModuleList([
            DiTBlock(self.hidden_dim, self.style_dim, dropout)
            for _ in range(n_layers)
        ])

        # Final AdaLN: one more scale+shift modulation before the output projection
        self.final_norm = RMSNorm(self.hidden_dim)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(self.style_dim, 2 * self.hidden_dim))

        # Output projection: predict the velocity vector in the original feature space
        self.output_proj = nn.Linear(self.hidden_dim, self.output_dim)

        self.post_init()

    def post_init(self):
        """Register zero-init targets and apply weight initialization.

        All AdaLN modulator output layers are zero-initialized so that
        each block starts as identity. Optionally, the final projection
        is also zeroed so the initial velocity prediction is zero.
        """
        for block in self.blocks:
            self._zero_linear_modules.add(block.ada_modulator[-1])

        if self.zero_init_output:
            self._zero_linear_modules.add(self.final_ada[-1])
            self._zero_linear_modules.add(self.output_proj)

        self.apply(self._init_weights)

    def forward(
        self,
        x: torch.FloatTensor,
        cond: torch.FloatTensor,
        t: torch.FloatTensor,
        labels: Optional[torch.FloatTensor] = None
    ):
        """Predict the velocity field v(x, t | cond).

        Args:
            x: Noisy particle features at flow time t,
               shape (batch, [particles,] state_dim).
            cond: LLM conditioning vector, shape (batch, cond_dim).
            t: Flow time in [0, 1], shape (batch, 1, 1).
            labels: If provided, the true velocity (x1 - x0) for computing
                the MSE training loss.

        Returns:
            Dict with 'v_pred' (predicted velocity) and 'loss' (per-sample
            MSE if labels given, else None).
        """
        # Optionally expand angles to (sin, cos) pairs for better periodicity handling
        if self.angles_to_trigonometry:
            x = self.coordinates.angles_to_trigonometry_pt(x)

        t_emb = self.time_embed(t)

        # Broadcast t_emb if necessary (if t was [1] but cond is [B])
        if t_emb.shape[0] != cond.shape[0]:
             t_emb = t_emb.expand(cond.shape[0], -1)

        # Combine time embedding and LLM conditioning into a single style vector
        style = torch.cat([t_emb, cond], dim=-1)

        h = self.input_proj(x)

        for block in self.blocks:
            h = block(h, style)

        # Final AdaLN modulation before output projection
        scale, shift = self.final_ada(style).chunk(2, dim=-1)
        h = self.final_norm(h)
        h = h * (1 + scale) + shift

        v_pred = self.output_proj(h)

        loss = None

        if labels is not None:
            # CFM training loss: MSE between predicted and true velocity
            loss = (labels - v_pred)**2
            loss = torch.mean(loss, dim=-1)  # average over feature dimension

        return {
            "v_pred": v_pred,
            "loss": loss
        }
