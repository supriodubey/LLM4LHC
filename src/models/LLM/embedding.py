"""
Embedding layers for mapping particle momenta into the LLM's hidden space.

MomentumEmbedding:  Learned linear projection from 4-momenta to hidden space.
                    Overwrites pre-computed text embeddings at momentum slot positions.
AlphaSTokenEmbedding: log alpha_s of the event added to the <|event_start|> vector
                      (amplitude experiment).
OneHotVectorEmbedding: Adds a learnable embedding (e.g. for particle type or process)
                       at specified positions within an existing embedding sequence.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple, Union

import torch
from torch import nn
from src.models.base_config import BaseConfig

LOGGER = logging.getLogger("JetLLM")


class MomentumEmbedding(nn.Module):
    """
    Learned linear projection from particle 4-momenta into the LLM's hidden space.

    This module only owns the ``momentum_connector`` linear layer. Text-token
    embeddings are computed by the caller (using the backbone's ``embed_tokens``)
    and passed in as ``inputs_embeds``; this module then overwrites the
    ``positions`` slots with the projected momentum features.

    Separating the text-token lookup from the momentum projection means the
    pretrained ``embed_tokens`` table can be frozen independently of the
    (trainable) momentum projection during replacement phases.
    """
    def __init__(self, config, exp_config: BaseConfig, **kwargs) -> None:
        super().__init__()

        # Input dimension: 4 momentum components + optional sin/cos angle expansions
        in_dim = 4
        if exp_config.angles_to_trigonometry:
            in_dim += exp_config.coordinates_num_angles
        # per-particle scalars after the four components (amplitude experiment,
        # momentum_scaling=partonic_frame: log shat); 0 for every CFM config
        in_dim += exp_config.momentum_extra_features
        self.in_dim = in_dim
        self.hidden_size = config.hidden_size
        # Linear projection: 4-momenta -> LLM hidden dimension
        self.momentum_connector = nn.Linear(self.in_dim, self.hidden_size)

    def forward(
        self,
        inputs_embeds: torch.FloatTensor,
        momenta: torch.FloatTensor,
        positions: Optional[Tuple[torch.LongTensor, torch.LongTensor]] = None,
    ) -> torch.FloatTensor:
        """
        Overwrite text-token embeddings at ``positions`` with projected 4-momenta.

        Args:
            inputs_embeds: Pre-computed text embeddings, shape (B, L, hidden_size).
            momenta: Particle 4-momenta to embed at ``positions``.
            positions: (batch_idx, seq_idx) tuple specifying momentum slot positions.

        Returns:
            Hidden states of shape (B, L, hidden_size) with momentum slots overwritten.
        """
        if positions is None or positions[0] is None or positions[0].size(0) == 0:
            return inputs_embeds

        momentum_features: torch.FloatTensor = self.momentum_connector(momenta)
        momentum_features = momentum_features.view(-1, self.hidden_size)
        return inputs_embeds.index_put(
            positions,
            momentum_features.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype),
            accumulate=False,  # Replace, don't add
        )


class AlphaSTokenEmbedding(nn.Module):
    """log alpha_s of the event at <|event_start|> (amplitude experiment,
    amplitude.alpha_s_input=event_token): the input vector there is

        e = b + w z(log alpha_s),

    b the learned <|event_start|> vector (special_token_embds), z the log alpha_s
    of the event standardised over the training events, and w this module's
    trainable vector. w starts as PyTorch starts nn.Linear(1, hidden_size), uniform
    in +-1/sqrt(fan_in) = +-1, so log alpha_s enters from the first step; it stays
    in float32 (the momentum-embedding dtype) so small updates are not rounded away.
    """
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(hidden_size).uniform_(-1.0, 1.0))

    def forward(self, start: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """start (n, hidden) the <|event_start|> vectors of n events, z (n,) their
        standardised log alpha_s -> (n, hidden), in float32."""
        if z.shape != (start.shape[0],):
            raise ValueError(f"{start.shape[0]} <|event_start|> positions but log alpha_s of shape "
                             f"{tuple(z.shape)}: one value per event, in event order")
        return start.float() + z.float()[:, None] * self.weight.float()


class OneHotVectorEmbedding(nn.Module):
    """
    Adds a learnable embedding vector at specified positions in a sequence.

    Used for injecting categorical information (e.g. particle type or process ID)
    into an existing embedding tensor by accumulating (adding) the embedding vectors.

    Overlay path (for embed-finetuning of held-out procs)
    -----------------------------------------------------
    Carries a single trainable ``overlay`` parameter of shape ``(hidden_size,)``.
    When ``_use_overlay`` is True, ``forward`` substitutes ``overlay`` for the
    standard ``self.embedding(idx)`` lookup — i.e. every position in the input
    receives the *same* learned vector regardless of ``idx``. This lets us
    train a single proc's embedding row (the overlay) without writing back
    into the embedding matrix, and supports procs whose ``proc_id`` lies
    beyond ``num_classes`` (those rows live only on disk; the embedding
    matrix is never extended). See ``activate_proc``/``deactivate``/
    ``save_overlay`` for the per-proc lifecycle.
    """
    def __init__(self, num_classes, hidden_size) -> None:
        super().__init__()

        self.num_classes = num_classes
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(self.num_classes, self.hidden_size)
        # Single trainable scratchpad. Tensor identity is stable for the
        # lifetime of the module → torch.compile traces the overlay forward
        # path once and reuses it across every held-out proc's finetune /
        # eval. ``requires_grad=False`` by default so the overlay does not
        # accidentally pick up gradients during main training.
        self.overlay = nn.Parameter(
            torch.zeros(hidden_size, dtype=torch.float32), requires_grad=False
        )
        # When True, forward returns ``overlay`` broadcast over ``idx.shape``
        # instead of doing ``self.embedding(idx)``. This is a Python-level
        # branch, not a Parameter — so DDP does NOT replicate it. Callers
        # MUST set the flag on every rank in lockstep.
        self._use_overlay: bool = False

    def forward(
        self,
        inputs_embeds: torch.FloatTensor,
        idx: torch.LongTensor = None,
        positions: Optional[Tuple[torch.LongTensor, torch.LongTensor]] = None,
    ) -> torch.FloatTensor:
        """
        Add category embeddings at the given positions.

        Args:
            inputs_embeds: Existing embeddings, shape (B, L, hidden_size).
            idx: Category indices to embed.
            positions: (batch_idx, seq_idx) tuple specifying where to add embeddings.

        Returns:
            Modified embeddings with category info added at the specified positions.
        """
        if positions is None or idx is None:
            return inputs_embeds

        if self._use_overlay:
            # Bypass the ``self.embedding(idx)`` lookup entirely — every
            # position gets the same overlay row. This is what makes the
            # forward safe for procs whose ``proc_id`` lies beyond
            # ``num_classes`` (the lookup would otherwise raise).
            embd = self.overlay.to(
                device=inputs_embeds.device, dtype=inputs_embeds.dtype
            ).expand(*idx.shape, self.hidden_size)
        else:
            embd = self.embedding(idx).to(
                device=inputs_embeds.device, dtype=inputs_embeds.dtype
            )
        # accumulate=True adds the embedding to the existing value at each position
        inputs_embeds = inputs_embeds.index_put(positions, embd, accumulate=True)
        return inputs_embeds

    # ── Overlay lifecycle helpers ──
    # Storage convention: one fp32 file per finetuned proc at
    # ``<finetune_dir>/<proc_key>.pt`` (cpu, shape ``(hidden_size,)``).

    @staticmethod
    def _overlay_path(finetune_dir: Union[str, Path], proc_key: str) -> Path:
        return Path(finetune_dir) / f"{proc_key}.pt"

    def has_finetuned(
        self, finetune_dir: Union[str, Path], proc_key: str
    ) -> bool:
        """True iff a saved overlay row exists for ``proc_key``."""
        return self._overlay_path(finetune_dir, proc_key).is_file()

    def activate_proc(
        self,
        proc_id: int,
        proc_key: str,
        finetune_dir: Union[str, Path],
    ) -> bool:
        """Route ``forward`` through the right path for ``proc_id``.

        * If a finetuned file exists for ``proc_key``: load it into
          ``overlay`` and set ``_use_overlay=True``. Returns True.
        * Else if ``proc_id < num_classes``: clear ``_use_overlay``
          (standard ``self.embedding(idx)`` lookup applies). Returns False.
        * Else: raise — the proc is out of the embedding's range and has
          no saved row.

        Callers must invoke this on every DDP rank in lockstep (the flag
        is not a Parameter; DDP does not synchronise it).
        """
        path = self._overlay_path(finetune_dir, proc_key)
        if path.is_file():
            row = torch.load(path, map_location=self.overlay.device, weights_only=True)
            if row.shape != (self.hidden_size,):
                raise ValueError(
                    f"Saved overlay for '{proc_key}' has shape {tuple(row.shape)}, "
                    f"expected ({self.hidden_size},). File: {path}"
                )
            with torch.no_grad():
                self.overlay.data.copy_(row.to(self.overlay.dtype))
            self._use_overlay = True
            return True
        if 0 <= proc_id < self.num_classes:
            self._use_overlay = False
            return False
        raise ValueError(
            f"proc_id={proc_id} is outside the embedding range "
            f"[0, {self.num_classes}) and has no saved overlay at {path}. "
            "Either finetune this proc to create the file, or use a proc_id "
            "inside the embedding range."
        )

    def deactivate(self) -> None:
        """Clear the overlay flag; subsequent forwards use ``self.embedding``."""
        self._use_overlay = False

    def save_overlay(
        self, proc_key: str, finetune_dir: Union[str, Path]
    ) -> Path:
        """Persist the current ``overlay`` value to disk as a fp32 cpu tensor."""
        path = self._overlay_path(finetune_dir, proc_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.overlay.detach().cpu().float(), path)
        LOGGER.debug(f"Saved overlay for '{proc_key}' to {path}")
        return path
