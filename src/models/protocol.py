from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch

from src.utils.coordinates import BaseCoordinates


@runtime_checkable
class GenerativeModel(Protocol):
    """Interface that experiment code expects from a model.

    Not enforced at runtime — exists for documentation and IDE support.
    Models satisfy this implicitly by implementing the methods.

    Attributes set externally by experiment:
        on_shell_list: list[int] — particle indices with on-shell constraints
        on_shell_mass: list[float] — rest masses for on-shell particles
        coordinates: BaseCoordinates — coordinate system
    """

    # --- Required by all experiments ---
    def set_coordinates(self, coordinates: BaseCoordinates) -> None: ...
    def eval(self) -> None: ...  # standard nn.Module
    def train(self, mode: bool = True) -> None: ...  # standard nn.Module

    # --- Required by the experiment lifecycle ---
    def set_multi_dtype(
        self,
        *,
        momentum_embedding_dtype: torch.dtype,
        base_dtype: torch.dtype,
        head_dtype: torch.dtype,
    ) -> None: ...

    def set_attn_implementation(self, implementation: str) -> None: ...

    @property
    def special_token_id(self) -> dict[str, int]: ...

    @property
    def exp_config(self): ...  # BaseConfig or subclass

    def prepare_sampling(
        self,
        *,
        proc_id: int,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        static_input: dict,
        special_tokens_pos: dict,
        use_usr_prompt: bool,
    ) -> dict: ...

    def sample(
        self,
        shape: tuple,
        device: torch.device,
        dtype: torch.dtype,
        *,
        sampling_ctx: dict,
        **kwargs,
    ) -> torch.Tensor: ...
