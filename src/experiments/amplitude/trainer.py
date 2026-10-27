"""The cfm_head Trainer with one addition for the amplitude experiment: a callable
after every validation pass."""

from __future__ import annotations

from src.experiments.trainer import Trainer


class AmplitudeTrainer(Trainer):
    """Trainer whose ``after_validation``, ``callable(step)`` or None, runs right after each
    validation pass: the amplitude experiment's held-out curve. Monitoring only; it never
    enters the best-checkpoint selection, which _validate's return value drives."""

    after_validation = None

    def _validate(self, *, step: int) -> float:
        val_loss = super()._validate(step=step)
        if self.after_validation is not None:
            self.after_validation(int(step))
        return val_loss
