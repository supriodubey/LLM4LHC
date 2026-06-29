"""
Learning rate schedulers for JetLLM training.

Implements the **Warmup-Stable-Decay (WSD)** schedule, a three-phase
strategy commonly used for training large language models:

1. **Warmup** -- the learning rate increases linearly from 0 to the base LR
   over ``num_warmup_steps``.  This avoids large, destabilizing gradient
   updates at the start of training when the model weights are still random.
2. **Stable** -- the learning rate is held constant at the base LR for
   ``num_stable_steps``.  This is the main training phase.
3. **Decay** -- the learning rate follows a cosine annealing curve from the
   base LR down to 0 over ``num_decay_steps``, allowing the optimiser to
   settle into a good minimum.

The schedule is *cyclic*: after warmup + stable + decay steps it wraps
around, which can be useful for continued pre-training or curriculum
learning.
"""

from torch.optim import Optimizer
from functools import partial
from torch.optim.lr_scheduler import LambdaLR

import math


def get_wsd_schedule(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_stable_steps: int,
    num_decay_steps: int,
    last_step: int = 0,
):
    """Create a Warmup-Stable-Decay (WSD) ``LambdaLR`` scheduler.

    Parameters
    ----------
    optimizer : Optimizer
        The optimizer whose learning rate groups will be adjusted.
    num_warmup_steps : int
        Steps for the linear warmup phase (LR ramps from 0 to base LR).
    num_stable_steps : int
        Steps at the full base learning rate.
    num_decay_steps : int
        Steps for the cosine decay phase (LR anneals from base LR to 0).
    last_step : int, default 0
        Step the scheduler should resume from. The next ``.step()`` call
        evaluates the lambda at ``last_step``; lets a fresh scheduler
        resume mid-phase when no scheduler state was saved in the
        checkpoint (e.g. previous phase ran with ``scheduler: null``).

    Returns
    -------
    LambdaLR
        A PyTorch scheduler that multiplies each param group's base LR
        by the lambda returned from the WSD schedule.
    """
    def _lambda(
        current_step: int,
        *,
        num_warmup_steps: int,
        num_stable_steps: int,
        num_decay_steps: int,
    ):
        # Wrap around so the schedule is cyclic
        _current_step = current_step % (num_warmup_steps + num_stable_steps + num_decay_steps)

        # Phase 1: linear warmup
        if _current_step < num_warmup_steps:
            return float(_current_step) / float(max(1, num_warmup_steps))

        # Phase 2: constant learning rate
        if _current_step < num_warmup_steps + num_stable_steps:
            return 1.0

        # Phase 3: cosine decay from 1.0 to 0.0
        progress = float(_current_step - num_warmup_steps - num_stable_steps) / float(max(1, num_decay_steps))
        value = max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
        return value

    lr_lambda = partial(
        _lambda,
        num_warmup_steps=num_warmup_steps,
        num_stable_steps=num_stable_steps,
        num_decay_steps=num_decay_steps
    )
    return LambdaLR(optimizer, lr_lambda, last_epoch=last_step - 1)
