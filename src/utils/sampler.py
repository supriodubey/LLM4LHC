"""
Custom batch samplers for multi-process / multi-dataset training.

In JetLLM training, multiple physics processes (e.g. ttbar, Z+jets) are
stored as separate sub-datasets inside a single ``ConcatDataset``.  The
sampler must ensure that every epoch exposes a balanced number of events
from each process, and -- depending on the configuration -- each batch
either contains events from a single process or is a mixed-process batch.

The :class:`MultiDatasetBatchSampler` handles these requirements and
supports three ordering strategies (``interleaved`` / ``sequential`` /
``random``) plus an optional per-process grouping so that same-process
micro-batches stay contiguous across gradient-accumulation windows.
"""

import torch
from torch.utils.data import BatchSampler

from typing import Iterator, List, Literal, Sequence, Optional

import random


BatchProcessOrder = Literal["interleaved", "sequential", "random"]
_VALID_ORDERS: tuple[str, ...] = ("interleaved", "sequential", "random")


class MultiDatasetBatchSampler(BatchSampler):
    """Yield balanced batches from multiple concatenated datasets.

    Under DDP (``world_size > 1``) the schedule is **rank-aligned**:
    every rank yields a batch of the *same* physics process at every
    local step, but each rank holds a disjoint 1/world_size slice of
    that process's events (partitioned by ``full[rank::world_size]``).
    This is required for correctness — without it, ``allreduce`` at the
    optimizer step would average gradients from different processes
    across ranks, silently violating ``same_process_grad_accum``
    semantics — and it also fixes the per-step shape divergence that
    causes straggler waits and per-rank compile-cache divergence.
    Per-batch process attribution is read off the batch itself
    (``batch["proc_idx"][0]`` is the canonical ``proc_id``) — the
    sampler does not expose a parallel index list, so consumers cannot
    confuse the sampler's positional view with the canonical id.

    Parameters
    ----------
    dataset_lengths : Sequence[int]
        Number of events in each sub-dataset (physics process).
    shuffle : bool
        Whether to shuffle indices within each sub-dataset every epoch.
    batch_size : int
        Number of events per batch.
    drop_last : bool
        If True, align the per-dataset size to a multiple of ``batch_size``
        so every batch is full.
    seed : int or None
        Random seed for reproducibility.
    one_process_per_batch : bool
        If True, every batch contains events from **one** dataset only.
        If False, events from all datasets are mixed into each batch;
        per-process attribution is then impossible (the canonical
        ``batch["proc_idx"]`` will hold heterogeneous values), so the
        val/test paths pin this flag to ``True``.
    batch_process_order : {"interleaved", "sequential", "random"}
        Only relevant when ``one_process_per_batch=True``.
        - ``interleaved``: process-batches cycle one-by-one across datasets
          (ds0, ds1, ds2, ds0, ds1, ds2, ...).
        - ``sequential``: all batches of ds0, then all of ds1, then ds2, ...
        - ``random``: uniform permutation of the combined batch list.
          Same-process back-to-back is allowed. The permutation is driven
          by a *rank-shared* RNG so every rank picks the same process
          sequence; only the per-rank event shuffle differs.
    group_size : int
        Only relevant when ``one_process_per_batch=True``. When >1, per
        dataset the batches are split into consecutive groups of
        ``group_size`` same-process micro-batches; the ``batch_process_order``
        policy is applied over **groups** rather than individual batches,
        and each group is flattened back into its ``group_size`` batches
        when emitted. Intended to pair with
        ``gradient_accumulation_steps`` so every optimizer step sees
        ``group_size`` consecutive same-process micro-batches (equivalent
        to running at ``group_size * batch_size`` on a larger GPU).
        Under DDP, all ranks stay on the same process for those
        ``group_size`` micro-batches together, so the ``allreduce`` at
        the optimizer step averages a same-process gradient.
    """

    def __init__(
        self,
        dataset_lengths: Sequence[int],
        shuffle: bool,
        batch_size: int,
        drop_last: bool = False,
        seed: int | None = None,
        one_process_per_batch: bool = True,
        batch_process_order: BatchProcessOrder = "interleaved",
        group_size: int = 1,
        rank: int = 0,
        world_size: int = 1,
        max_per_dataset_per_epoch: Optional[int] = None,
    ):
        self.shuffle = shuffle
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.seed = seed

        self.one_process_per_batch = one_process_per_batch
        if batch_process_order not in _VALID_ORDERS:
            raise ValueError(
                f"batch_process_order={batch_process_order!r} is not valid. "
                f"Accepted values: {list(_VALID_ORDERS)}."
            )
        self.batch_process_order = batch_process_order

        if not isinstance(group_size, int) or group_size < 1:
            raise ValueError(
                f"group_size must be a positive integer, got {group_size!r}."
            )
        if group_size > 1 and not one_process_per_batch:
            raise ValueError(
                "group_size>1 requires one_process_per_batch=True "
                "(same-process grouping is meaningless with mixed-process "
                "batches)."
            )
        self.group_size = group_size

        # DDP: each rank gets a disjoint subset of batches via strided partitioning
        self.rank = rank
        self.world_size = world_size
        self.epoch = 0  # Incremented via set_epoch() to vary shuffling per epoch

        self.dataset_lengths = list(dataset_lengths)

        # Balance: truncate every dataset to the length of the smallest one
        # so each process contributes equally per epoch.
        if self.drop_last:
            self.common_size = (min(self.dataset_lengths) // self.batch_size) * self.batch_size
        else:
            self.common_size = min(self.dataset_lengths)
        self.max_per_ds = max_per_dataset_per_epoch
        self.n_datasets = len(self.dataset_lengths)

        # Validate group_size against per-dataset batch budget
        if self.group_size > 1:
            batches_per_ds = self._eff_size() // self.batch_size
            if self.group_size > batches_per_ds:
                raise ValueError(
                    f"group_size={self.group_size} exceeds per-dataset batch "
                    f"budget (batches_per_ds={batches_per_ds} at batch_size="
                    f"{self.batch_size}, eff_size={self._eff_size()}). "
                    "Reduce group_size or gradient_accumulation_steps, or "
                    "raise the per-dataset sample count."
                )

        # Compute index offsets into the underlying ConcatDataset
        self.offsets = [0]
        for n in self.dataset_lengths:
            self.offsets.append(self.offsets[-1] + n)

        if self.shuffle:
            self.rng = random.Random(self.seed)

    def _eff_size(self) -> int:
        eff = self.common_size
        if self.max_per_ds is not None:
            eff = min(eff, self.max_per_ds)
            if self.drop_last:
                eff = (eff // self.batch_size) * self.batch_size
        return eff

    def _group_stride(self) -> int:
        """Per-dataset sample budget aligned to `group_size * batch_size`.

        When `group_size=1` this is identical to `_eff_size()` (up to the
        `drop_last` alignment already baked in). When `group_size>1` we
        additionally drop the trailing partial group so every emitted
        group is full.
        """
        eff = self._eff_size()
        if self.group_size == 1:
            return eff
        group_samples = self.group_size * self.batch_size
        return (eff // group_samples) * group_samples

    def set_epoch(self, epoch: int):
        """Set the epoch number to vary shuffling across DDP ranks and epochs.

        Must be called before each epoch in DDP mode so that each rank
        sees a different (but reproducible) data order per epoch.
        """
        self.epoch = epoch

    def _per_rank_stride(self) -> int:
        """Per-rank, per-dataset event budget aligned to ``batch_size``
        (and ``group_size * batch_size`` when ``group_size > 1``).

        Each rank holds a disjoint 1/world_size slice of every dataset
        (see ``__iter__``). This method returns the largest aligned
        slice size that lets every rank yield the same number of full
        (or full-group) batches per dataset — required so that DDP
        allreduce / gather operations agree on batch counts across
        ranks.

        Raises ``ValueError`` when the per-rank slice is too small to
        form even one full batch (or full group). This catches the
        common DDP misconfiguration where ``world_size * batch_size``
        exceeds the smallest dataset's event count — the silent
        alternative is an empty loader yielding ``NaN`` val_loss and
        spurious early-stopping (see
        the fail-loud config rule).
        """
        per_rank_eff = self._eff_size() // self.world_size
        align = self.batch_size if self.group_size == 1 else self.group_size * self.batch_size
        stride = (per_rank_eff // align) * align
        if stride == 0:
            raise ValueError(
                f"MultiDatasetBatchSampler: per-rank stride is zero "
                f"(per_rank_eff={per_rank_eff} < align={align}). "
                f"world_size={self.world_size}, batch_size={self.batch_size}, "
                f"group_size={self.group_size}, eff_size={self._eff_size()}, "
                f"min(dataset_lengths)={min(self.dataset_lengths)}. "
                f"Reduce batch_size, group_size, or world_size — or use a "
                f"larger dataset (subsample / split). With rank-aligned "
                f"event partitioning, every rank holds 1/world_size of each "
                f"process's events, so world_size*batch_size must not exceed "
                f"the smallest per-process event count."
            )
        return stride

    def __iter__(self) -> Iterator[List[int]]:
        # Two RNG streams. ``order_rng`` is *rank-shared*: identical seed
        # on every rank, so the global process schedule (especially the
        # ``random`` permutation) is the same on every rank — every rank
        # is on the same physics process at the same step. ``event_rng``
        # is *rank-private*: different seed per rank, so the per-rank
        # shuffle of each process's event slice is rank-disjoint.
        order_seed = (self.seed or 0) + self.epoch
        event_seed = (self.seed or 0) + self.epoch * self.world_size + self.rank
        order_rng = random.Random(order_seed) if self.shuffle else None
        event_rng = random.Random(event_seed) if self.shuffle else None

        per_rank_stride = self._per_rank_stride()
        per_rank_eff = self._eff_size() // self.world_size

        # Build per-dataset, rank-disjoint event indices. Every rank
        # holds ``full[self.rank::self.world_size]`` of each dataset's
        # event range — guaranteed disjoint across ranks. Combined with
        # the rank-shared process schedule below, every rank is on the
        # same process at the same step but with different events.
        ds_idx: list[list[int]] = []
        for i_ds, ds_len in enumerate(self.dataset_lengths):
            start = self.offsets[i_ds]
            full = list(range(start, start + ds_len))
            rank_slice = full[self.rank::self.world_size]
            if event_rng is not None:
                event_rng.shuffle(rank_slice)
            ds_idx.append(rank_slice[:per_rank_stride])

        batches: list[list[int]] = []
        if self.one_process_per_batch:
            # Per-rank groups: each group is group_size consecutive
            # same-process batches built from this rank's event slice.
            group_samples = self.group_size * self.batch_size
            ds_groups: list[list[list[list[int]]]] = []
            for i_ds in range(self.n_datasets):
                groups: list[list[list[int]]] = []
                for g_start in range(0, per_rank_stride, group_samples):
                    group = [
                        ds_idx[i_ds][g_start + b * self.batch_size :
                                     g_start + (b + 1) * self.batch_size]
                        for b in range(self.group_size)
                    ]
                    groups.append(group)
                ds_groups.append(groups)

            if self.batch_process_order == "interleaved":
                # Round-robin over groups: ds0-g0, ds1-g0, ..., ds0-g1, ...
                # Identical on every rank (no RNG involved).
                n_groups = len(ds_groups[0]) if ds_groups else 0
                for i_g in range(n_groups):
                    for i_ds in range(self.n_datasets):
                        batches.extend(ds_groups[i_ds][i_g])
            elif self.batch_process_order == "sequential":
                # All groups of ds0, then ds1, then ... Identical on
                # every rank (no RNG involved).
                for i_ds in range(self.n_datasets):
                    for group in ds_groups[i_ds]:
                        batches.extend(group)
            else:  # "random"
                # Single rank-shared permutation of slot→process
                # assignments; each rank pops the next group from its
                # own per-rank queue for that process. Schedule of
                # processes per slot is identical on every rank;
                # contents differ.
                slot_proc: list[int] = []
                for i_ds in range(self.n_datasets):
                    slot_proc.extend([i_ds] * len(ds_groups[i_ds]))
                if order_rng is not None:
                    order_rng.shuffle(slot_proc)
                cursors = [0] * self.n_datasets
                for i_ds in slot_proc:
                    batches.extend(ds_groups[i_ds][cursors[i_ds]])
                    cursors[i_ds] += 1
        else:
            # Mixed batches: flatten this rank's event slice and batch
            # across datasets. Per-process attribution is impossible
            # for these batches; consumers that require it (val/test
            # paths) pin ``one_process_per_batch=True`` upstream.
            flat = [x for sublist in ds_idx for x in sublist]
            if event_rng is not None:
                event_rng.shuffle(flat)
            n_total = per_rank_eff * self.n_datasets
            for i_batch in range(0, n_total, self.batch_size):
                end = i_batch + self.batch_size
                if end > len(flat):
                    break
                batches.append(flat[i_batch:end])

        # No final ``[rank::world_size]`` stride — event-level
        # partitioning has already happened above. Every rank's
        # ``batches`` list is rank-disjoint by construction. Per-batch
        # process identity is read off the batch itself
        # (``batch["proc_idx"]``) by consumers; the sampler does not
        # expose a parallel index list.
        yield from batches

    def __len__(self) -> int:
        per_rank_stride = self._per_rank_stride()
        per_rank_eff = self._eff_size() // self.world_size
        if self.one_process_per_batch:
            return (per_rank_stride // self.batch_size) * self.n_datasets
        return (per_rank_eff * self.n_datasets) // self.batch_size


def resolve_sampler_order_and_group(
    *,
    one_process_per_batch: bool,
    batch_process_order: str,
    same_process_grad_accum: int | str,
    gradient_accumulation_steps: int,
) -> tuple[str, int]:
    """Resolve the user-facing config knobs to concrete sampler arguments.

    Returns ``(batch_process_order, group_size)``.

    Raises
    ------
    ValueError
        On any of:
        - unknown ``batch_process_order`` value,
        - ``one_process_per_batch=False`` with a non-default
          ``batch_process_order`` or ``same_process_grad_accum``,
        - ``same_process_grad_accum`` (int) that does not divide
          ``gradient_accumulation_steps``.
    """
    if batch_process_order not in _VALID_ORDERS:
        raise ValueError(
            f"training.batch_process_order={batch_process_order!r} is "
            f"not valid. Accepted values: {list(_VALID_ORDERS)}."
        )

    # Mixed-batch path: both new knobs must be at their no-op defaults.
    if not one_process_per_batch:
        if batch_process_order != "interleaved":
            raise ValueError(
                "training.batch_process_order is only meaningful when "
                "training.one_process_per_batch=True. Set "
                "batch_process_order=\"interleaved\" (the default) or "
                "enable one_process_per_batch."
            )
        if not (same_process_grad_accum == 1 or same_process_grad_accum == "auto"):
            raise ValueError(
                "training.same_process_grad_accum is only meaningful when "
                "training.one_process_per_batch=True. Leave it at 1 (or "
                "\"auto\") or enable one_process_per_batch."
            )
        return batch_process_order, 1

    # one_process_per_batch=True — resolve same_process_grad_accum.
    if same_process_grad_accum == "auto":
        group_size = max(1, int(gradient_accumulation_steps))
    elif isinstance(same_process_grad_accum, bool):
        # bool is an int subclass — reject explicitly so typos don't
        # resolve to 0/1 silently.
        raise ValueError(
            "training.same_process_grad_accum must be an int or the string "
            f"\"auto\", got a bool ({same_process_grad_accum!r})."
        )
    elif isinstance(same_process_grad_accum, int):
        if same_process_grad_accum < 1:
            raise ValueError(
                f"training.same_process_grad_accum must be >=1, got "
                f"{same_process_grad_accum}."
            )
        group_size = same_process_grad_accum
    else:
        raise ValueError(
            f"training.same_process_grad_accum={same_process_grad_accum!r} "
            "must be an int >=1 or the string \"auto\"."
        )

    # group_size must divide gradient_accumulation_steps (so K_cross is integer).
    accum = max(1, int(gradient_accumulation_steps))
    if accum % group_size != 0:
        raise ValueError(
            f"training.same_process_grad_accum={group_size} does not divide "
            f"training.gradient_accumulation_steps={accum}. Pick a divisor "
            f"of {accum} (divisors: "
            f"{sorted(d for d in range(1, accum + 1) if accum % d == 0)})."
        )

    return batch_process_order, group_size
