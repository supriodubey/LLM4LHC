"""
Base dataset class for the JetLLM framework.

This module defines the per-process dataset abstraction that sits between raw
physics data files and PyTorch DataLoaders:

    - ``BaseDataset`` -- holds event data (train/val/test/gen splits) for a
      single physics process, handles coordinate conversions between physical
      four-momenta and the model's internal representation, and wraps data
      into PyTorch Datasets via ``DatasetWrapper``.

    - ``DatasetPlottingConfig`` -- a lightweight dataclass that stores
      per-process plotting metadata (particle names, axis ranges, virtual
      particle definitions).

    - ``DatasetWrapper`` -- a minimal PyTorch ``Dataset`` that pairs event
      tensors with static (process-level) data for the DataLoader.
"""

from typing import Optional, List

import numpy as np
import torch

from omegaconf import OmegaConf

from dataclasses import dataclass, field

from src.data.static_data import StaticData
from src.utils.coordinates import BaseCoordinates

from torch.utils.data import Dataset

@dataclass
class DatasetPlottingConfig:
    """Per-process configuration for evaluation plots.

    Attributes:
        plot_title: LaTeX-formatted title shown on plots.
        obs_names_index: Human-readable names for each particle's kinematic
            observables (used as axis labels).
        virtual_components: Each entry is a list of particle indices whose
            four-momenta are summed to form a virtual (intermediate) particle
            (e.g. [0, 1] for a W boson reconstructed from two jets).
        virtual_names: One LaTeX **stem** per virtual (e.g. ``"ee"``,
            ``r"t\\bar t"``). The plotter fills the ``{}`` placeholder in
            each coord's ``component_names`` template with this stem, so
            every axis label is coord-aware. Length must equal
            ``len(virtual_components)``.
        virtual_coords: Registry key for the coord system used by
            ``plot_virtual_preprocessed``. Must be a key in
            ``src.utils.coordinates.COORDINATES``. The other virtual plots
            (``plot_virtual_fourmomenta`` / ``_observables`` /
            ``_delta`` / ``_deta_dphi``) are physics-locked and ignore
            this field.
        fourmomentum_ranges: Optional (E, px, py, pz) axis ranges.
        jetmomentum_ranges: Optional axis ranges for (pT, φ, η, m) plots.
        virtual_ranges: Optional axis ranges for ``plot_virtual_observables``
            (length = 4 * len(virtual_components), in (pT, φ, η, m) units).
    """
    plot_title: str
    obs_names_index: list[str]

    virtual_components: list[list[int]] = field(default_factory=list)  # Indices determine how to compute the virtual particles
    virtual_names: list[str] = field(default_factory=list)  # LaTeX stems, one per virtual
    virtual_coords: str = "LogPxLogPyLogPzLogM2"

    fourmomentum_ranges: Optional[list[float]] = None
    jetmomentum_ranges: Optional[list[float]] = None
    virtual_ranges: Optional[list[list[float]]] = None

    def __post_init__(self):
        # One stem per virtual
        assert len(self.virtual_names) == len(self.virtual_components), (
            f"virtual_names has {len(self.virtual_names)} stems but "
            f"virtual_components has {len(self.virtual_components)} entries; "
            f"expected one stem per virtual."
        )

        # Fail loud on an unknown virtual_coords key
        from src.utils.coordinates import COORDINATES
        if self.virtual_coords not in COORDINATES:
            raise ValueError(
                f"virtual_coords={self.virtual_coords!r} is not a registered "
                f"coord system. Valid keys: {sorted(COORDINATES)}."
            )

        if self.fourmomentum_ranges is not None:
            assert len(self.fourmomentum_ranges) == 4
        if self.jetmomentum_ranges is not None:
            assert len(self.jetmomentum_ranges) == 4
        if self.virtual_ranges is not None:
            assert len(self.virtual_ranges) == 4 * len(self.virtual_components)


class BaseDataset:
    """Represents one physics process's event data.

    Each ``BaseDataset`` instance manages the train/val/test/gen splits for a
    single process (e.g. ``pp -> ttbar``).  It handles:

        - Loading raw event files from disk
        - Coordinate transforms: four-momenta <-> model representation (e.g. pT/eta/phi)
        - Wrapping event tensors into PyTorch Datasets for the DataLoader
        - Storing per-process static data (e.g. process-conditional tokens)

    Subclasses must implement ``load``, ``to_fourmomenta``, ``add_generated_data``,
    and ``init_static_data``.
    """

    def __init__(
        self,
        coordinates: BaseCoordinates,
        data_path: str,
        on_shell_masses: Optional[List[float | None]] = None,
        pt_min: Optional[List[float] | float] = None,
        dtype: torch.dtype = torch.float32,
        plotting_config: Optional[DatasetPlottingConfig] = None,
    ):
        """
        Args:
            coordinates: Coordinate system for four-momentum <-> model representation.
            data_path: Path to the raw data file(s) on disk.
            on_shell_masses: Known masses for on-shell particles (None or negative
                means off-shell / unknown mass).  Used during coordinate transforms.
            pt_min: Optional per-particle minimum transverse momentum cut(s).
                When ``None`` (default), the coordinate system's own ``pt_cut``
                value is used for every particle.  Supply a list (or scalar)
                only to override per-particle values.
            dtype: Torch dtype for event tensors.
            plotting_config: Optional plotting metadata for evaluation plots.
        """
        self.coordinates = coordinates
        self.data_path = data_path
        self.on_shell_masses = on_shell_masses
        self.pt_min = pt_min

        self.dtype = dtype

        self.plotting_config = plotting_config

        self.proc_id: Optional[int] = None       # Integer ID for this process
        self.type_idx: Optional[list[int]] = None # Particle type indices (for token embedding)
        self.proc_desc = None                     # Human-readable process description

        self.n_momenta = None  # Number of final-state particles in this process

        self.static_data: StaticData = None  # Process-level static data (tokens, masks, etc.)

        # Event data tensors.  During training these are torch.FloatTensor;
        # after recover_raw_data they become numpy arrays for plotting.
        self.train_events: torch.FloatTensor | np.ndarray = None
        self.val_events: torch.FloatTensor | np.ndarray = None
        self.test_events: torch.FloatTensor | np.ndarray = None

        self.gen_events: np.ndarray = None  # Model-generated events (set during evaluation)

    @torch.no_grad()
    def load(self, cfg: OmegaConf, **kwargs):
        """Load event data from disk and populate train/val/test splits.
        Must be implemented by subclasses."""
        raise NotImplementedError()

    @torch.no_grad()
    def to_fourmomenta(self):
        """Convert stored events from model representation back to four-momenta.
        Must be implemented by subclasses."""
        raise NotImplementedError()

    def fourmomenta_to_x(self, fourmomenta: np.ndarray) -> np.ndarray:
        """Convert four-momenta (E, px, py, pz) to the model's coordinate representation.

        Applies the coordinate transform particle-by-particle, passing each
        particle's ``pt_min`` and ``on_shell_mass`` (if known) to the
        coordinate system.

        Args:
            fourmomenta: Array of shape (N_events, N_particles, 4).

        Returns:
            Transformed array in the same shape.
        """
        for i_momentum in range(self.n_momenta):
            _kwargs = {}
            # Only pass a per-particle pt_min if explicitly set (otherwise the
            # coordinate system injects its configured pt_cut).
            if self.pt_min is not None:
                _kwargs["pt_min"] = self.pt_min[i_momentum]
            # Only pass on_shell_mass if it is known and non-negative
            _on_shell_mass = None if self.on_shell_masses is None else self.on_shell_masses[i_momentum]
            if _on_shell_mass is not None and _on_shell_mass >= 0:
                _kwargs["on_shell_mass"] = _on_shell_mass

            fourmomenta[:, i_momentum] = self.coordinates.fourmomenta_to_x(fourmomenta[:, i_momentum], **_kwargs)

        return fourmomenta

    def x_to_fourmomenta(self, x: np.ndarray) -> np.ndarray:
        """Inverse of ``fourmomenta_to_x``: convert model coordinates back to
        four-momenta (E, px, py, pz).

        Args:
            x: Array of shape (N_events, N_particles, state_dim).

        Returns:
            Four-momenta array of shape (N_events, N_particles, 4).
        """
        for i_momentum in range(self.n_momenta):
            _kwargs = {}
            if self.pt_min is not None:
                _kwargs["pt_min"] = self.pt_min[i_momentum]
            _on_shell_mass = None if self.on_shell_masses is None else self.on_shell_masses[i_momentum]
            if _on_shell_mass is not None and _on_shell_mass >= 0:
                _kwargs["on_shell_mass"] = _on_shell_mass

            x[:, i_momentum] = self.coordinates.x_to_fourmomenta(x[:, i_momentum], **_kwargs)

        return x

    @torch.no_grad()
    def add_generated_data(self, gen_data: torch.FloatTensor):
        """Store model-generated events for this process.
        Must be implemented by subclasses."""
        raise NotImplementedError

    def init_static_data(self, **kwargs):
        """Build process-level static data (tokens, masks, etc.).
        Must be implemented by subclasses."""
        raise NotImplementedError()

    def get_train_dataset(self):
        """Wrap training events + static data into a PyTorch Dataset."""
        assert isinstance(self.train_events, torch.FloatTensor)
        return DatasetWrapper(self.train_events, self.static_data, proc_id=self.proc_id)

    def get_val_dataset(self):
        """Wrap validation events + static data into a PyTorch Dataset."""
        assert isinstance(self.val_events, torch.FloatTensor)
        return DatasetWrapper(self.val_events, self.static_data, proc_id=self.proc_id)

    def get_test_dataset(self):
        """Wrap test events + static data into a PyTorch Dataset."""
        assert isinstance(self.test_events, torch.FloatTensor)
        return DatasetWrapper(self.test_events, self.static_data, proc_id=self.proc_id)


class DatasetWrapper(Dataset):
    """Minimal PyTorch Dataset that pairs per-event tensors with process-level
    static data.

    Each sample is a dict with key ``"event"`` (the event tensor) plus all
    entries from ``static_data.data`` (e.g. process tokens, attention masks).
    The static data is shared across all events and not copied per sample.
    """

    def __init__(self, events: torch.Tensor, static_data: StaticData, proc_id: int | None = None):
        self.events = events
        self.static_data = static_data
        # Cached here (rather than walked via ``self.static_data``)
        # because SuffixStaticData may filter ``proc_idx`` to empty.
        self._proc_id_cached = proc_id

    def __len__(self):
        return self.events.shape[0]

    def __getitem__(self, idx):
        return {
            "event": self.events[idx],
            # Scalar proc_id — independent of whether static_data
            # carries a ``proc_idx`` tensor (it may be empty in a
            # SuffixStaticData when every ``proc_pos`` landed in the
            # prefix). The suffix-only collate reads this to look up
            # each event's prefix length in the KV cache.
            "proc_id": self._owner_proc_id,
            **self.static_data.data,  # Merge in static process-level data
        }

    def __getitems__(self, indices: list[int]):
        """Batched fetch — PyTorch's ``_MapDatasetFetcher`` calls this
        once per batch when present, collapsing B per-sample dict
        constructions into a single call and letting pickle dedupe the
        shared static-data references via its memo table. Every sample
        spreads the *same* :attr:`static_data.data` dict by reference,
        which preserves the identity-check fast path the collate uses
        to detect single-process batches (see
        ``src/experiments/partonlevel/data.py``).
        """
        sd = self.static_data.data
        pid = self._owner_proc_id
        return [
            {"event": self.events[idx], "proc_id": pid, **sd}
            for idx in indices
        ]

    @property
    def _owner_proc_id(self) -> int | None:
        """Best-effort proc_id for the parent :class:`BaseDataset`.

        ``BaseDataset`` already owns a ``proc_id`` attribute (assigned
        at load time). We re-expose it per-sample so downstream code
        (the suffix-only collate, mixed-proc batching) doesn't have to
        decode it from a possibly-filtered ``proc_idx`` tensor.
        """
        # The wrapper is built via ``BaseDataset.get_{train,val,test}_dataset``,
        # so the owning dataset is one frame up — but storing it on
        # the wrapper at construction is cleaner. See __init__ below.
        return getattr(self, "_proc_id_cached", None)