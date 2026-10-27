"""
Dataset of one process of the amplitude-regression experiment: AmplitudeDataset
(AmplitudeDatasetWrapper serves it to the samplers).

Each process folder of the amplitude data root holds
``data_{const,running}_alpha.npy`` with rows

    momenta (4 * n_part), alpha_s, |M|^2

where the particles are the two incoming partons (process-definition order)
followed by the outgoing particles (metadata "outgoing" order). Unlike the CFM
experiment, which generates the final state and therefore feeds outgoing
momenta only, the amplitude depends on the incoming momenta too: every
particle is a momentum slot of the sequence.

The event partition is the parton experiment's (``PartonDataset.load``),
applied row for row to momenta, log|M|^2 and alpha_s together:

  dynamic_subsample = cap  val = rows[t:t+v], test = rows[t+v:cap] (fixed),
                           train pool = rows[:t] + rows[cap:], a fresh draw per
                           epoch (t, v = cap * train_test_val[0], [1])
  subsample = n            rows[:n], split train / val / test in order
  held out (no finetune)   every row goes to test

``data.max_events_per_process`` (optional) reads only the first rows of each
file; it shortens the train pool, never the val / test slices.
"""

from __future__ import annotations

import os
from typing import List, Optional

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset

from src.data.static_data import StaticData
from src.experiments.dataset import DatasetPlottingConfig
from src.experiments.partonlevel.dataset import PartonDataset
from src.utils.coordinates import BaseCoordinates
from src.utils.logger import get_component_logger

# amplitude.alpha_s_input: where the event's log alpha_s enters the sequence
#   none         nowhere
#   particles    as the last input feature of every particle token
#   event_token  once, at <|event_start|> (EventGenerator alpha_s_embedding); no particle token carries it
ALPHA_S_INPUTS = ("none", "particles", "event_token")
# the former boolean values keep their meaning (configs of runs before the three-way option)
ALPHA_S_INPUT_FROM_BOOL = {False: "none", True: "particles"}


def alpha_s_input_mode(value: bool | str) -> str:
    """The validated amplitude.alpha_s_input: one of ALPHA_S_INPUTS, or a former boolean mapped by
    ALPHA_S_INPUT_FROM_BOOL; anything else raises."""
    if isinstance(value, bool):
        return ALPHA_S_INPUT_FROM_BOOL[value]
    if value not in ALPHA_S_INPUTS:
        raise ValueError(f"amplitude.alpha_s_input={value!r}; valid: {list(ALPHA_S_INPUTS)} "
                         f"(or the former booleans: {ALPHA_S_INPUT_FROM_BOOL})")
    return value


def to_partonic_frame(p: np.ndarray, n_incoming: int = 2) -> np.ndarray:
    """(events, particles, 4) (E, px, py, pz) -> (events, particles, 5): every
    four-vector boosted along the beam into the partonic rest frame and divided
    by sqrt(shat), then log(shat / GeV^2) appended to each particle.
    |M|^2 is Lorentz invariant, so the dropped longitudinal boost carries no
    information about it, and |M_{2->n}|^2 = shat^(2-n) F(dimensionless), so
    the energy enters once, as log shat. Invariants: p'_i.p'_j = p_i.p_j / shat."""
    if p.shape[0] == 0:                        # e.g. the train / val split of a held-out process
        return np.zeros(p.shape[:2] + (5,), dtype=p.dtype)
    P = p[:, :n_incoming].sum(axis=1)                                   # (events, 4)
    if not np.allclose(P[:, 1:3], 0.0, atol=1e-6 * P[:, 0].max()):
        raise ValueError("incoming partons carry transverse momentum; the partonic frame "
                         "needs them along the beam")
    shat = P[:, 0] ** 2 - P[:, 3] ** 2
    beta = (P[:, 3] / P[:, 0])[:, None]
    gamma = 1.0 / np.sqrt(1.0 - beta ** 2)
    e, pz = p[..., 0], p[..., 3]
    q = np.stack([gamma * (e - beta * pz), p[..., 1], p[..., 2], gamma * (pz - beta * e)], axis=-1)
    q /= np.sqrt(shat)[:, None, None]
    log_shat = np.broadcast_to(np.log(shat)[:, None, None], q.shape[:2] + (1,))
    return np.concatenate([q, log_shat], axis=-1)


class AmplitudeDataset(PartonDataset):
    """One process: momenta of all particles, log|M|^2 and alpha_s per event.

    Attributes beyond PartonDataset:
        n_incoming: always 2 (checked at load).
        {train,val,test}_log_me2, {train,val,test}_alpha_s: per-event float64
            arrays, partitioned exactly like the momenta.
        mu_n, sigma: target standardisation, set by AmplitudeData after all
            processes are loaded; target = (log|M|^2 - mu_n) / sigma.
        log_alpha_mean, log_alpha_sd: standardisation of log alpha_s (training
            events), the per-event input of the particle adapter and of the
            alpha_s token (amplitude.alpha_s_input=event_token).
    """

    def __init__(
        self,
        coordinates: BaseCoordinates,
        data_path: str,
        masses: List[float],
        proc_id: int,
        type_idx: List[int],
        proc_str: str,
        madgraph_process: str,
        n_incoming: int,
        dtype: torch.dtype = torch.float32,
        plotting_config: Optional[DatasetPlottingConfig] = None,
    ):
        super().__init__(
            coordinates=coordinates,
            data_path=data_path,
            on_shell_masses=masses,
            proc_id=proc_id,
            type_idx=type_idx,
            proc_str=proc_str,
            madgraph_process=madgraph_process,
            mass_value=None,
            dtype=dtype,
            plotting_config=plotting_config,
        )
        if n_incoming != 2:
            raise ValueError(f"{data_path}: {n_incoming} incoming particles; the amplitude "
                             "sequence places exactly two incoming partons first")
        self.n_incoming = n_incoming
        self.n_final = len(type_idx) - n_incoming
        # index of the first outgoing momentum slot: n_incoming, or 0 when load()
        # drops the incoming slots (amplitude.incoming_slots=false)
        self.first_outgoing_slot = n_incoming
        self.mu_n: Optional[float] = None
        self.sigma: Optional[float] = None
        self.log_alpha_mean: Optional[float] = None
        self.log_alpha_sd: Optional[float] = None

    @staticmethod
    def partition(n_rows: int, cfg: OmegaConf, exclude_from_training: bool,
                  finetune: bool = False) -> dict:
        """Row indices of train / val / test, following PartonDataset.load. A
        held-out process gets all rows as test, or with ``finetune``
        (embed_finetuning) the training partition, as in PartonDataset.load."""
        ratios = list(cfg.data.train_test_val)
        subsample = cfg.data.get("subsample", None)
        dyn = cfg.data.get("dynamic_subsample", None) if subsample is None else None
        if subsample is not None:
            if subsample > n_rows:
                raise ValueError(f"data.subsample={subsample} exceeds {n_rows} rows")
            n_rows = int(subsample)
        rows = np.arange(n_rows)
        if exclude_from_training and not finetune:
            return {"train": rows[:0], "val": rows[:0], "test": rows}
        if dyn is not None:
            cap = int(dyn)
            if cap > n_rows:
                raise ValueError(f"dynamic_subsample={cap:,} exceeds {n_rows:,} rows")
            t, v = int(cap * ratios[0]), int(cap * ratios[1])
            return {"train": np.concatenate([rows[:t], rows[cap:]]),
                    "val": rows[t:t + v], "test": rows[t + v:cap]}
        # standard split: PartonDataset.load uses train_test_val[-1] for val
        t, v = int(n_rows * ratios[0]), int(n_rows * ratios[-1])
        return {"train": rows[:t], "val": rows[t:t + v], "test": rows[t + v:]}

    @staticmethod
    def cap_splits(parts: dict, cfg: OmegaConf) -> dict:
        """Keep only the first rows of the fixed slices:
        ``data.max_val_events_per_process`` (validation runs every epoch over
        every training process: 20k each would cost several training epochs)
        and ``data.max_test_events_per_process`` (a held-out process otherwise
        loads all its events)."""
        for split, key in (("val", "max_val_events_per_process"), ("test", "max_test_events_per_process")):
            cap = cfg.data.get(key, None)
            if cap is not None:
                parts = {**parts, split: parts[split][: int(cap)]}
        return parts

    @torch.no_grad()
    def load(self, cfg: OmegaConf, exclude_from_training: bool = False,
             finetune_split: Optional[List[float]] = None):
        finetune = finetune_split is not None
        if finetune and (not exclude_from_training
                         or list(finetune_split) != list(cfg.data.train_test_val)):
            raise ValueError("finetune_split is for held-out processes and equals "
                             "data.train_test_val (as PartonExperiment.init_data)")
        # held-out with embed_finetuning: kept out of the main training and
        # validation sets (PartonData._get_concat_*), used by the finetune only
        self.is_finetune_excluded = bool(exclude_from_training and finetune)
        if cfg.data.get("n_train", None) is not None:
            raise ValueError("data.n_train (finetune data-efficiency subsets) is not implemented "
                             "for the amplitude experiment; use subsample / dynamic_subsample")
        log = get_component_logger("process", os.path.basename(os.path.dirname(self.data_path)))
        raw = np.load(self.data_path, mmap_mode="r")
        n_cols = raw.shape[1]
        n_part = (n_cols - 2) // 4
        if 4 * n_part + 2 != n_cols or n_part != len(self.type_idx):
            raise ValueError(f"{self.data_path}: {n_cols} columns do not match "
                             f"{len(self.type_idx)} particles x 4 + alpha_s + |M|^2")
        max_rows = cfg.data.get("max_events_per_process", None)
        n_rows = raw.shape[0] if max_rows is None else min(int(max_rows), raw.shape[0])
        parts = self.cap_splits(self.partition(n_rows, cfg, exclude_from_training, finetune), cfg)
        # contiguous read of the rows in use, then one gather per split
        used = int(max(int(p.max()) + 1 if p.size else 0 for p in parts.values()))
        block = np.asarray(raw[:used], dtype=np.float64)
        me2 = block[:, -1]
        if not np.all(me2 > 0):
            raise ValueError(f"{self.data_path}: non-positive |M|^2 in the rows used")
        self.n_momenta = n_part
        for name, idx in parts.items():
            mom = self.fourmomenta_to_x(block[idx, : 4 * n_part].reshape(-1, n_part, 4).copy())
            if cfg.amplitude.momentum_scaling == "partonic_frame":     # Fourmomenta: identity above
                mom = to_partonic_frame(mom, self.n_incoming)
            if not cfg.amplitude.incoming_slots:
                # outgoing particles only, as the cfm_head: the incoming momenta follow from
                # momentum conservation, their flavours from the process conditioning
                mom = mom[:, self.n_incoming:]
            if alpha_s_input_mode(cfg.amplitude.alpha_s_input) == "particles":
                # log alpha_s of the event as the last feature of every momentum token
                la = np.log(block[idx, 4 * n_part])[:, None, None]
                mom = np.concatenate([mom, np.broadcast_to(la, mom.shape[:2] + (1,))], axis=-1)
            setattr(self, f"{name}_events", torch.from_numpy(np.ascontiguousarray(mom)).to(self.dtype))
            setattr(self, f"{name}_log_me2", np.log(me2[idx]))
            setattr(self, f"{name}_alpha_s", block[idx, 4 * n_part])
        if not cfg.amplitude.incoming_slots:
            self.n_momenta = self.n_final
            self.type_idx = list(self.type_idx[self.n_incoming:])
            self.on_shell_masses = list(self.on_shell_masses[self.n_incoming:])
            self.first_outgoing_slot = 0
        log.info(f"Amplitude data {self.data_path}: train {len(parts['train']):,}, "
                 f"val {len(parts['val']):,}, test {len(parts['test']):,} events"
                 + (" [held out]" if exclude_from_training else ""))

    def _wrap(self, split: str) -> "AmplitudeDatasetWrapper":
        if self.mu_n is None or self.sigma is None or self.log_alpha_sd is None:
            raise RuntimeError("standardisation not set (AmplitudeData fits it after loading)")
        events = getattr(self, f"{split}_events")
        target = (getattr(self, f"{split}_log_me2") - self.mu_n) / self.sigma
        return AmplitudeDatasetWrapper(
            events, torch.from_numpy(target).to(self.dtype),
            torch.from_numpy((np.log(getattr(self, f"{split}_alpha_s")) - self.log_alpha_mean)
                             / self.log_alpha_sd).to(self.dtype),
            self.static_data, proc_id=self.proc_id)

    def get_train_dataset(self):
        return self._wrap("train")

    def get_val_dataset(self):
        return self._wrap("val")

    def get_test_dataset(self):
        return self._wrap("test")


class AmplitudeDatasetWrapper(Dataset):
    """DatasetWrapper plus the per-event regression target and log alpha_s.

    Samples spread the process's static data by reference, exactly as
    DatasetWrapper does, so the collate's single-process fast path still
    detects single-process batches by object identity.
    """

    def __init__(self, events: torch.Tensor, target: torch.Tensor, log_alpha_s: torch.Tensor,
                 static_data: StaticData, proc_id: int | None = None):
        if not (len(events) == len(target) == len(log_alpha_s)):
            raise ValueError("events, target and log_alpha_s must have one row per event")
        self.events, self.target, self.log_alpha_s = events, target, log_alpha_s
        self.static_data = static_data
        self._proc_id_cached = proc_id

    def __len__(self):
        return self.events.shape[0]

    def __getitem__(self, idx):
        return self.__getitems__([idx])[0]

    def __getitems__(self, indices: list[int]):
        sd = self.static_data.data
        pid = self._proc_id_cached
        return [{"event": self.events[i], "amp_target": self.target[i],
                 "log_alpha_s": self.log_alpha_s[i], "proc_id": pid, **sd}
                for i in indices]

    @property
    def _owner_proc_id(self) -> int | None:
        return self._proc_id_cached
