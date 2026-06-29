"""
Invertible coordinate transforms used in data preprocessing.

The Conditional Flow Matching (CFM) model works in a *preprocessed* latent
space rather than in raw 4-momenta.  This module provides the building-block
transforms that convert between the Cartesian 4-momentum representation
``(E, px, py, pz)`` and various latent representations that have better
numerical properties for generative modelling.

Available transforms
--------------------
* :class:`EmptyTransform` -- identity (no-op), used by the ``Fourmomenta``
  coordinate system.
* :class:`EPPP_to_LogPtPhiEtaLogM2` -- maps ``(E, px, py, pz)`` to
  ``(log pT, phi, eta, log m^2)``.  Taking the log of pT and m^2
  compresses the wide dynamic range typical in collider data and makes the
  distributions closer to Gaussian.  Phi is the only periodic component.
* :class:`EPPP_to_LogPxLogPyLogPzLogM2` -- maps ``(E, px, py, pz)`` to a
  sign-preserving log representation ``(sign(pi) * log(1 + |pi|), log m^2)``
  that handles both positive and negative momentum components.
* :class:`EPPP_to_PtPhiEtaM` -- maps ``(E, px, py, pz)`` to
  ``(pT, phi, eta, m)``. Physical detector coordinates with a linear
  mass axis; useful as the fixed-coord representation for physics-locked
  plots and also available as a training coord.

Normalization helpers
---------------------
* :func:`normalize` / :func:`revert_normalization` -- simple z-score
  standardization and its inverse.

All transforms operate on **NumPy arrays** because they are applied once
during data loading (not during training), so GPU acceleration is not needed.
"""

import numpy as np

import torch
from src.utils.logger import LOGGER

from typing import Optional

from src.utils.momenta import (
    shift_right_np,
    EPS2,
    CUTOFF,
    stable_arctanh_np,
    fourmomenta_to_PtPhiEtaM_np,
    PtPhiEtaM_to_fourmomenta_np,
)


class BaseTransform:
    """Abstract base class for invertible coordinate transforms.

    Every subclass must implement :meth:`forward` and :meth:`inverse` such
    that ``inverse(forward(x)) == x`` (up to floating-point precision).
    The transforms are composed into chains inside
    :class:`~src.utils.coordinates.BaseCoordinates` to build full
    preprocessing pipelines.
    """

    def forward(self, x: np.ndarray, **kwargs) -> np.ndarray:
        raise NotImplementedError()

    def inverse(self, x: np.ndarray, **kwargs) -> np.ndarray:
        raise NotImplementedError()


class EmptyTransform(BaseTransform):
    """Identity transform -- passes data through unchanged.

    Used by the ``Fourmomenta`` coordinate system where no preprocessing
    is needed.
    """

    def forward(self, x: np.ndarray, **kwargs) -> np.ndarray:
        return x

    def inverse(self, x: np.ndarray, **kwargs) -> np.ndarray:
        return x


class EPPP_to_LogPtPhiEtaLogM2(BaseTransform):
    """Transform (E, px, py, pz) <-> (log pT, phi, eta, log m^2).

    Forward direction:
        1. pT   = sqrt(px^2 + py^2)
        2. phi  = atan2(py, px)          -- azimuthal angle in [-pi, pi]
        3. eta  = arctanh(pz / |p|)      -- pseudorapidity, clipped to CUTOFF
        4. m^2  = E^2 - |p|^2            -- Lorentz-invariant mass squared
        5. Apply log to pT and m^2 to compress the dynamic range.

    The ``pt_min`` parameter allows subtracting a known minimum pT before
    taking the log (useful when there is a generation-level cut).  The
    ``log_pt_regulator`` parameter is the epsilon added inside the log pT
    transform (``log(pT - pt_min + log_pt_regulator)``) to keep the argument
    positive; it defaults to the module-level ``EPS2``.  The
    ``on_shell_mass`` parameter overrides the mass with a fixed value for
    particles whose mass is known (e.g. electrons, muons).
    """

    def __init__(self):
        pass

    def forward(self, eppp: np.ndarray, pt_min: float=0., log_pt_regulator: float=EPS2, on_shell_mass: Optional[float]=None, **kwargs) -> np.ndarray:
        E, px, py, pz = shift_right_np(eppp)

        pt = np.sqrt(px**2 + py**2)
        phi = np.arctan2(py, px)
        p2 = px**2 + py**2 + pz**2
        p_abs = np.sqrt(p2)
        eta = stable_arctanh_np(pz / p_abs)
        eta = np.clip(eta, a_min=-CUTOFF, a_max=CUTOFF)

        if on_shell_mass is None:
            # Compute invariant mass squared from the 4-momentum
            m2 = E**2 - p2
            LOGGER.info(f"Samples in the dataset with a negative m2: {np.sum(m2 < 0)}. Flipping sign for those masses.")
            # Negative m^2 can arise from numerical noise; take abs to fix
            m2 = np.abs(m2)
            logm2 = np.log(m2 + EPS2)
        else:
            # Use a fixed on-shell mass (e.g. for leptons with known mass)
            m = np.full_like(E, on_shell_mass)
            logm2 = np.log(m**2 + EPS2)

        # Subtract pt_min and add log_pt_regulator to keep the argument of log positive
        pt_rel_cutoff = np.clip(pt - pt_min + log_pt_regulator, a_min=log_pt_regulator, a_max=None)
        logpt = np.log(pt_rel_cutoff)

        res = np.stack((logpt, phi, eta, logm2), axis=-1)
        if not np.isfinite(res).all():
            LOGGER.info(
                f"eta is finite: {np.isfinite(eta).all()},\npz is finite: {np.isfinite(pz).all()},\np_abs is finite: {np.isfinite(p_abs).all()},\n"
                f"E is finite: {np.isfinite(E).all()},\npx is finite: {np.isfinite(px).all()},\npy is finite: {np.isfinite(py).all()},\npz is finite: {np.isfinite(pz).all()},\n"
                f"logpt is finite: {np.isfinite(logpt).all()},\nphi is finite: {np.isfinite(phi).all()},\nlogm2 is finite: {np.isfinite(logm2).all()} "
            )
            raise AssertionError()

        return res

    def inverse(self, ptphietae: np.ndarray, pt_min: float=0., log_pt_regulator: float=EPS2, on_shell_mass: Optional[float]=None, **kwargs) -> np.ndarray:
        """Inverse: (log pT, phi, eta, log m^2) -> (E, px, py, pz)."""
        logpt, phi, eta, logm2 = shift_right_np(ptphietae)

        # Clamp eta to avoid overflow in sinh
        eta = np.clip(eta, a_min=-CUTOFF, a_max=CUTOFF)

        if on_shell_mass is None:
            # Invert log: m^2 = exp(logm2) - EPS2
            m2 = np.exp(np.clip(logm2, a_min=None, a_max=CUTOFF)) - EPS2
        else:
            m = np.full_like(logm2, on_shell_mass)
            m2 = m**2

        # Invert log and add back pt_min offset (subtracting the log pT regulator)
        pt_rel_cutoff = np.exp(np.clip(logpt, a_min=None, a_max=CUTOFF))
        pt = pt_rel_cutoff + pt_min - log_pt_regulator

        # Reconstruct Cartesian components from cylindrical coordinates
        px = pt * np.cos(phi)
        py = pt * np.sin(phi)
        pz = pt * np.sinh(eta)

        # Reconstruct energy from the mass-shell relation E^2 = |p|^2 + m^2
        E2 = px**2 + py**2 + pz**2 + m2
        E = np.sqrt(E2)

        return np.stack((E, px, py, pz), axis=-1)


class EPPP_to_LogPxLogPyLogPzLogM2(BaseTransform):
    """Transform (E, px, py, pz) <-> (sign-preserving log momenta, log m^2).

    Uses the sign-preserving log: ``sign(p) * log(1 + |p|)`` for each
    Cartesian momentum component.  This keeps the sign information while
    compressing the magnitude, and is invertible via ``sign * expm1(|x|)``.

    This representation has no periodic (angular) components, which
    simplifies the CFM base distribution (pure Gaussian) and trajectory
    interpolation.
    """

    def forward(self, eppp: np.ndarray, on_shell_mass: Optional[float]=None, **kwargs):
        E, px, py, pz = shift_right_np(eppp)

        p2 = px**2 + py**2 + pz**2

        if on_shell_mass is None:
            m2 = E**2 - p2
            LOGGER.info(f"Samples in the dataset with a negative m2: {np.sum(m2 < 0)}. Flipping sign for those masses.")
            m2 = np.abs(m2)
            logm2 = np.log(m2 + EPS2)
        else:
            m = np.full_like(E, on_shell_mass)
            logm2 = np.log(m**2 + EPS2)

        # Sign-preserving log transform: keeps sign, compresses magnitude
        logpx = np.sign(px) * np.log1p(np.abs(px))
        logpy = np.sign(py) * np.log1p(np.abs(py))
        logpz = np.sign(pz) * np.log1p(np.abs(pz))

        res = np.stack((logpx, logpy, logpz, logm2), axis=-1)
        if not np.isfinite(res).all():
            LOGGER.info(
                f"logpx is finite: {np.isfinite(logpx).all()},\n"
                f"logpy is finite: {np.isfinite(logpy).all()},\n"
                f"logpz is finite: {np.isfinite(logpz).all()},\n"
                f"logm2 is finite: {np.isfinite(logm2).all()} "
            )
            raise AssertionError()

        return res

    def inverse(self, logpxpypzE: np.ndarray, on_shell_mass: Optional[float]=None, **kwargs):
        """Inverse: (sign-log px, sign-log py, sign-log pz, log m^2) -> (E, px, py, pz)."""
        logpx, logpy, logpz, logm2 = shift_right_np(logpxpypzE)

        if on_shell_mass is None:
            m2 = np.exp(np.clip(logm2, a_min=None, a_max=CUTOFF)) - EPS2
        else:
            m = np.full_like(logm2, on_shell_mass)
            m2 = m**2

        # Invert sign-preserving log: sign * expm1(|x|)
        px = np.sign(logpx) * np.expm1(np.abs(np.clip(logpx, a_min=None, a_max=CUTOFF)))
        py = np.sign(logpy) * np.expm1(np.abs(np.clip(logpy, a_min=None, a_max=CUTOFF)))
        pz = np.sign(logpz) * np.expm1(np.abs(np.clip(logpz, a_min=None, a_max=CUTOFF)))

        # Reconstruct energy from mass-shell relation
        E2 = px**2 + py**2 + pz**2 + m2
        E = np.sqrt(E2)

        return np.stack((E, px, py, pz), axis=-1)


class EPPP_to_PtPhiEtaM(BaseTransform):
    """Transform (E, px, py, pz) <-> (pT, phi, eta, m).

    Physical detector coordinates with a linear mass axis. Delegates to
    the existing ``fourmomenta_to_PtPhiEtaM_np`` / ``PtPhiEtaM_to_fourmomenta_np``
    helpers so the layout and numerical behavior match every other use
    of these coordinates in the codebase.
    """

    def forward(self, eppp: np.ndarray, **kwargs) -> np.ndarray:
        return fourmomenta_to_PtPhiEtaM_np(eppp)

    def inverse(self, ptphietam: np.ndarray, **kwargs) -> np.ndarray:
        return PtPhiEtaM_to_fourmomenta_np(ptphietam)


def normalize(x: torch.FloatTensor, mean: torch.FloatTensor, std: torch.FloatTensor) -> torch.FloatTensor:
    """Z-score standardization: (x - mean) / std."""
    return (x - mean) / std

def revert_normalization(x: torch.FloatTensor, mean: torch.FloatTensor, std: torch.FloatTensor) -> torch.FloatTensor:
    """Invert z-score standardization: x * std + mean."""
    return x * std + mean
