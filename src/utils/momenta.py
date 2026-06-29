"""
Lorentz-vector utilities for particle physics 4-momenta.

This module provides functions for converting between two common
representations of relativistic particle kinematics:

* **Four-momenta (Cartesian)**: ``(E, px, py, pz)`` -- the energy and
  three Cartesian momentum components of a particle.
* **PtPhiEtaM (cylindrical / detector)**: ``(pT, phi, eta, m)`` --
  transverse momentum, azimuthal angle, pseudorapidity, and invariant
  mass.  These are the natural coordinates at hadron colliders because
  the physics is approximately invariant under longitudinal boosts.

Key physics concepts
--------------------
* **Transverse momentum** pT = sqrt(px^2 + py^2): momentum projected onto
  the plane transverse to the beam axis.
* **Pseudorapidity** eta = arctanh(pz / |p|): a geometric quantity that
  replaces the polar angle in collider physics.  Differences in eta are
  Lorentz-invariant under longitudinal boosts.
* **Azimuthal angle** phi = atan2(py, px): angle in the transverse plane,
  periodic in [-pi, pi).
* **Invariant mass** m = sqrt(E^2 - |p|^2): the Lorentz-invariant mass.
* **DeltaR** = sqrt(Delta_eta^2 + Delta_phi^2): angular distance between
  two particles in the eta-phi plane, widely used for jet clustering and
  isolation criteria.
* **Virtual particle reconstruction**: summing the four-momenta of decay
  products to reconstruct the parent resonance (e.g. Z boson -> l+l-).

All functions come in paired ``_pt`` (PyTorch) and ``_np`` (NumPy) variants
so they can be used both during training (on GPU tensors) and during
evaluation / plotting (on CPU arrays).

Numerical stability
-------------------
Two global constants protect against numerical issues:

* ``EPS2`` -- small clamp/clip value for denominators and square roots.
* ``CUTOFF`` -- upper bound on exponent arguments to prevent overflow.
"""

import torch
import numpy as np

# Generic numerical stability floor (denominators, sqrt arguments)
EPS2 = 1e-10

# Clamp exponent arguments to [-CUTOFF, CUTOFF] to prevent overflow
CUTOFF = 10


# ---------------------------------------------------------------------------
# Axis permutation helpers
# ---------------------------------------------------------------------------
# These move the last (component) axis to the front so that individual
# components (E, px, py, pz) can be unpacked via tuple assignment:
#   E, px, py, pz = shift_right(x)   where x[..., 4]

def shift_right_pt(x: torch.FloatTensor) -> torch.FloatTensor:
    """Move the last axis to position 0 (PyTorch)."""
    n = len(x.shape)
    return torch.permute(x, (n - 1, *list(range(n - 1))))

def shift_right_np(x: np.ndarray) -> np.ndarray:
    """Move the last axis to position 0 (NumPy)."""
    return np.moveaxis(x, -1, 0)


# ---------------------------------------------------------------------------
# Coordinate conversions: (E, px, py, pz) <-> (pT, phi, eta, m)
# ---------------------------------------------------------------------------

def fourmomenta_to_PtPhiEtaM_pt(fourmomenta: torch.FloatTensor) -> torch.FloatTensor:
    """Convert Cartesian 4-momenta to cylindrical detector coordinates (PyTorch).

    (E, px, py, pz) -> (pT, phi, eta, m)
    Computation is done in float64 for numerical stability.
    """
    _fourmomenta = fourmomenta.to(dtype=torch.float64)

    pt = get_pt_pt(_fourmomenta)
    phi = get_phi_pt(_fourmomenta)
    eta = get_eta_pt(_fourmomenta)
    mass = get_mass_pt(_fourmomenta)

    out = torch.stack((pt, phi, eta, mass), dim=-1)
    assert torch.isfinite(out).all()
    return out.to(dtype=fourmomenta.dtype)

def fourmomenta_to_PtPhiEtaM_np(fourmomenta: np.ndarray) -> np.ndarray:
    """Convert Cartesian 4-momenta to cylindrical detector coordinates (NumPy).

    (E, px, py, pz) -> (pT, phi, eta, m)
    """
    _fourmomenta = fourmomenta.astype(np.float64, copy=False)

    pt = get_pt_np(_fourmomenta)
    phi = get_phi_np(_fourmomenta)
    eta = get_eta_np(_fourmomenta)
    mass = get_mass_np(_fourmomenta)

    out = np.stack((pt, phi, eta, mass), axis=-1)
    assert np.isfinite(out).all()
    return out.astype(fourmomenta.dtype, copy=False)


def PtPhiEtaM_to_fourmomenta_pt(ptphietam: torch.FloatTensor) -> torch.FloatTensor:
    """Convert cylindrical detector coordinates to Cartesian 4-momenta (PyTorch).

    (pT, phi, eta, m) -> (E, px, py, pz)
    Uses the relations: px = pT cos(phi), py = pT sin(phi), pz = pT sinh(eta),
    E = sqrt(m^2 + px^2 + py^2 + pz^2).
    """
    _x = ptphietam.to(dtype=torch.float64)
    pt, phi, eta, mass = shift_right_pt(_x)

    px = pt * torch.cos(phi)
    py = pt * torch.sin(phi)
    pz = pt * torch.sinh(eta.clamp(min=-CUTOFF, max=CUTOFF))
    E = torch.sqrt(mass**2 + px**2 + py**2 + pz**2)

    fourmomenta = torch.stack((E, px, py, pz), dim=-1)
    assert torch.isfinite(fourmomenta).all()
    return fourmomenta.to(dtype=ptphietam.dtype)

def PtPhiEtaM_to_fourmomenta_np(ptphietam: np.ndarray) -> np.ndarray:
    """Convert cylindrical detector coordinates to Cartesian 4-momenta (NumPy).

    (pT, phi, eta, m) -> (E, px, py, pz)
    """
    _x = ptphietam.astype(np.float64, copy=False)
    pt, phi, eta, mass = shift_right_np(_x)

    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(np.clip(eta, a_min=-CUTOFF, a_max=CUTOFF))
    E = np.sqrt(mass**2 + px**2 + py**2 + pz**2)

    fourmomenta = np.stack((E, px, py, pz), axis=-1)
    assert np.isfinite(fourmomenta).all()
    return fourmomenta.astype(ptphietam.dtype, copy=False)


# ---------------------------------------------------------------------------
# Individual kinematic variable extractors
# ---------------------------------------------------------------------------

def get_pt_pt(fourmomenta: torch.FloatTensor) -> torch.FloatTensor:
    """Transverse momentum pT = sqrt(px^2 + py^2) (PyTorch)."""
    return torch.sqrt(fourmomenta[..., 1] ** 2 + fourmomenta[..., 2] ** 2)

def get_pt_np(fourmomenta: np.ndarray) -> np.ndarray:
    """Transverse momentum pT = sqrt(px^2 + py^2) (NumPy)."""
    return np.sqrt(fourmomenta[..., 1] ** 2 + fourmomenta[..., 2] ** 2)


def get_phi_pt(fourmomenta: torch.FloatTensor) -> torch.FloatTensor:
    """Azimuthal angle phi = atan2(py, px) in [-pi, pi] (PyTorch)."""
    return torch.arctan2(fourmomenta[..., 2], fourmomenta[..., 1])

def get_phi_np(fourmomenta: np.ndarray) -> np.ndarray:
    """Azimuthal angle phi = atan2(py, px) in [-pi, pi] (NumPy)."""
    return np.arctan2(fourmomenta[..., 2], fourmomenta[..., 1])


def get_eta_pt(fourmomenta: torch.FloatTensor) -> torch.FloatTensor:
    """Pseudorapidity eta = arctanh(pz / |p|) (PyTorch).

    Uses :func:`stable_arctanh_pt` to avoid numerical issues when |pz| ~ |p|.
    """
    p_abs = torch.sqrt(torch.sum(fourmomenta[..., 1:] ** 2, dim=-1))
    eta = stable_arctanh_pt(fourmomenta[..., 3] / p_abs, eps=EPS2)
    return eta

def get_eta_np(fourmomenta: np.ndarray) -> np.ndarray:
    """Pseudorapidity eta = arctanh(pz / |p|) (NumPy)."""
    p_abs = np.sqrt(np.sum(fourmomenta[..., 1:] ** 2, axis=-1))
    eta = stable_arctanh_np(fourmomenta[..., 3] / p_abs, eps=EPS2)
    return eta


def stable_arctanh_pt(x: torch.FloatTensor, eps=EPS2) -> torch.FloatTensor:
    """Numerically stable arctanh: 0.5 * [log(1+x) - log(1-x)] (PyTorch).

    Clamps the arguments of both logarithms to ``eps`` to prevent log(0).
    """
    return 0.5 * (torch.log((1 + x).clamp(min=eps)) - torch.log((1 - x).clamp(min=eps)))

def stable_arctanh_np(x: np.ndarray, eps=EPS2) -> np.ndarray:
    """Numerically stable arctanh: 0.5 * [log(1+x) - log(1-x)] (NumPy)."""
    return 0.5 * (
        np.log(np.clip(1 + x, a_min=eps, a_max=None))
        - np.log(np.clip(1 - x, a_min=eps, a_max=None))
    )


def get_mass_pt(fourmomenta: torch.FloatTensor, eps=EPS2) -> torch.FloatTensor:
    """Invariant mass m = sqrt(|E^2 - |p|^2|) (PyTorch).

    Takes the absolute value of m^2 before the square root to handle
    slightly space-like four-vectors that can arise from numerical noise.
    """
    m2 = fourmomenta[..., 0] ** 2 - torch.sum(fourmomenta[..., 1:] ** 2, dim=-1)
    m2 = torch.abs(m2)
    m = torch.sqrt(m2.clamp(min=eps))
    return m

def get_mass_np(fourmomenta: np.ndarray, eps=EPS2) -> np.ndarray:
    """Invariant mass m = sqrt(|E^2 - |p|^2|) (NumPy)."""
    m2 = fourmomenta[..., 0] ** 2 - np.sum(fourmomenta[..., 1:] ** 2, axis=-1)
    m2 = np.abs(m2)
    m = np.sqrt(np.clip(m2, a_min=eps, a_max=None))
    return m


# ---------------------------------------------------------------------------
# Angle wrapping
# ---------------------------------------------------------------------------

def ensure_angle_pt(phi: torch.FloatTensor) -> torch.FloatTensor:
    """Wrap angle(s) into [-pi, pi) using the modulo trick (PyTorch)."""
    return torch.remainder(phi + torch.pi, 2. * torch.pi) - torch.pi

def ensure_angle_np(phi: np.ndarray) -> np.ndarray:
    """Wrap angle(s) into [-pi, pi) using the modulo trick (NumPy)."""
    return np.remainder(phi + np.pi, 2.0 * np.pi) - np.pi


# ---------------------------------------------------------------------------
# Pairwise angular separations in the eta-phi plane
# ---------------------------------------------------------------------------

def delta_phi_pt(x: torch.FloatTensor, idx1: int, idx2: int, abs: bool=False) -> torch.FloatTensor:
    """Signed (or absolute) azimuthal separation between particles idx1 and idx2 (PyTorch).

    Assumes the input has phi at index 1 of the last axis (i.e. PtPhiEtaM
    layout). The result is wrapped into [-pi, pi) so that the shortest
    angular path is always used.
    """
    dphi = x[..., idx1, 1] - x[..., idx2, 1]
    dphi = ensure_angle_pt(dphi)
    return torch.abs(dphi) if abs else dphi

def delta_phi_np(x: np.ndarray, idx1: int, idx2: int, abs: bool = False) -> np.ndarray:
    """Signed (or absolute) azimuthal separation (NumPy). Phi is at index 1."""
    dphi = x[..., idx1, 1] - x[..., idx2, 1]
    dphi = ensure_angle_np(dphi)
    return np.abs(dphi) if abs else dphi


def delta_eta_pt(x: torch.FloatTensor, idx1: int, idx2: int, abs: bool=False) -> torch.FloatTensor:
    """Pseudorapidity difference between particles idx1 and idx2 (PyTorch). Eta is at index 2."""
    deta = x[..., idx1, 2] - x[..., idx2, 2]
    return torch.abs(deta) if abs else deta

def delta_eta_np(x: np.ndarray, idx1: int, idx2: int, abs: bool = False) -> np.ndarray:
    """Pseudorapidity difference between particles idx1 and idx2 (NumPy). Eta is at index 2."""
    deta = x[..., idx1, 2] - x[..., idx2, 2]
    return np.abs(deta) if abs else deta


# ---------------------------------------------------------------------------
# DeltaR: the standard angular distance in collider physics
# ---------------------------------------------------------------------------

def delta_r_pt(x: torch.FloatTensor, idx1: int, idx2: int) -> torch.FloatTensor:
    """DeltaR = sqrt(Delta_phi^2 + Delta_eta^2) between particles idx1 and idx2 (PyTorch).

    Expects PtPhiEtaM layout (phi at index 1, eta at index 2). This is the
    standard angular separation measure used for jet clustering (anti-kT,
    Cambridge/Aachen) and particle isolation requirements.
    """
    return (delta_phi_pt(x, idx1, idx2) ** 2 + delta_eta_pt(x, idx1, idx2) ** 2) ** 0.5

def delta_r_np(x: np.ndarray, idx1: int, idx2: int) -> np.ndarray:
    """DeltaR between particles idx1 and idx2 (NumPy). Expects PtPhiEtaM layout."""
    return np.sqrt(
        delta_phi_np(x, idx1, idx2) ** 2
        + delta_eta_np(x, idx1, idx2) ** 2
    )


def delta_r_fast_pt(x1: torch.FloatTensor, x2: torch.FloatTensor) -> torch.FloatTensor:
    """Vectorised DeltaR between two PtPhiEtaM tensors (PyTorch).

    Assumes PtPhiEtaM layout on both inputs (phi at index 1, eta at index 2).
    Unlike :func:`delta_r_pt` which indexes into a single tensor by particle
    index, this version takes two separate tensors (e.g. after slicing) and
    is faster when the indexing is already done by the caller.
    """
    dphi = ensure_angle_pt(x1[..., 1] - x2[..., 1])
    deta = x1[..., 2] - x2[..., 2]
    return (dphi**2 + deta**2) ** 0.5

def delta_r_fast_np(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Vectorised DeltaR between two PtPhiEtaM arrays (NumPy)."""
    dphi = ensure_angle_np(x1[..., 1] - x2[..., 1])
    deta = x1[..., 2] - x2[..., 2]
    return np.sqrt(dphi**2 + deta**2)


