"""
Coordinate systems and the registry for the CFM latent space.

This module defines how the CFM model represents particle kinematics in its
latent space.  Each coordinate system wraps a chain of invertible transforms
(from :mod:`src.utils.transforms`) and provides:

* **Preprocessing** -- ``fourmomenta_to_x`` / ``x_to_fourmomenta``: convert
  between raw ``(E, px, py, pz)`` four-momenta and the latent representation.
* **Base distribution sampling** -- ``get_base_samples_*``: draw noise from
  the CFM prior.  For coordinates with angular (periodic) components the
  prior is a product of a Gaussian and a uniform-on-the-circle distribution.
* **Trajectory interpolation** -- ``get_straight_trajectory_*``: compute the
  linear interpolant ``xt = (1-t)*x0 + t*x1`` and the velocity ``v = x1-x0``
  used in flow matching training.  For periodic components the velocity is
  corrected to take the shortest path around the circle.
* **Periodicity handling** -- ``handle_periodicity_*``: wrap angular
  components back into ``[-pi, pi)``.
* **Phi augmentation** -- random rotation in the azimuthal plane (a
  symmetry of the physics).
* **Trigonometric embedding** -- ``angles_to_trigonometry_*``: replace
  periodic angle(s) with ``(cos, sin)`` pairs before feeding into the
  neural network, which avoids discontinuities at the ``+/-pi`` boundary.

Registry pattern
----------------
Coordinate classes are registered via the ``@register_coordinates("Name")``
decorator into the global ``COORDINATES`` dict.  The training script
instantiates a coordinate system by looking up the name from the YAML
config, e.g. ``COORDINATES[cfg.coordinates]()``.

Available coordinate systems
----------------------------
* ``Fourmomenta`` -- raw ``(E, px, py, pz)``, identity transform.
* ``LogPxLogPyLogPzLogM2`` -- sign-preserving log Cartesian momenta
  plus log m^2. No periodic components; pure Gaussian prior. The name
  spells out that every component is logged, matching the
  ``Log...Log...`` convention of ``LogPtPhiEtaLogM2``.
* ``LogPtPhiEtaLogM2`` -- ``(log pT, phi, eta, log m^2)``.  Phi is
  periodic, so the prior for phi is uniform on ``[-pi, pi)`` while the
  other components are Gaussian.
* ``PtPhiEtaM`` -- ``(pT, phi, eta, m)``. Physical detector
  coordinates, linear mass axis. Used as the fixed-coord representation
  for physics-locked plots (observables, delta, deta_dphi) and
  available as a training coord.
"""

import numpy as np
import torch
import src.utils.transforms as tr
from src.utils.momenta import ensure_angle_np, ensure_angle_pt, EPS2

# All coordinate transforms are computed in float64 for numerical stability
TRANSFORM_DTYPE = np.float64

# Global registry: maps coordinate-system names (strings) to classes
COORDINATES: dict[str, type["BaseCoordinates"]] = {}


class BaseCoordinates:
    """Abstract base class for a coordinate system / latent representation.

    Subclasses define:
    - ``transforms``: list of :class:`~src.utils.transforms.BaseTransform`
      objects that are composed in sequence.
    - ``num_angles``: how many periodic (angular) components exist.
    - ``angle_indices``: which component indices are periodic.
    - ``component_names``: LaTeX-formatted names for plotting.
    """

    # Per-component LaTeX names for one particle (subclasses should override)
    component_names: list[str] = []

    def __init__(self):
        self.transforms: list[tr.BaseTransform] = []

        # Number of periodic (angular) components in this representation
        self.num_angles: int = None
        # Indices of the periodic components (e.g. [1] for phi)
        self.angle_indices: list[int] = []

    def fourmomenta_to_x(self, p: np.ndarray, **kwargs) -> np.ndarray:
        """Apply the full forward transform chain: 4-momenta -> latent x."""
        _p = p.astype(TRANSFORM_DTYPE, copy=False)
        for transform in self.transforms:
            _p = transform.forward(_p, **kwargs)
        return _p.astype(p.dtype, copy=False)

    def x_to_fourmomenta(self, x: np.ndarray, **kwargs) -> np.ndarray:
        """Apply the inverse transform chain: latent x -> 4-momenta."""
        _x = x.astype(TRANSFORM_DTYPE, copy=False)
        # Invert transforms in reverse order
        for transform in self.transforms[::-1]:
            _x = transform.inverse(_x, **kwargs)
        return _x.astype(x.dtype, copy=False)

    def get_base_samples_np(self, shape, device, dtype, generator=None) -> np.ndarray:
        """Draw samples from the CFM base (prior) distribution (NumPy)."""
        raise NotImplementedError()

    def get_base_samples_pt(self, shape, device, dtype, generator=None) -> torch.FloatTensor:
        """Draw samples from the CFM base (prior) distribution (PyTorch)."""
        raise NotImplementedError()

    def get_straight_trajectory_np(self, x0: np.ndarray, x1: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute the straight-line interpolant xt and velocity v (NumPy)."""
        raise NotImplementedError()

    def get_straight_trajectory_pt(self, x0: torch.FloatTensor, x1: torch.FloatTensor, t: torch.FloatTensor) -> tuple[torch.FloatTensor, torch.FloatTensor]:
        """Compute the straight-line interpolant xt and velocity v (PyTorch)."""
        raise NotImplementedError()

    def handle_periodicity_pt(self, x: torch.FloatTensor) -> torch.FloatTensor:
        """Wrap periodic components into [-pi, pi) (PyTorch, in-place)."""
        raise NotImplementedError()

    def handle_periodicity_np(self, x: np.ndarray) -> np.ndarray:
        """Wrap periodic components into [-pi, pi) (NumPy, in-place)."""
        raise NotImplementedError()

    def phi_augmentation(self, x: torch.FloatTensor, phi: float | torch.FloatTensor) -> torch.FloatTensor:
        """Apply a random azimuthal rotation by angle ``phi`` (data augmentation)."""
        raise NotImplementedError()

    def angles_to_trigonometry_np(self, x: np.ndarray) -> np.ndarray:
        """Replace angular components with (cos, sin) pairs (NumPy).

        This expands the feature dimension by ``num_angles`` (one extra
        component per angle) and removes the discontinuity at +/-pi.
        """
        raise NotImplementedError()

    def angles_to_trigonometry_pt(self, x: torch.FloatTensor) -> torch.FloatTensor:
        """Replace angular components with (cos, sin) pairs (PyTorch)."""
        raise NotImplementedError()


def register_coordinates(name: str):
    """Class decorator that registers a coordinate system in the global registry.

    Usage::

        @register_coordinates("MyCoords")
        class MyCoords(BaseCoordinates):
            ...

    After decoration, ``COORDINATES["MyCoords"]`` returns the class.
    """
    def decorator(cls):
        if name in COORDINATES:
            raise ValueError(f"Coordinates {name} already registered")
        if not issubclass(cls, BaseCoordinates):
            raise TypeError(
                f"Registered coordinates {cls.__name__} must inherit from BaseCoordinates"
            )
        COORDINATES[name] = cls
        return cls

    return decorator


# ---------------------------------------------------------------------------
# Coordinate system: raw four-momenta (identity / no-op)
# ---------------------------------------------------------------------------

@register_coordinates("Fourmomenta")
class Fourmomenta(BaseCoordinates):
    """Raw Cartesian four-momenta (E, px, py, pz) -- no transformation.

    This class uses an :class:`~src.utils.transforms.EmptyTransform` so that
    the preprocessing pipeline is a no-op.  Useful as a baseline or when
    the model directly operates on 4-momenta.
    """
    component_names = [r"E_{{{}}}", r"p_{{x,{}}}", r"p_{{y,{}}}", r"p_{{z,{}}}"]

    def __init__(self):
        super().__init__()
        self.transforms: list[tr.BaseTransform] = [tr.EmptyTransform()]

        self.num_angles: int = 0  # No periodic components


# ---------------------------------------------------------------------------
# Coordinate system: sign-preserving log Cartesian momenta + log m^2
# ---------------------------------------------------------------------------

@register_coordinates("LogPxLogPyLogPzLogM2")
class LogPxLogPyLogPzLogM2(BaseCoordinates):
    """Sign-preserving log Cartesian momenta: (sign*log(1+|px|), ..., log m^2).

    No periodic components, so the CFM base distribution is a pure isotropic
    Gaussian and the straight-line trajectory is a simple linear interpolation.
    """
    component_names = [r"\log p_{{x,{}}}", r"\log p_{{y,{}}}", r"\log p_{{z,{}}}", r"\log m^2_{{{}}}"]

    def __init__(self):
        super().__init__()
        self.transforms = [
            tr.EPPP_to_LogPxLogPyLogPzLogM2(),
        ]

        self.num_angles: int = 0  # No periodic components

    def get_base_samples_np(self, shape, device=None, dtype=np.float32, generator=None) -> np.ndarray:
        """Draw isotropic Gaussian noise as the CFM prior (NumPy)."""
        b, p, d = int(shape[0]), int(shape[1]), int(shape[2])

        rng = generator if generator is not None else np.random.default_rng()

        if isinstance(rng, np.random.Generator):
            eps = rng.standard_normal(size=(b, p, d)).astype(dtype, copy=False)
        else:
            eps = rng.normal(loc=0.0, scale=1.0, size=(b, p, d)).astype(dtype, copy=False)

        return eps

    def get_base_samples_pt(self, shape, device, dtype, generator=None) -> torch.FloatTensor:
        """Draw isotropic Gaussian noise as the CFM prior (PyTorch)."""
        b, p, d = int(shape[0]), int(shape[1]), int(shape[2])
        eps = torch.randn((b, p, d), device=device, dtype=dtype, generator=generator)
        return eps

    def handle_periodicity_np(self, x: np.ndarray) -> np.ndarray:
        """No-op: no periodic components in this representation."""
        return x

    def handle_periodicity_pt(self, x: torch.FloatTensor) -> torch.FloatTensor:
        """No-op: no periodic components in this representation."""
        return x

    def get_straight_trajectory_np(self, x0: np.ndarray, x1: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Simple linear interpolation (no periodicity corrections needed)."""
        v = x1 - x0
        xt = x0 + t * v
        return xt, v

    def get_straight_trajectory_pt(self, x0: torch.FloatTensor, x1: torch.FloatTensor, t: torch.FloatTensor) -> tuple[torch.FloatTensor, torch.FloatTensor]:
        """Simple linear interpolation (no periodicity corrections needed)."""
        v = x1 - x0
        xt = x0 + t * v
        return xt, v


# ---------------------------------------------------------------------------
# Coordinate system: log pT, phi, eta, log m^2  (the default for JetLLM)
# ---------------------------------------------------------------------------

@register_coordinates("LogPtPhiEtaLogM2")
class LogPtPhiEtaLogM2(BaseCoordinates):
    """Cylindrical detector coordinates: (log pT, phi, eta, log m^2).

    Phi (component index 1) is the only periodic component.  This means:
    - The base distribution samples phi uniformly from [-pi, pi) and the
      remaining components from a standard Gaussian.
    - The flow-matching velocity for the phi component is wrapped to take
      the shortest path around the circle.
    - ``angles_to_trigonometry`` replaces phi with (cos phi, sin phi) before
      passing data to the neural network, avoiding a discontinuity at +/-pi.
    """
    component_names = [r"\log p_{{T,{}}}", r"\phi_{{{}}}", r"\eta_{{{}}}", r"\log m^2_{{{}}}"]

    def __init__(self, pt_cut: float = 0.0, log_pt_regulator: float = EPS2):
        """
        Args:
            pt_cut: Minimum pT (GeV) subtracted inside the log pT transform:
                ``log(pT - pt_cut + log_pt_regulator)``.  One value applies
                to all particles in all processes.
            log_pt_regulator: Numerical epsilon for the log pT transform.
                Kept separate from the (untouched) log m^2 regulator, which
                remains at the module-level ``EPS2``.
        """
        super().__init__()
        self.pt_cut: float = float(pt_cut)
        self.log_pt_regulator: float = float(log_pt_regulator)
        self.transforms = [
            tr.EPPP_to_LogPtPhiEtaLogM2(),
        ]

        self.num_angles: int = 1            # One periodic component (phi)
        self.angle_indices: list[int] = [1]  # Phi is at index 1

    def fourmomenta_to_x(self, p: np.ndarray, **kwargs) -> np.ndarray:
        """Forward chain with the coordinate-level pt_cut / log_pt_regulator.

        Values supplied in ``kwargs`` (e.g. a per-particle ``pt_min``)
        take precedence over the coordinate-level defaults.
        """
        kwargs.setdefault("pt_min", self.pt_cut)
        kwargs.setdefault("log_pt_regulator", self.log_pt_regulator)
        return super().fourmomenta_to_x(p, **kwargs)

    def x_to_fourmomenta(self, x: np.ndarray, **kwargs) -> np.ndarray:
        """Inverse chain with the coordinate-level pt_cut / log_pt_regulator."""
        kwargs.setdefault("pt_min", self.pt_cut)
        kwargs.setdefault("log_pt_regulator", self.log_pt_regulator)
        return super().x_to_fourmomenta(x, **kwargs)

    def get_base_samples_np(self, shape, device=None, dtype=np.float32, generator=None) -> np.ndarray:
        """CFM prior: Gaussian for (log pT, eta, log m^2), uniform for phi (NumPy).

        The base distribution is a product distribution:
        - log pT, eta, log m^2 ~ N(0, 1)
        - phi ~ Uniform[-pi, pi)
        """
        d = int(shape[-1])
        # Shape for the d-1 Gaussian components (everything except phi)
        core_shape = tuple(shape[:-1]) + (d - 1,)

        rng = generator if generator is not None else np.random.default_rng()

        if isinstance(rng, np.random.Generator):
            eps_normal = rng.standard_normal(size=core_shape).astype(dtype, copy=False)
            eps_uniform = (2.0 * np.pi * rng.random(size=core_shape[:-1] + (1,)) - np.pi).astype(dtype, copy=False)
        else:
            eps_normal = rng.normal(loc=0.0, scale=1.0, size=core_shape).astype(dtype, copy=False)
            eps_uniform = (2.0 * np.pi * rng.rand(*(core_shape[:-1] + (1,))) - np.pi).astype(dtype, copy=False)

        # Reassemble: [log_pT (normal), phi (uniform), eta (normal), log_m2 (normal)]
        eps = np.concatenate((eps_normal[..., :1], eps_uniform, eps_normal[..., 1:]), axis=-1)

        return eps

    def get_base_samples_pt(self, shape, device, dtype, generator=None) -> torch.FloatTensor:
        """CFM prior: Gaussian for (log pT, eta, log m^2), uniform for phi (PyTorch)."""
        d = int(shape[-1])
        core_shape = shape[:-1] + (d - 1,)
        eps_normal = torch.randn(core_shape, device=device, dtype=dtype, generator=generator)

        # Phi sampled uniformly on [-pi, pi)
        eps_uniform = 2. * torch.pi * torch.rand(*core_shape[:-1], 1, device=device, dtype=dtype, generator=generator) - torch.pi

        # Reassemble: [log_pT, phi, eta, log_m2]
        eps = torch.cat((eps_normal[..., :1], eps_uniform, eps_normal[..., 1:]), dim=-1)
        return eps

    def get_straight_trajectory_np(
        self, x0: np.ndarray, x1: np.ndarray, t: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Linear interpolation with phi periodicity correction (NumPy).

        The velocity for the phi component is wrapped into [-pi, pi) so
        that the trajectory always takes the shortest path around the circle.
        """
        v = x1 - x0

        # Correct the phi velocity to use the shortest arc
        self.handle_periodicity_np(v)

        xt = x0 + t * v
        return xt, v

    def get_straight_trajectory_pt(self, x0: torch.FloatTensor, x1: torch.FloatTensor, t: torch.FloatTensor) -> tuple[torch.FloatTensor, torch.FloatTensor]:
        """Linear interpolation with phi periodicity correction (PyTorch).

        x0 is noise (from the base distribution), x1 is the physical data point.
        """
        v = x1 - x0

        # Correct the phi velocity to use the shortest arc
        self.handle_periodicity_pt(v)

        xt = x0 + t * v
        return xt, v

    def handle_periodicity_np(self, x: np.ndarray) -> np.ndarray:
        """Wrap the phi component (index 1) into [-pi, pi) (NumPy, in-place)."""
        x[..., [1]] = ensure_angle_np(x[..., [1]])
        return x

    def handle_periodicity_pt(self, x: torch.FloatTensor) -> torch.FloatTensor:
        """Wrap the phi component (index 1) into [-pi, pi) (PyTorch, in-place)."""
        # Uses the modulo-based wrapping from momenta.ensure_angle_pt
        x[..., [1]] = ensure_angle_pt(x[..., [1]])
        return x

    def phi_augmentation(self, x: torch.FloatTensor, phi: float | torch.FloatTensor) -> torch.FloatTensor:
        """Rotate all particles in the azimuthal plane by angle ``phi``.

        Physics invariant: the underlying interaction is invariant
        under global azimuthal rotations, so shifting every particle's
        phi by the same constant preserves the event's physics.

        Shapes:

        - ``x`` of shape ``(N, d)`` + scalar ``phi``: single event,
          every particle shifted by the same scalar (legacy form).
        - ``x`` of shape ``(B, N, d)`` + ``phi`` of shape ``(B, 1)`` or
          ``(B,)``: batched events, one independent shift per event,
          all N particles of event ``b`` shifted by ``phi[b]``. This
          is the vectorized path used by the single-process collate.
        """
        # Ellipsis indexing selects the phi feature (index 1 of the
        # last dim) regardless of whether a leading batch axis is
        # present. The addition broadcasts correctly for both forms.
        x[..., 1] = x[..., 1] + phi
        x = self.handle_periodicity_pt(x)
        return x

    def angles_to_trigonometry_np(self, x: np.ndarray) -> np.ndarray:
        """Replace phi with (cos phi, sin phi), expanding the last dimension by 1 (NumPy).

        Input:  [..., (log_pT, phi, eta, log_m2)]      -- dim d
        Output: [..., (log_pT, cos_phi, sin_phi, eta, log_m2)] -- dim d+1

        This avoids the discontinuity at phi = +/-pi in the NN input.
        """
        _x = x.astype(np.float64, copy=False)
        phi = _x[..., 1:2]
        cos_phi = np.cos(phi)
        sin_phi = np.sin(phi)
        result = np.concatenate((_x[..., :1], cos_phi, sin_phi, _x[..., 2:]), axis=-1)
        return result.astype(x.dtype, copy=False)

    def angles_to_trigonometry_pt(self, x: torch.FloatTensor) -> torch.FloatTensor:
        """Replace phi with (cos phi, sin phi), expanding the last dimension by 1 (PyTorch)."""
        _x = x.to(dtype=torch.float64)
        phi = _x[..., 1:2]
        cos_phi = torch.cos(phi)
        sin_phi = torch.sin(phi)
        result = torch.cat((_x[..., :1], cos_phi, sin_phi, _x[..., 2:]), dim=-1)
        return result.to(dtype=x.dtype)


# ---------------------------------------------------------------------------
# Coordinate system: pT, phi, eta, m  (physical detector coordinates)
# ---------------------------------------------------------------------------

@register_coordinates("PtPhiEtaM")
class PtPhiEtaM(LogPtPhiEtaLogM2):
    """Physical detector coordinates: (pT, phi, eta, m).

    Same periodicity / base-distribution / trig-expansion shape as
    :class:`LogPtPhiEtaLogM2` (phi is the only periodic component), but
    with linear pT and linear mass axes instead of logged ones.

    Serves two roles:
    - the fixed-coord representation for physics-locked plots
      (``plot_observables``, ``plot_delta``, ``plot_deta_dphi`` on both
      the final-state and virtual sides),
    - an optional training coord for experiments that prefer raw
      cylindrical units over the logged variant.
    """
    component_names = [r"p_{{T,{}}}", r"\phi_{{{}}}", r"\eta_{{{}}}", r"m_{{{}}}"]

    def __init__(self):
        # Skip LogPtPhiEtaLogM2.__init__ (which takes pt_cut / log_pt_regulator)
        # and call the BaseCoordinates init directly to get a clean slate.
        BaseCoordinates.__init__(self)
        self.transforms = [
            tr.EPPP_to_PtPhiEtaM(),
        ]
        self.num_angles: int = 1
        self.angle_indices: list[int] = [1]

    def fourmomenta_to_x(self, p: np.ndarray, **kwargs) -> np.ndarray:
        """Forward chain. Drops pt_min / log_pt_regulator / on_shell_mass
        kwargs that the logged variant consumes — this coord doesn't use
        them."""
        return BaseCoordinates.fourmomenta_to_x(self, p)

    def x_to_fourmomenta(self, x: np.ndarray, **kwargs) -> np.ndarray:
        """Inverse chain. Drops the logged-variant kwargs."""
        return BaseCoordinates.x_to_fourmomenta(self, x)
