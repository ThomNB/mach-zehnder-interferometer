"""Shared validation and floating-point policy for ideal quantum states."""

from __future__ import annotations

from numbers import Integral, Real
from typing import Final, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

DEFAULT_ATOL: Final[float] = 1e-12
DETECTOR_LABELS: Final[tuple[str, str]] = ("D0", "D1")


def _is_boolean(value: object) -> bool:
    return isinstance(value, (bool, np.bool_))


def validate_atol(atol: float) -> float:
    """Return a finite positive absolute tolerance or raise a clear error."""
    if _is_boolean(atol) or not isinstance(atol, Real):
        raise TypeError("atol must be a real number, not a boolean.")
    value = float(atol)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("atol must be finite and strictly positive.")
    return value


def validate_reflectivity(reflectivity: float, *, name: str = "reflectivity") -> float:
    """Return a finite probability reflectivity in the closed interval [0, 1]."""
    if _is_boolean(reflectivity) or not isinstance(reflectivity, Real):
        raise TypeError(f"{name} must be a real number, not a boolean.")
    value = float(reflectivity)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    if value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must lie in the closed interval [0, 1].")
    return value


def validate_phase(phase: float) -> float:
    """Return a finite real phase measured in radians."""
    if _is_boolean(phase) or not isinstance(phase, Real):
        raise TypeError("phase must be a real number in radians, not a boolean.")
    value = float(phase)
    if not np.isfinite(value):
        raise ValueError("phase must be finite.")
    return value


def validate_state(
    state: ArrayLike,
    *,
    atol: float = DEFAULT_ATOL,
) -> NDArray[np.complex128]:
    """Return a validated copy of a finite, normalized two-path state.

    The function never automatically normalizes input because doing so could
    conceal a physical modeling error.
    """
    tolerance = validate_atol(atol)
    try:
        vector = np.asarray(state, dtype=np.complex128)
    except (TypeError, ValueError) as error:
        raise TypeError("state must be convertible to a complex vector.") from error
    if vector.shape != (2,):
        raise ValueError(f"state must have shape (2,), received {vector.shape}.")
    if not np.all(np.isfinite(vector.real)) or not np.all(np.isfinite(vector.imag)):
        raise ValueError("state amplitudes must be finite.")
    squared_norm = float(np.vdot(vector, vector).real)
    if not np.isclose(squared_norm, 1.0, rtol=0.0, atol=tolerance):
        raise ValueError(
            f"state must be normalized within atol={tolerance}; "
            f"squared norm is {squared_norm}."
        )
    return vector.copy()


def validate_trial_count(n_trials: int) -> int:
    """Return a positive integer photon count."""
    if _is_boolean(n_trials) or not isinstance(n_trials, Integral):
        raise TypeError("n_trials must be a positive integer, not a boolean.")
    value = int(n_trials)
    if value <= 0:
        raise ValueError("n_trials must be strictly positive.")
    return value


def validate_seed(seed: int) -> int:
    """Return a non-negative integer random seed."""
    if _is_boolean(seed) or not isinstance(seed, Integral):
        raise TypeError("seed must be a non-negative integer, not a boolean.")
    value = int(seed)
    if value < 0:
        raise ValueError("seed must be non-negative.")
    return value


def validate_probabilities(
    probabilities: Mapping[str, float],
    *,
    atol: float = DEFAULT_ATOL,
) -> dict[str, float]:
    """Validate and clean a two-detector Born probability mapping.

    Only deviations no larger than ``atol`` are clipped or renormalized.
    Significant negativity, values above one, or non-conservation raise.
    """
    tolerance = validate_atol(atol)
    if set(probabilities) != set(DETECTOR_LABELS):
        raise ValueError("probabilities must contain exactly the keys D0 and D1.")

    cleaned: dict[str, float] = {}
    for detector in DETECTOR_LABELS:
        probability = probabilities[detector]
        if _is_boolean(probability) or not isinstance(probability, Real):
            raise TypeError(f"Probability for {detector} must be a real number.")
        value = float(probability)
        if not np.isfinite(value):
            raise ValueError(f"Probability for {detector} must be finite.")
        if value < -tolerance or value > 1.0 + tolerance:
            raise ValueError(
                f"Probability for {detector}={value} lies outside [0, 1] "
                f"beyond atol={tolerance}."
            )
        cleaned[detector] = min(1.0, max(0.0, value))

    total = sum(cleaned.values())
    if not np.isclose(total, 1.0, rtol=0.0, atol=tolerance):
        raise ValueError(
            f"Detector probabilities must sum to one within atol={tolerance}; "
            f"received {total}."
        )
    if total == 0.0:
        raise ValueError("Detector probabilities cannot both be zero.")

    normalized = {detector: cleaned[detector] / total for detector in DETECTOR_LABELS}
    for detector, value in normalized.items():
        if np.isclose(value, 0.0, rtol=0.0, atol=tolerance):
            normalized[detector] = 0.0
        elif np.isclose(value, 1.0, rtol=0.0, atol=tolerance):
            normalized[detector] = 1.0
    return normalized

