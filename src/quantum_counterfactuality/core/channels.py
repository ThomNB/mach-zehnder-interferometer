"""Kraus operators for dephasing, arm loss, and a partial absorber."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from quantum_counterfactuality.core.density_matrix import DIMENSION, PHOTON_BASIS
from quantum_counterfactuality.core.validation import validate_probability

KrausOperators = tuple[NDArray[np.complex128], ...]

_UPPER, _LOWER, _LOST, _ABSORBED = range(len(PHOTON_BASIS))


def dephasing_channel(dephasing: float) -> KrausOperators:
    """Scale the coherence between the arms by ``1 - dephasing``.

    The fringe visibility of an otherwise perfect balanced interferometer is
    exactly ``1 - dephasing``. Populations do not change.
    """
    strength = validate_probability(dephasing, name="dephasing")
    flip = np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.complex128)
    return (
        np.sqrt(1.0 - strength / 2.0) * np.eye(DIMENSION, dtype=np.complex128),
        np.sqrt(strength / 2.0) * flip,
    )


def dephasing_from_phase_noise(standard_deviation: float) -> float:
    """Return the dephasing equivalent to Gaussian shot-to-shot phase noise.

    Averaging ``exp(i*x)`` over ``x ~ N(0, sigma^2)`` gives ``exp(-sigma^2/2)``.
    """
    sigma = float(standard_deviation)
    if not np.isfinite(sigma) or sigma < 0.0:
        raise ValueError("standard_deviation must be finite and non-negative.")
    return float(-np.expm1(-(sigma**2) / 2.0))


def arm_loss_channel(upper_loss: float, lower_loss: float) -> KrausOperators:
    """Lose a photon from either arm with that arm's probability."""
    upper = validate_probability(upper_loss, name="upper_loss")
    lower = validate_probability(lower_loss, name="lower_loss")
    keep = np.diag([np.sqrt(1.0 - upper), np.sqrt(1.0 - lower), 1.0, 1.0])
    return (
        keep.astype(np.complex128),
        _transfer(_UPPER, _LOST, upper),
        _transfer(_LOWER, _LOST, lower),
    )


def absorber_channel(absorption: float) -> KrausOperators:
    """Place an object in the lower arm that absorbs with this probability.

    ``1`` is the perfect absorber of Phase 2 and ``0`` an empty arm. Transmission
    is assumed to add no phase of its own.
    """
    strength = validate_probability(absorption, name="absorption")
    keep = np.diag([1.0, np.sqrt(1.0 - strength), 1.0, 1.0])
    return keep.astype(np.complex128), _transfer(_LOWER, _ABSORBED, strength)


def _transfer(source: int, target: int, probability: float) -> NDArray[np.complex128]:
    operator = np.zeros((DIMENSION, DIMENSION), dtype=np.complex128)
    operator[target, source] = np.sqrt(probability)
    return operator
