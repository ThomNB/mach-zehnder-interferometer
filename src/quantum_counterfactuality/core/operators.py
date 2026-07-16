"""Unitary optical operators for the ideal two-path model."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from quantum_counterfactuality.core.validation import (
    validate_phase,
    validate_reflectivity,
)


def beam_splitter(reflectivity: float) -> NDArray[np.complex128]:
    """Return the lossless beam splitter for diagonal probability reflectivity.

    ``reflectivity`` is the probability associated with each diagonal
    amplitude. The complementary probability transmissivity is ``1 - R``.
    """
    value = validate_reflectivity(reflectivity)
    reflected_amplitude = np.sqrt(value)
    transmitted_amplitude = 1j * np.sqrt(1.0 - value)
    return np.array(
        [
            [reflected_amplitude, transmitted_amplitude],
            [transmitted_amplitude, reflected_amplitude],
        ],
        dtype=np.complex128,
    )


def phase_shifter(phase: float) -> NDArray[np.complex128]:
    """Return a unitary phase shifter applying ``exp(i*phase)`` to the lower path."""
    value = validate_phase(phase)
    return np.array(
        [[1.0, 0.0], [0.0, np.exp(1j * value)]],
        dtype=np.complex128,
    )
