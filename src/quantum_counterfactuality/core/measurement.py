"""Ideal which-path absorption of a single photon in the lower arm.

An ideal absorber asks one yes/no question: "is the photon in the lower arm?"
The two answers are described by the measurement operators

    K_survive = |u><u|          (path space -> path space)
    K_absorb  = |abs><l|        (path space -> one-dimensional absorbed space)

with ``K_survive^dagger K_survive + K_absorb^dagger K_absorb = I``.

The *branch* ``K_survive |psi>`` is intentionally left unnormalized: its squared
norm is the survival probability. Evolving the branch gives unconditional
probabilities; evolving the renormalized *conditional state* gives probabilities
that are conditional on survival. Mixing the two up double-counts photons.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from quantum_counterfactuality.core.arrays import readonly_complex
from quantum_counterfactuality.core.validation import (
    DEFAULT_ATOL,
    validate_probabilities,
    validate_state,
)


@dataclass(frozen=True)
class AbsorptionMeasurement:
    """Both branches of one ideal lower-arm absorption measurement.

    ``conditional_state`` is ``None`` when the photon is certainly absorbed:
    there is then no surviving photon whose state could be described.
    """

    incoming_state: NDArray[np.complex128]
    surviving_branch: NDArray[np.complex128]
    conditional_state: NDArray[np.complex128] | None
    survival_probability: float
    absorption_probability: float

    def __post_init__(self) -> None:
        """Defensively freeze array contents."""
        for name in ("incoming_state", "surviving_branch", "conditional_state"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, readonly_complex(value))


def survival_operator() -> NDArray[np.complex128]:
    """Return ``K_survive = |u><u|``."""
    return np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)


def absorption_operator() -> NDArray[np.complex128]:
    """Return ``K_absorb = |abs><l|`` as a 1x2 map onto the absorbed state."""
    return np.array([[0.0, 1.0]], dtype=np.complex128)


def measure_lower_path_absorption(
    state: ArrayLike,
    *,
    atol: float = DEFAULT_ATOL,
) -> AbsorptionMeasurement:
    """Apply the ideal lower-arm absorber to a normalized path state."""
    incoming = validate_state(state, atol=atol)
    surviving = survival_operator() @ incoming
    absorbed = absorption_operator() @ incoming
    probabilities = validate_probabilities(
        {
            "survived": float(np.vdot(surviving, surviving).real),
            "absorbed": float(np.vdot(absorbed, absorbed).real),
        },
        labels=("survived", "absorbed"),
        atol=atol,
    )
    survival = probabilities["survived"]
    return AbsorptionMeasurement(
        incoming_state=incoming,
        surviving_branch=surviving,
        conditional_state=None if survival == 0.0 else surviving / np.sqrt(survival),
        survival_probability=survival,
        absorption_probability=probabilities["absorbed"],
    )
