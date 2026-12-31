"""Quantum Zeno interrogation: many weak looks instead of one strong one.

``N`` identical beam splitters each turn the photon by a small angle:

    BS -> [phase -> dephasing -> object -> arm loss -> BS]  repeated N-1 times

Each has ``R = cos^2(pi/(2N))``. With an empty arm the small turns add up and the
photon ends in the lower arm, at ``D1``. An object in the lower arm interrupts the
build-up at every pass, so the photon stays in the upper arm and ends at ``D0``.

``N = 2`` is exactly the balanced interferometer of Phases 2 and 3, and every
``NoiseModel`` value of the optics applies to each of the ``N - 1`` passes.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from quantum_counterfactuality.core.arrays import (
    readonly_complex,
    readonly_float,
    readonly_float_mapping,
)
from quantum_counterfactuality.core.channels import (
    absorber_channel,
    arm_loss_channel,
    dephasing_channel,
)
from quantum_counterfactuality.core.density_matrix import (
    DENSITY_ROUNDOFF,
    apply_channel_matrix,
    channel_matrix,
    density_from_path_state,
    embed_path_operator,
)
from quantum_counterfactuality.core.operators import beam_splitter, phase_shifter
from quantum_counterfactuality.core.states import upper_path_state
from quantum_counterfactuality.core.validation import (
    DEFAULT_ATOL,
    validate_phase,
    validate_probabilities,
    validate_probability,
)
from quantum_counterfactuality.experiments.noisy_interferometer import (
    PHOTON_LABELS,
    NoiseModel,
    recorded_outcomes,
)


@dataclass(frozen=True)
class ZenoResult:
    """Final state and outcome probabilities of one Zeno interrogation."""

    beam_splitters: int
    reflectivity: float
    phase: float
    object_absorption: float
    noise: NoiseModel
    output: NDArray[np.complex128]
    photon_probabilities: Mapping[str, float]
    outcome_probabilities: Mapping[str, float]

    def __post_init__(self) -> None:
        """Defensively freeze array and mapping contents."""
        object.__setattr__(self, "output", readonly_complex(self.output))
        for name in ("photon_probabilities", "outcome_probabilities"):
            object.__setattr__(self, name, readonly_float_mapping(getattr(self, name)))


@dataclass(frozen=True)
class ZenoHistory:
    """Where the photon is after each beam splitter, starting before the first.

    Every array has ``beam_splitters + 1`` entries. ``gone`` counts photons that
    were absorbed or lost by then.
    """

    beam_splitters: int
    upper: NDArray[np.float64]
    lower: NDArray[np.float64]
    gone: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Defensively freeze all curves."""
        for name in ("upper", "lower", "gone"):
            object.__setattr__(self, name, readonly_float(getattr(self, name)))


def validate_beam_splitters(beam_splitters: int) -> int:
    """Return an integer count of at least two."""
    if isinstance(beam_splitters, (bool, np.bool_)) or not isinstance(
        beam_splitters, Integral
    ):
        raise TypeError("beam_splitters must be an integer, not a boolean.")
    if beam_splitters < 2:
        raise ValueError("beam_splitters must be at least 2.")
    return int(beam_splitters)


def zeno_reflectivity(beam_splitters: int) -> float:
    """Return ``cos^2(pi/(2N))``, which moves an undisturbed photon to ``D1``."""
    count = validate_beam_splitters(beam_splitters)
    return float(np.cos(np.pi / (2.0 * count)) ** 2)


def simulate_zeno(
    beam_splitters: int,
    phase: float = 0.0,
    *,
    object_absorption: float = 1.0,
    noise: NoiseModel = NoiseModel(),
) -> ZenoResult:
    """Send one photon through ``beam_splitters`` weak beam splitters.

    ``phase`` is an uncorrected phase error per pass.
    """
    count = validate_beam_splitters(beam_splitters)
    splitter, one_pass = _pass_matrices(count, phase, object_absorption, noise)
    # Roundoff adds up over the passes, so both limits scale with their number.
    roundoff = DENSITY_ROUNDOFF * count
    tolerance = max(DEFAULT_ATOL, roundoff)
    output = apply_channel_matrix(
        density_from_path_state(upper_path_state()),
        np.linalg.matrix_power(one_pass, count - 1) @ splitter,
        atol=tolerance,
    )
    photon = validate_probabilities(
        dict(zip(PHOTON_LABELS, np.diag(output).real.tolist(), strict=True)),
        labels=PHOTON_LABELS,
        atol=tolerance,
        roundoff=roundoff,
    )
    return ZenoResult(
        beam_splitters=count,
        reflectivity=zeno_reflectivity(count),
        phase=float(phase),
        object_absorption=float(object_absorption),
        noise=noise,
        output=output,
        photon_probabilities=photon,
        outcome_probabilities=recorded_outcomes(photon, noise),
    )


def trace_zeno(
    beam_splitters: int,
    phase: float = 0.0,
    *,
    object_absorption: float = 1.0,
    noise: NoiseModel = NoiseModel(),
) -> ZenoHistory:
    """Record the arm populations after every beam splitter."""
    count = validate_beam_splitters(beam_splitters)
    splitter, one_pass = _pass_matrices(count, phase, object_absorption, noise)
    density = density_from_path_state(upper_path_state())
    tolerance = max(DEFAULT_ATOL, DENSITY_ROUNDOFF * count)
    populations = [np.diag(density).real]
    for matrix in (splitter, *[one_pass] * (count - 1)):
        density = apply_channel_matrix(density, matrix, atol=tolerance)
        populations.append(np.diag(density).real)
    upper, lower, lost, absorbed = np.array(populations).T
    return ZenoHistory(count, upper, lower, lost + absorbed)


def optics_matrix(
    object_absorption: float,
    noise: NoiseModel,
    phase: float = 0.0,
) -> NDArray[np.complex128]:
    """Return everything between two beam splitters as one channel matrix."""
    absorption = validate_probability(object_absorption, name="object_absorption")
    return (
        channel_matrix(arm_loss_channel(noise.upper_loss, noise.lower_loss))
        @ channel_matrix(absorber_channel(absorption))
        @ channel_matrix(dephasing_channel(noise.dephasing))
        @ channel_matrix([embed_path_operator(phase_shifter(validate_phase(phase)))])
    )


def _pass_matrices(
    count: int,
    phase: float,
    object_absorption: float,
    noise: NoiseModel,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Return the first beam splitter and one complete pass after it."""
    splitter = channel_matrix(
        [embed_path_operator(beam_splitter(zeno_reflectivity(count)))]
    )
    return splitter, splitter @ optics_matrix(object_absorption, noise, phase)
