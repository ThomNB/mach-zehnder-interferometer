"""Interaction-free measurement with imperfect optics and detectors.

Order of events for one photon:

    BS1 -> phase -> dephasing -> object -> arm loss -> BS2 -> detectors

Loss follows the object on purpose. Were it placed before, a lossier lower arm
would shield the object and make the measurement look gentler than it is.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Final, Mapping

import numpy as np
from numpy.typing import NDArray

from quantum_counterfactuality.core.arrays import (
    readonly_complex,
    readonly_float_mapping,
)
from quantum_counterfactuality.core.channels import (
    absorber_channel,
    arm_loss_channel,
    dephasing_channel,
)
from quantum_counterfactuality.core.density_matrix import (
    DENSITY_ROUNDOFF,
    apply_channel,
    density_from_path_state,
    embed_path_operator,
)
from quantum_counterfactuality.core.operators import beam_splitter, phase_shifter
from quantum_counterfactuality.core.states import upper_path_state
from quantum_counterfactuality.core.validation import (
    validate_phase,
    validate_probabilities,
    validate_probability,
    validate_reflectivity,
)

PHOTON_LABELS: Final[tuple[str, ...]] = ("D0", "D1", "LOST", "ABSORBED")
NOISY_OUTCOME_LABELS: Final[tuple[str, ...]] = ("D0", "D1", "BOTH", "NONE", "ABSORBED")


@dataclass(frozen=True)
class NoiseModel:
    """Imperfections of the apparatus; the default is a perfect one.

    ``dephasing`` is the lost fringe visibility. ``dark_count_probability`` is
    the chance that one detector clicks by itself during one photon's time
    window, independently for each detector.
    """

    dephasing: float = 0.0
    upper_loss: float = 0.0
    lower_loss: float = 0.0
    detector_efficiency: float = 1.0
    dark_count_probability: float = 0.0

    def __post_init__(self) -> None:
        """Validate every field as a probability."""
        for field in fields(self):
            value = validate_probability(getattr(self, field.name), name=field.name)
            object.__setattr__(self, field.name, value)


@dataclass(frozen=True)
class NoisyInterferometerResult:
    """Density matrices and outcome probabilities for one noisy setting.

    ``photon_probabilities`` says where the photon ends up.
    ``outcome_probabilities`` says what the experimenter records: exactly one
    detector, both, or none, or an absorption, which the object itself announces.
    """

    first_beam_splitter_reflectivity: float
    second_beam_splitter_reflectivity: float
    phase: float
    object_absorption: float
    noise: NoiseModel
    after_first_beam_splitter: NDArray[np.complex128]
    before_second_beam_splitter: NDArray[np.complex128]
    output: NDArray[np.complex128]
    photon_probabilities: Mapping[str, float]
    outcome_probabilities: Mapping[str, float]

    def __post_init__(self) -> None:
        """Defensively freeze array and mapping contents."""
        for name in (
            "after_first_beam_splitter",
            "before_second_beam_splitter",
            "output",
        ):
            object.__setattr__(self, name, readonly_complex(getattr(self, name)))
        for name in ("photon_probabilities", "outcome_probabilities"):
            object.__setattr__(self, name, readonly_float_mapping(getattr(self, name)))


def simulate_noisy_interferometer(
    first_reflectivity: float = 0.5,
    second_reflectivity: float = 0.5,
    phase: float = 0.0,
    *,
    object_absorption: float = 1.0,
    noise: NoiseModel = NoiseModel(),
) -> NoisyInterferometerResult:
    """Evolve one photon through the imperfect interferometer.

    ``object_absorption=0`` is the empty-arm control experiment.
    """
    first_value = validate_reflectivity(first_reflectivity, name="first_reflectivity")
    second_value = validate_reflectivity(
        second_reflectivity,
        name="second_reflectivity",
    )
    phase_value = validate_phase(phase)
    absorption = validate_probability(object_absorption, name="object_absorption")

    after_first = apply_channel(
        density_from_path_state(upper_path_state()),
        [embed_path_operator(beam_splitter(first_value))],
    )
    density = apply_channel(
        after_first,
        [embed_path_operator(phase_shifter(phase_value))],
    )
    for channel in (
        dephasing_channel(noise.dephasing),
        absorber_channel(absorption),
        arm_loss_channel(noise.upper_loss, noise.lower_loss),
    ):
        density = apply_channel(density, channel)
    output = apply_channel(density, [embed_path_operator(beam_splitter(second_value))])

    photon = validate_probabilities(
        dict(zip(PHOTON_LABELS, np.diag(output).real.tolist(), strict=True)),
        labels=PHOTON_LABELS,
        roundoff=DENSITY_ROUNDOFF,
    )
    return NoisyInterferometerResult(
        first_beam_splitter_reflectivity=first_value,
        second_beam_splitter_reflectivity=second_value,
        phase=phase_value,
        object_absorption=absorption,
        noise=noise,
        after_first_beam_splitter=after_first,
        before_second_beam_splitter=density,
        output=output,
        photon_probabilities=photon,
        outcome_probabilities=_recorded_outcomes(photon, noise),
    )


def _recorded_outcomes(
    photon: Mapping[str, float],
    noise: NoiseModel,
) -> dict[str, float]:
    """Turn photon destinations into detector records.

    A detector stays silent only if it neither registers the photon nor produces
    a dark count. Clicks that coincide with an absorption are recorded as the
    absorption, which is the event that matters.
    """
    quiet = 1.0 - noise.dark_count_probability
    missed = (1.0 - noise.detector_efficiency) * quiet
    recorded = dict.fromkeys(NOISY_OUTCOME_LABELS, 0.0)
    recorded["ABSORBED"] = photon["ABSORBED"]
    for destination, d0_silent, d1_silent in (
        ("D0", missed, quiet),
        ("D1", quiet, missed),
        ("LOST", quiet, quiet),
    ):
        weight = photon[destination]
        recorded["D0"] += weight * (1.0 - d0_silent) * d1_silent
        recorded["D1"] += weight * d0_silent * (1.0 - d1_silent)
        recorded["BOTH"] += weight * (1.0 - d0_silent) * (1.0 - d1_silent)
        recorded["NONE"] += weight * d0_silent * d1_silent
    return validate_probabilities(recorded, labels=NOISY_OUTCOME_LABELS)
