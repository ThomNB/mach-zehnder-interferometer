"""Deterministic ideal Elitzur-Vaidman interrogation of a lower-arm absorber."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Mapping

import numpy as np
from numpy.typing import NDArray

from quantum_counterfactuality.core.arrays import (
    readonly_complex,
    readonly_float_mapping,
)
from quantum_counterfactuality.core.measurement import measure_lower_path_absorption
from quantum_counterfactuality.core.operators import beam_splitter, phase_shifter
from quantum_counterfactuality.core.states import upper_path_state
from quantum_counterfactuality.core.validation import (
    DEFAULT_ATOL,
    validate_phase,
    validate_probabilities,
    validate_reflectivity,
)

OUTCOME_LABELS: Final[tuple[str, str, str]] = ("D0", "D1", "ABSORBED")


@dataclass(frozen=True)
class ElitzurVaidmanResult:
    """Immutable states and outcome probabilities with an absorber in place.

    ``surviving_branch`` and ``output_branch`` are unnormalized: their squared
    norms carry the survival probability, so ``|output_branch|**2`` gives the
    unconditional ``D0``/``D1`` probabilities. ``conditional_state`` and
    ``conditional_output_state`` are the normalized states of a photon known to
    have survived, or ``None`` when no photon can survive.
    """

    first_beam_splitter_reflectivity: float
    second_beam_splitter_reflectivity: float
    phase: float
    input_state: NDArray[np.complex128]
    after_first_beam_splitter: NDArray[np.complex128]
    after_phase_shifter: NDArray[np.complex128]
    surviving_branch: NDArray[np.complex128]
    output_branch: NDArray[np.complex128]
    conditional_state: NDArray[np.complex128] | None
    conditional_output_state: NDArray[np.complex128] | None
    survival_probability: float
    outcome_probabilities: Mapping[str, float]

    def __post_init__(self) -> None:
        """Defensively freeze array and mapping contents."""
        for name in (
            "input_state",
            "after_first_beam_splitter",
            "after_phase_shifter",
            "surviving_branch",
            "output_branch",
            "conditional_state",
            "conditional_output_state",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, readonly_complex(value))
        object.__setattr__(
            self,
            "outcome_probabilities",
            readonly_float_mapping(self.outcome_probabilities),
        )


def simulate_elitzur_vaidman(
    first_reflectivity: float = 0.5,
    second_reflectivity: float = 0.5,
    phase: float = 0.0,
    *,
    atol: float = DEFAULT_ATOL,
) -> ElitzurVaidmanResult:
    """Send one photon through ``B1``, ``P``, the lower-arm absorber, and ``B2``.

    The object-free control experiment is deliberately not a flag here: it is
    exactly :func:`simulate_mach_zehnder` with the same optical settings.
    """
    first_value = validate_reflectivity(first_reflectivity, name="first_reflectivity")
    second_value = validate_reflectivity(
        second_reflectivity,
        name="second_reflectivity",
    )
    phase_value = validate_phase(phase)

    input_vector = upper_path_state()
    after_first = beam_splitter(first_value) @ input_vector
    after_phase = phase_shifter(phase_value) @ after_first
    measurement = measure_lower_path_absorption(after_phase, atol=atol)

    second_operator = beam_splitter(second_value)
    output_branch = second_operator @ measurement.surviving_branch
    conditional_output = (
        None
        if measurement.conditional_state is None
        else second_operator @ measurement.conditional_state
    )
    probabilities = validate_probabilities(
        {
            "D0": float(np.abs(output_branch[0]) ** 2),
            "D1": float(np.abs(output_branch[1]) ** 2),
            "ABSORBED": measurement.absorption_probability,
        },
        labels=OUTCOME_LABELS,
        atol=atol,
    )
    return ElitzurVaidmanResult(
        first_beam_splitter_reflectivity=first_value,
        second_beam_splitter_reflectivity=second_value,
        phase=phase_value,
        input_state=input_vector,
        after_first_beam_splitter=after_first,
        after_phase_shifter=after_phase,
        surviving_branch=measurement.surviving_branch,
        output_branch=output_branch,
        conditional_state=measurement.conditional_state,
        conditional_output_state=conditional_output,
        survival_probability=measurement.survival_probability,
        outcome_probabilities=probabilities,
    )
