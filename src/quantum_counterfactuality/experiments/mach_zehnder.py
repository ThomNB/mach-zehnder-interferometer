"""Deterministic ideal Mach-Zehnder state evolution and detector probabilities."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from quantum_counterfactuality.core.operators import beam_splitter, phase_shifter
from quantum_counterfactuality.core.states import upper_path_state
from quantum_counterfactuality.core.validation import (
    DEFAULT_ATOL,
    validate_atol,
    validate_phase,
    validate_probabilities,
    validate_reflectivity,
    validate_state,
)


def _readonly_complex_vector(values: ArrayLike) -> NDArray[np.complex128]:
    vector = np.array(values, dtype=np.complex128, copy=True)
    vector.flags.writeable = False
    return vector


def _readonly_float_array(values: ArrayLike) -> NDArray[np.float64]:
    array = np.array(values, dtype=np.float64, copy=True)
    array.flags.writeable = False
    return array


def _readonly_float_mapping(values: Mapping[str, float]) -> Mapping[str, float]:
    return MappingProxyType({key: float(value) for key, value in values.items()})


@dataclass(frozen=True)
class MachZehnderResult:
    """Immutable states and Born probabilities from one deterministic MZI run."""

    first_beam_splitter_reflectivity: float
    second_beam_splitter_reflectivity: float
    phase: float
    input_state: NDArray[np.complex128]
    after_first_beam_splitter: NDArray[np.complex128]
    after_phase_shifter: NDArray[np.complex128]
    output_state: NDArray[np.complex128]
    detector_probabilities: Mapping[str, float]

    def __post_init__(self) -> None:
        """Defensively freeze array and mapping contents."""
        object.__setattr__(self, "input_state", _readonly_complex_vector(self.input_state))
        object.__setattr__(
            self,
            "after_first_beam_splitter",
            _readonly_complex_vector(self.after_first_beam_splitter),
        )
        object.__setattr__(
            self,
            "after_phase_shifter",
            _readonly_complex_vector(self.after_phase_shifter),
        )
        object.__setattr__(self, "output_state", _readonly_complex_vector(self.output_state))
        object.__setattr__(
            self,
            "detector_probabilities",
            _readonly_float_mapping(self.detector_probabilities),
        )


@dataclass(frozen=True)
class PhaseScanResult:
    """Immutable phase coordinates and complementary detector probability curves."""

    first_beam_splitter_reflectivity: float
    second_beam_splitter_reflectivity: float
    phases: NDArray[np.float64]
    d0_probabilities: NDArray[np.float64]
    d1_probabilities: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Defensively freeze all scan arrays."""
        object.__setattr__(self, "phases", _readonly_float_array(self.phases))
        object.__setattr__(
            self,
            "d0_probabilities",
            _readonly_float_array(self.d0_probabilities),
        )
        object.__setattr__(
            self,
            "d1_probabilities",
            _readonly_float_array(self.d1_probabilities),
        )


def simulate_mach_zehnder(
    first_reflectivity: float = 0.5,
    second_reflectivity: float = 0.5,
    phase: float = 0.0,
    input_state: ArrayLike | None = None,
    *,
    atol: float = DEFAULT_ATOL,
) -> MachZehnderResult:
    """Evolve a normalized two-path state through ``B2 @ P @ B1``.

    ``first_reflectivity`` and ``second_reflectivity`` are diagonal probability
    reflectivities. The phase is a lower-path phase in radians.
    """
    tolerance = validate_atol(atol)
    first_value = validate_reflectivity(
        first_reflectivity,
        name="first_reflectivity",
    )
    second_value = validate_reflectivity(
        second_reflectivity,
        name="second_reflectivity",
    )
    phase_value = validate_phase(phase)
    input_vector = (
        upper_path_state()
        if input_state is None
        else validate_state(input_state, atol=tolerance)
    )

    first_operator = beam_splitter(first_value)
    after_first = first_operator @ input_vector

    phase_operator = phase_shifter(phase_value)
    after_phase = phase_operator @ after_first

    second_operator = beam_splitter(second_value)
    output = second_operator @ after_phase

    probabilities = validate_probabilities(
        {
            "D0": float(np.abs(output[0]) ** 2),
            "D1": float(np.abs(output[1]) ** 2),
        },
        atol=tolerance,
    )
    return MachZehnderResult(
        first_beam_splitter_reflectivity=first_value,
        second_beam_splitter_reflectivity=second_value,
        phase=phase_value,
        input_state=input_vector,
        after_first_beam_splitter=after_first,
        after_phase_shifter=after_phase,
        output_state=output,
        detector_probabilities=probabilities,
    )


def theoretical_probabilities(
    first_reflectivity: float = 0.5,
    second_reflectivity: float = 0.5,
    phase: float = 0.0,
    input_state: ArrayLike | None = None,
    *,
    atol: float = DEFAULT_ATOL,
) -> dict[str, float]:
    """Return fresh `D0` and `D1` Born probabilities from matrix evolution."""
    result = simulate_mach_zehnder(
        first_reflectivity,
        second_reflectivity,
        phase,
        input_state,
        atol=atol,
    )
    return dict(result.detector_probabilities)


def scan_phases(
    phases: ArrayLike,
    first_reflectivity: float = 0.5,
    second_reflectivity: float = 0.5,
    input_state: ArrayLike | None = None,
    *,
    atol: float = DEFAULT_ATOL,
) -> PhaseScanResult:
    """Evaluate detector probabilities for a finite one-dimensional phase array."""
    try:
        raw_phases = np.asarray(phases)
    except (TypeError, ValueError) as error:
        raise TypeError("phases must be a numeric one-dimensional array.") from error
    if raw_phases.dtype.kind not in {"i", "u", "f"}:
        raise TypeError("phases must contain finite real numbers, not booleans.")

    phase_values = np.asarray(raw_phases, dtype=np.float64)
    if phase_values.ndim != 1 or phase_values.size == 0:
        raise ValueError("phases must be a non-empty one-dimensional array.")
    if not np.all(np.isfinite(phase_values)):
        raise ValueError("phases must contain only finite values.")

    tolerance = validate_atol(atol)
    first_value = validate_reflectivity(
        first_reflectivity,
        name="first_reflectivity",
    )
    second_value = validate_reflectivity(
        second_reflectivity,
        name="second_reflectivity",
    )
    validated_input = (
        upper_path_state()
        if input_state is None
        else validate_state(input_state, atol=tolerance)
    )

    d0_probabilities = np.empty(phase_values.shape, dtype=np.float64)
    d1_probabilities = np.empty(phase_values.shape, dtype=np.float64)
    for index, phase_value in enumerate(phase_values):
        result = simulate_mach_zehnder(
            first_value,
            second_value,
            float(phase_value),
            validated_input,
            atol=tolerance,
        )
        d0_probabilities[index] = result.detector_probabilities["D0"]
        d1_probabilities[index] = result.detector_probabilities["D1"]

    return PhaseScanResult(
        first_beam_splitter_reflectivity=first_value,
        second_beam_splitter_reflectivity=second_value,
        phases=phase_values,
        d0_probabilities=d0_probabilities,
        d1_probabilities=d1_probabilities,
    )
