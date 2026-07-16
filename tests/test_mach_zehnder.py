"""Tests for deterministic ideal Mach-Zehnder evolution."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from quantum_counterfactuality.core.operators import beam_splitter, phase_shifter
from quantum_counterfactuality.core.states import lower_path_state, upper_path_state
from quantum_counterfactuality.core.validation import DEFAULT_ATOL
from quantum_counterfactuality.experiments.mach_zehnder import (
    MachZehnderResult,
    PhaseScanResult,
    scan_phases,
    simulate_mach_zehnder,
    theoretical_probabilities,
)


def test_operator_order_exposes_expected_intermediate_states() -> None:
    """The result spells out B1, then lower-path P, then B2 application."""
    phase = np.pi / 3
    result = simulate_mach_zehnder(0.5, 0.5, phase)
    expected_input = upper_path_state()
    expected_after_first = beam_splitter(0.5) @ expected_input
    expected_after_phase = phase_shifter(phase) @ expected_after_first
    expected_output = beam_splitter(0.5) @ expected_after_phase

    np.testing.assert_allclose(result.input_state, expected_input, rtol=0.0, atol=DEFAULT_ATOL)
    np.testing.assert_allclose(
        result.after_first_beam_splitter,
        expected_after_first,
        rtol=0.0,
        atol=DEFAULT_ATOL,
    )
    np.testing.assert_allclose(
        result.after_phase_shifter,
        expected_after_phase,
        rtol=0.0,
        atol=DEFAULT_ATOL,
    )
    np.testing.assert_allclose(result.output_state, expected_output, rtol=0.0, atol=DEFAULT_ATOL)


def test_default_phase_has_d0_dark_and_d1_bright() -> None:
    """With the specified matrix convention, phi=0 routes all light to D1."""
    probabilities = simulate_mach_zehnder().detector_probabilities

    assert probabilities["D0"] == pytest.approx(0.0, abs=DEFAULT_ATOL)
    assert probabilities["D1"] == pytest.approx(1.0, abs=DEFAULT_ATOL)


def test_pi_phase_swaps_bright_and_dark_ports() -> None:
    """At phi=pi the balanced interferometer routes all light to D0."""
    probabilities = theoretical_probabilities(0.5, 0.5, np.pi)

    assert probabilities["D0"] == pytest.approx(1.0, abs=DEFAULT_ATOL)
    assert probabilities["D1"] == pytest.approx(0.0, abs=DEFAULT_ATOL)


def test_pi_over_three_has_nontrivial_probabilities() -> None:
    """The convergence phase has exact balanced-MZI probabilities 1/4 and 3/4."""
    probabilities = theoretical_probabilities(0.5, 0.5, np.pi / 3)

    assert probabilities == pytest.approx({"D0": 0.25, "D1": 0.75}, abs=DEFAULT_ATOL)


@pytest.mark.parametrize("phase", np.linspace(0.0, 2.0 * np.pi, 17))
def test_balanced_probabilities_match_analytical_fringe(phase: float) -> None:
    """Matrix evolution agrees with the independently derived analytical fringe."""
    probabilities = theoretical_probabilities(0.5, 0.5, phase)

    assert probabilities["D0"] == pytest.approx(
        np.sin(phase / 2.0) ** 2,
        abs=DEFAULT_ATOL,
    )
    assert probabilities["D1"] == pytest.approx(
        np.cos(phase / 2.0) ** 2,
        abs=DEFAULT_ATOL,
    )


@pytest.mark.parametrize("first_reflectivity", [0.0, 0.2, 0.5, 0.8, 1.0])
@pytest.mark.parametrize("second_reflectivity", [0.0, 0.3, 0.5, 1.0])
@pytest.mark.parametrize("phase", [-np.pi / 2, 0.0, np.pi / 7, np.pi, 4.0 * np.pi])
def test_probabilities_are_real_nonnegative_and_conserved(
    first_reflectivity: float,
    second_reflectivity: float,
    phase: float,
) -> None:
    """Every ideal parameter combination preserves total Born probability."""
    probabilities = theoretical_probabilities(
        first_reflectivity,
        second_reflectivity,
        phase,
    )

    assert set(probabilities) == {"D0", "D1"}
    assert all(isinstance(value, float) for value in probabilities.values())
    assert all(value >= 0.0 for value in probabilities.values())
    assert sum(probabilities.values()) == pytest.approx(1.0, abs=DEFAULT_ATOL)


def test_custom_normalized_input_is_preserved_by_evolution() -> None:
    """The deterministic API accepts a normalized complex two-path input."""
    input_state = np.array([1.0, 1j], dtype=np.complex128) / np.sqrt(2.0)

    result = simulate_mach_zehnder(0.2, 0.8, np.pi / 5, input_state)

    np.testing.assert_allclose(result.input_state, input_state, rtol=0.0, atol=DEFAULT_ATOL)
    assert sum(result.detector_probabilities.values()) == pytest.approx(1.0, abs=DEFAULT_ATOL)


def test_lower_path_basis_input_is_supported() -> None:
    """The non-default lower basis state follows the same validated pipeline."""
    result = simulate_mach_zehnder(input_state=lower_path_state())

    assert sum(result.detector_probabilities.values()) == pytest.approx(1.0, abs=DEFAULT_ATOL)


def test_theoretical_probabilities_returns_a_fresh_dictionary() -> None:
    """Mutating one convenience result cannot alter a later calculation."""
    first = theoretical_probabilities()
    first["D0"] = 1.0

    second = theoretical_probabilities()

    assert second == {"D0": 0.0, "D1": 1.0}


def test_mach_zehnder_result_is_deeply_immutable() -> None:
    """Frozen fields, read-only arrays, and read-only mappings prevent mutation."""
    result = simulate_mach_zehnder()

    assert isinstance(result, MachZehnderResult)
    with pytest.raises(FrozenInstanceError):
        result.phase = 1.0  # type: ignore[misc]
    with pytest.raises(ValueError):
        result.output_state[0] = 1.0
    with pytest.raises(TypeError):
        result.detector_probabilities["D0"] = 1.0  # type: ignore[index]


def test_phase_scan_returns_complementary_read_only_curves() -> None:
    """A scan stores only deterministic, complementary probability arrays."""
    phases = np.linspace(0.0, 2.0 * np.pi, 33)
    scan = scan_phases(phases)

    assert isinstance(scan, PhaseScanResult)
    assert scan.phases.shape == phases.shape
    assert scan.d0_probabilities.shape == phases.shape
    assert scan.d1_probabilities.shape == phases.shape
    np.testing.assert_allclose(
        scan.d0_probabilities + scan.d1_probabilities,
        np.ones_like(phases),
        rtol=0.0,
        atol=DEFAULT_ATOL,
    )
    np.testing.assert_allclose(
        scan.d0_probabilities,
        np.sin(phases / 2.0) ** 2,
        rtol=0.0,
        atol=DEFAULT_ATOL,
    )
    assert not scan.phases.flags.writeable
    assert not scan.d0_probabilities.flags.writeable
    assert not scan.d1_probabilities.flags.writeable


@pytest.mark.parametrize(
    "phases",
    [
        np.array([]),
        np.array([[0.0, 1.0]]),
        np.array([0.0, np.nan]),
        np.array([0.0, np.inf]),
    ],
)
def test_phase_scan_rejects_invalid_arrays(phases: np.ndarray) -> None:
    """A phase scan requires a non-empty finite one-dimensional real array."""
    with pytest.raises(ValueError):
        scan_phases(phases)


def test_phase_scan_rejects_non_numeric_input() -> None:
    """Non-numeric phase scan data receive a clear type error."""
    with pytest.raises(TypeError):
        scan_phases([0.0, "pi"])


@pytest.mark.parametrize(
    ("keyword", "value"),
    [
        ("first_reflectivity", -0.01),
        ("first_reflectivity", 1.01),
        ("second_reflectivity", -0.01),
        ("second_reflectivity", 1.01),
        ("phase", np.nan),
        ("phase", np.inf),
        ("atol", 0.0),
    ],
)
def test_simulation_rejects_invalid_scalar_inputs(keyword: str, value: float) -> None:
    """All scalar parameters use the shared strict validation policy."""
    with pytest.raises(ValueError):
        simulate_mach_zehnder(**{keyword: value})


def test_simulation_rejects_non_normalized_state() -> None:
    """The deterministic API does not silently normalize caller input."""
    with pytest.raises(ValueError, match="normalized"):
        simulate_mach_zehnder(input_state=np.array([1.0, 1.0]))
