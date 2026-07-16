"""Tests for ideal Mach-Zehnder optical operators."""

from __future__ import annotations

import numpy as np
import pytest

from quantum_counterfactuality.core.operators import beam_splitter, phase_shifter
from quantum_counterfactuality.core.validation import DEFAULT_ATOL


@pytest.mark.parametrize("reflectivity", [0.0, 0.2, 0.5, 0.8, 1.0])
def test_beam_splitter_is_unitary(reflectivity: float) -> None:
    """Every allowed ideal beam splitter preserves state norm."""
    operator = beam_splitter(reflectivity)

    np.testing.assert_allclose(
        operator.conj().T @ operator,
        np.eye(2),
        rtol=0.0,
        atol=DEFAULT_ATOL,
    )
    assert operator.dtype == np.complex128


def test_balanced_beam_splitter_matches_project_convention() -> None:
    """A balanced splitter uses positive imaginary off-diagonal amplitudes."""
    expected = np.array([[1.0, 1j], [1j, 1.0]], dtype=np.complex128) / np.sqrt(2.0)

    np.testing.assert_allclose(beam_splitter(0.5), expected, rtol=0.0, atol=DEFAULT_ATOL)


@pytest.mark.parametrize("phase", [0.0, np.pi / 4, np.pi / 2, np.pi, 2.0 * np.pi])
def test_phase_shifter_is_unitary(phase: float) -> None:
    """Every finite lower-path phase shift preserves state norm."""
    operator = phase_shifter(phase)

    np.testing.assert_allclose(
        operator.conj().T @ operator,
        np.eye(2),
        rtol=0.0,
        atol=DEFAULT_ATOL,
    )
    assert operator.dtype == np.complex128


def test_phase_shifter_only_changes_lower_path() -> None:
    """The upper amplitude is unchanged while the lower gains exp(i phi)."""
    phase = np.pi / 3
    expected = np.diag([1.0, np.exp(1j * phase)]).astype(np.complex128)

    np.testing.assert_allclose(phase_shifter(phase), expected, rtol=0.0, atol=DEFAULT_ATOL)


@pytest.mark.parametrize("reflectivity", [-0.1, 1.1, np.nan, np.inf, -np.inf])
def test_beam_splitter_rejects_out_of_range_or_nonfinite_reflectivity(
    reflectivity: float,
) -> None:
    """Reflectivity is a finite probability in the closed unit interval."""
    with pytest.raises(ValueError):
        beam_splitter(reflectivity)


@pytest.mark.parametrize("reflectivity", [True, False, "0.5", None])
def test_beam_splitter_rejects_nonreal_reflectivity(reflectivity: object) -> None:
    """Booleans and non-real reflectivities are not physical inputs."""
    with pytest.raises(TypeError):
        beam_splitter(reflectivity)  # type: ignore[arg-type]


@pytest.mark.parametrize("phase", [np.nan, np.inf, -np.inf])
def test_phase_shifter_rejects_nonfinite_phase(phase: float) -> None:
    """Only finite phases are accepted."""
    with pytest.raises(ValueError):
        phase_shifter(phase)


@pytest.mark.parametrize("phase", [True, False, "pi", None])
def test_phase_shifter_rejects_nonreal_phase(phase: object) -> None:
    """Booleans and non-real phase values are rejected."""
    with pytest.raises(TypeError):
        phase_shifter(phase)  # type: ignore[arg-type]
