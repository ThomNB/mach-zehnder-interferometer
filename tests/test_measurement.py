"""Tests for the ideal lower-arm absorption measurement."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from quantum_counterfactuality.core.measurement import (
    absorption_operator,
    measure_lower_path_absorption,
    survival_operator,
)
from quantum_counterfactuality.core.states import lower_path_state, upper_path_state


def test_measurement_operators_are_complete() -> None:
    survive, absorb = survival_operator(), absorption_operator()

    np.testing.assert_array_equal(
        survive.conj().T @ survive + absorb.conj().T @ absorb,
        np.eye(2),
    )


def test_surviving_branch_keeps_its_norm_and_conditional_state_does_not() -> None:
    state = np.array([1.0, 1j]) / np.sqrt(2.0)

    result = measure_lower_path_absorption(state)

    np.testing.assert_allclose(result.surviving_branch, [1.0 / np.sqrt(2.0), 0.0])
    assert result.conditional_state is not None
    np.testing.assert_allclose(result.conditional_state, [1.0, 0.0])
    assert result.survival_probability == pytest.approx(0.5)
    assert result.absorption_probability == pytest.approx(0.5)


def test_certain_absorption_has_no_conditional_state() -> None:
    result = measure_lower_path_absorption(lower_path_state())

    assert result.absorption_probability == 1.0
    assert result.survival_probability == 0.0
    assert result.conditional_state is None


def test_upper_path_photon_is_undisturbed() -> None:
    result = measure_lower_path_absorption(upper_path_state())

    assert result.absorption_probability == 0.0
    np.testing.assert_array_equal(result.conditional_state, upper_path_state())


def test_survival_retains_the_upper_amplitude_phase() -> None:
    """Conditioning rescales the amplitude; it must not discard its phase."""
    state = np.array([0.6j, 0.8])

    result = measure_lower_path_absorption(state)

    np.testing.assert_allclose(result.conditional_state, [1j, 0.0])


def test_unnormalized_input_is_rejected() -> None:
    """Feeding a surviving branch back in as a state is a modeling error."""
    with pytest.raises(ValueError, match="normalized"):
        measure_lower_path_absorption([1.0 / np.sqrt(2.0), 0.0])


def test_measurement_record_is_immutable() -> None:
    result = measure_lower_path_absorption(upper_path_state())

    with pytest.raises(FrozenInstanceError):
        result.survival_probability = 0.0  # type: ignore[misc]
    with pytest.raises(ValueError):
        result.surviving_branch[0] = 0.0
