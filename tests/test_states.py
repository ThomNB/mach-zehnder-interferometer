"""Tests for path-basis states and shared validation."""

from __future__ import annotations

import numpy as np
import pytest

from quantum_counterfactuality.core.states import lower_path_state, upper_path_state
from quantum_counterfactuality.core.validation import (
    DEFAULT_ATOL,
    validate_atol,
    validate_state,
)


def test_path_basis_is_orthonormal() -> None:
    """The upper/lower path vectors form an orthonormal basis."""
    upper = upper_path_state()
    lower = lower_path_state()

    assert upper.dtype == np.complex128
    assert lower.dtype == np.complex128
    assert np.vdot(upper, upper) == pytest.approx(1.0)
    assert np.vdot(lower, lower) == pytest.approx(1.0)
    assert np.vdot(upper, lower) == pytest.approx(0.0)


def test_path_state_factories_return_fresh_arrays() -> None:
    """A caller cannot mutate state returned to a different caller."""
    first = upper_path_state()
    second = upper_path_state()

    first[0] = 0.0

    np.testing.assert_array_equal(second, np.array([1.0, 0.0], dtype=np.complex128))
    assert not np.shares_memory(first, second)


def test_validate_state_returns_a_complex_copy() -> None:
    """Validated state data are copied into the canonical complex dtype."""
    original = np.array([1.0, 0.0])

    validated = validate_state(original)
    original[0] = 0.0

    assert validated.dtype == np.complex128
    np.testing.assert_array_equal(validated, np.array([1.0, 0.0], dtype=np.complex128))


@pytest.mark.parametrize(
    "state",
    [
        np.array([1.0, 1.0], dtype=np.complex128),
        np.array([1.0], dtype=np.complex128),
        np.eye(2, dtype=np.complex128),
        np.array([np.nan, 0.0], dtype=np.complex128),
        np.array([np.inf, 0.0], dtype=np.complex128),
    ],
)
def test_validate_state_rejects_invalid_vectors(state: np.ndarray) -> None:
    """Malformed, non-finite, and non-normalized states are rejected."""
    with pytest.raises(ValueError):
        validate_state(state)


@pytest.mark.parametrize("atol", [0.0, -1.0, np.nan, np.inf])
def test_validate_atol_rejects_nonpositive_or_nonfinite_values(atol: float) -> None:
    """Physical checks require a finite positive absolute tolerance."""
    with pytest.raises(ValueError):
        validate_atol(atol)


@pytest.mark.parametrize("atol", [True, "1e-12", None])
def test_validate_atol_rejects_nonreal_values(atol: object) -> None:
    """Boolean and non-real tolerance values are rejected explicitly."""
    with pytest.raises(TypeError):
        validate_atol(atol)  # type: ignore[arg-type]


def test_default_tolerance_is_one_trillionth() -> None:
    """The project has one documented invariant tolerance."""
    assert DEFAULT_ATOL == 1e-12

