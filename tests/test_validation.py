"""Numerical policy for outcome probabilities."""

from __future__ import annotations

import pytest

from quantum_counterfactuality.core.validation import validate_probabilities
from quantum_counterfactuality.experiments.mach_zehnder import theoretical_probabilities


@pytest.mark.parametrize("phase", [1e-6, 1e-9, 1e-12])
def test_small_physical_dark_port_leak_is_not_erased(phase: float) -> None:
    """sin^2(phi/2) far below DEFAULT_ATOL is still a real probability."""
    leak = theoretical_probabilities(phase=phase)["D0"]

    assert leak == pytest.approx(phase**2 / 4.0, rel=1e-3)


def test_amplitude_roundoff_is_reported_as_an_exact_dark_port() -> None:
    """exp(2*pi*i) != 1 in floating point, which is not a physical leak."""
    assert theoretical_probabilities(phase=6.283185307179586)["D0"] == 0.0


def test_custom_outcome_labels_must_match_exactly() -> None:
    assert validate_probabilities({"a": 0.2, "b": 0.8}, labels=("a", "b")) == {
        "a": 0.2,
        "b": 0.8,
    }
    with pytest.raises(ValueError, match="exactly the keys"):
        validate_probabilities({"D0": 0.5, "D1": 0.5}, labels=("D0", "D1", "ABSORBED"))


@pytest.mark.parametrize(
    "probabilities",
    [{"D0": 0.6, "D1": 0.5}, {"D0": -1e-6, "D1": 1.0}, {"D0": float("nan"), "D1": 1.0}],
)
def test_unphysical_probabilities_are_rejected(probabilities: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        validate_probabilities(probabilities)
