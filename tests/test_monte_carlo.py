"""Tests for reproducible single-photon Monte Carlo experiments."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from quantum_counterfactuality.core.validation import DEFAULT_ATOL
from quantum_counterfactuality.simulation.monte_carlo import (
    MonteCarloResult,
    run_single_trial,
    run_trials,
)


def test_default_bright_port_is_always_detected() -> None:
    """The ideal default dark-port probability is exactly zero in sampling."""
    detections = {run_single_trial(seed=seed) for seed in range(20)}

    assert detections == {"D1"}


def test_single_trial_is_reproducible_with_a_seed() -> None:
    """The same local seed reproduces a nontrivial single detection."""
    first = run_single_trial(phase=np.pi / 3, seed=52)
    second = run_single_trial(phase=np.pi / 3, seed=52)

    assert first == second
    assert first in {"D0", "D1"}


def test_same_seed_reproduces_counts() -> None:
    """A seeded repeated experiment has stable counts and frequencies."""
    first = run_trials(10_000, phase=np.pi / 3, seed=42)
    second = run_trials(10_000, phase=np.pi / 3, seed=42)

    assert first.counts == second.counts
    assert first.observed_frequencies == second.observed_frequencies


def test_equivalently_seeded_injected_generators_reproduce_counts() -> None:
    """Callers can inject Generator instances without using global state."""
    first = run_trials(5_000, phase=np.pi / 3, rng=np.random.default_rng(1234))
    second = run_trials(5_000, phase=np.pi / 3, rng=np.random.default_rng(1234))

    assert first.counts == second.counts


def test_trial_statistics_have_the_required_structure() -> None:
    """Counts, frequencies, theory, errors, and standard errors are returned."""
    result = run_trials(1_000, phase=np.pi / 3, seed=7)

    assert isinstance(result, MonteCarloResult)
    assert result.n_trials == 1_000
    assert result.first_beam_splitter_reflectivity == 0.5
    assert result.second_beam_splitter_reflectivity == 0.5
    assert result.phase == pytest.approx(np.pi / 3)
    assert set(result.counts) == {"D0", "D1"}
    assert sum(result.counts.values()) == 1_000
    assert sum(result.observed_frequencies.values()) == pytest.approx(1.0)
    assert result.theoretical_probabilities == pytest.approx(
        {"D0": 0.25, "D1": 0.75},
        abs=DEFAULT_ATOL,
    )
    for detector in ("D0", "D1"):
        assert result.observed_frequencies[detector] == pytest.approx(
            result.counts[detector] / 1_000
        )
        assert result.absolute_errors[detector] == pytest.approx(
            abs(
                result.observed_frequencies[detector]
                - result.theoretical_probabilities[detector]
            )
        )
        expected_standard_error = np.sqrt(
            result.theoretical_probabilities[detector]
            * (1.0 - result.theoretical_probabilities[detector])
            / 1_000
        )
        assert result.standard_errors[detector] == pytest.approx(expected_standard_error)


def test_monte_carlo_agrees_with_theory_within_five_sigma() -> None:
    """A fixed large sample agrees without a brittle random-error threshold."""
    result = run_trials(100_000, phase=np.pi / 3, seed=20260716)

    for detector in ("D0", "D1"):
        assert result.absolute_errors[detector] <= 5.0 * result.standard_errors[detector]


def test_monte_carlo_result_is_deeply_immutable() -> None:
    """Frozen result fields contain read-only defensive mapping copies."""
    result = run_trials(100, phase=np.pi / 3, seed=1)

    with pytest.raises(FrozenInstanceError):
        result.n_trials = 1  # type: ignore[misc]
    for mapping in (
        result.counts,
        result.observed_frequencies,
        result.theoretical_probabilities,
        result.absolute_errors,
        result.standard_errors,
    ):
        with pytest.raises(TypeError):
            mapping["D0"] = 0  # type: ignore[index]


@pytest.mark.parametrize("n_trials", [0, -1, 1.5, True, "100", None])
def test_invalid_trial_counts_raise(n_trials: object) -> None:
    """Photon count must be a positive integer and not a boolean."""
    with pytest.raises((TypeError, ValueError)):
        run_trials(n_trials)  # type: ignore[arg-type]


@pytest.mark.parametrize("seed", [-1, 1.5, True, "42"])
def test_invalid_seeds_raise(seed: object) -> None:
    """Seeds must be non-negative integers and not booleans."""
    with pytest.raises((TypeError, ValueError)):
        run_trials(10, seed=seed)  # type: ignore[arg-type]


def test_rng_and_seed_are_mutually_exclusive() -> None:
    """Ambiguous random-source ownership is rejected."""
    with pytest.raises(ValueError, match="either rng or seed"):
        run_trials(10, rng=np.random.default_rng(1), seed=1)


def test_rng_must_be_a_numpy_generator() -> None:
    """Legacy or unrelated random objects are not silently accepted."""
    with pytest.raises(TypeError, match="Generator"):
        run_trials(10, rng=np.random.RandomState(1))  # type: ignore[arg-type]


def test_sampling_reuses_deterministic_input_validation() -> None:
    """Monte Carlo APIs reject a non-normalized physical state."""
    with pytest.raises(ValueError, match="normalized"):
        run_trials(10, input_state=np.array([1.0, 1.0]), seed=1)
