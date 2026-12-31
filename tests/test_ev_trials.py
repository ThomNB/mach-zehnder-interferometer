"""Tests for three-outcome Monte Carlo sampling and repeated interrogation."""

from __future__ import annotations

import numpy as np
import pytest

from quantum_counterfactuality.experiments.elitzur_vaidman import OUTCOME_LABELS
from quantum_counterfactuality.simulation.ev_trials import (
    run_ev_single_trial,
    run_ev_trials,
    run_repeated_interrogation,
)


def test_counts_are_complete_and_agree_with_theory_within_five_sigma() -> None:
    result = run_ev_trials(200_000, first_reflectivity=0.7, second_reflectivity=0.3, seed=1)

    assert sum(result.counts.values()) == 200_000
    for label in OUTCOME_LABELS:
        assert result.absolute_errors[label] <= 5.0 * result.standard_errors[label]
    assert result.observed_efficiency == pytest.approx(
        0.7 / 1.7,
        abs=5.0 * result.efficiency_standard_error,
    )


def test_seed_and_equivalent_generator_reproduce_each_other() -> None:
    seeded = run_ev_trials(5_000, seed=9)
    injected = run_ev_trials(5_000, rng=np.random.default_rng(9))

    assert seeded.counts == injected.counts


def test_single_trials_reproduce_the_three_outcome_distribution() -> None:
    rng = np.random.default_rng(4)
    outcomes = [run_ev_single_trial(rng=rng) for _ in range(4_000)]

    frequencies = [outcomes.count(label) / 4_000 for label in OUTCOME_LABELS]
    assert frequencies == pytest.approx([0.25, 0.25, 0.5], abs=0.04)


def test_efficiency_is_undefined_without_conclusive_photons() -> None:
    result = run_ev_trials(50, first_reflectivity=1.0, second_reflectivity=0.0, seed=1)

    assert result.counts["D1"] == 50
    assert result.observed_efficiency is None
    assert result.efficiency_standard_error is None


@pytest.mark.parametrize("r1", [0.5, 0.9])
def test_repeating_until_conclusive_realizes_the_efficiency(r1: float) -> None:
    objects = 100_000
    result = run_repeated_interrogation(
        objects,
        first_reflectivity=r1,
        second_reflectivity=1.0 - r1,
        seed=6,
    )
    efficiency = r1 / (1.0 + r1)

    assert result.unresolved == 0
    assert result.found_without_absorption + result.absorbed == objects
    assert result.interaction_free_fraction == pytest.approx(
        efficiency,
        abs=5.0 * np.sqrt(efficiency * (1.0 - efficiency) / objects),
    )
    assert result.mean_photons == pytest.approx(1.0 / (1.0 - r1**2), rel=0.03)


def test_photon_budget_leaves_objects_unresolved() -> None:
    result = run_repeated_interrogation(
        100,
        first_reflectivity=1.0,
        second_reflectivity=0.0,
        max_photons=3,
        seed=1,
    )

    assert (result.unresolved, result.photons_sent) == (100, 300)
    assert result.interaction_free_fraction is None


@pytest.mark.parametrize("count", [0, -1, 1.5, True])
def test_invalid_counts_are_rejected(count: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        run_ev_trials(count)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        run_repeated_interrogation(count)  # type: ignore[arg-type]


def test_rng_and_seed_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match="either rng or seed"):
        run_ev_trials(10, rng=np.random.default_rng(1), seed=1)
