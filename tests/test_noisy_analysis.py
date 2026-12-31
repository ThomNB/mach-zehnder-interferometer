"""Tests for evidence, recalibration, and sampling with imperfections."""

from __future__ import annotations

import numpy as np
import pytest

from quantum_counterfactuality.analysis.interaction_free import (
    assess_interaction_free_measurement,
)
from quantum_counterfactuality.analysis.noisy_interaction_free import (
    assess_noisy_measurement,
    map_evidence,
    most_informative_reflectivity,
    recalibrated_reflectivity,
    scan_noisy_reflectivity,
    scan_object_absorption,
)
from quantum_counterfactuality.experiments.noisy_interferometer import (
    NOISY_OUTCOME_LABELS,
    NoiseModel,
)
from quantum_counterfactuality.simulation.noisy_trials import (
    run_noisy_interrogation,
    run_noisy_trials,
)

BENCH = NoiseModel(0.01, 0.05, 0.05, 0.7, 1e-3)


def test_perfect_apparatus_agrees_with_phase_two() -> None:
    noisy = assess_noisy_measurement(0.7, 0.3, 0.2, prior_object_probability=0.1)
    ideal = assess_interaction_free_measurement(
        0.7, 0.3, 0.2, prior_object_probability=0.1
    )

    assert noisy.efficiency == pytest.approx(ideal.efficiency)
    assert noisy.posterior_object_probability == pytest.approx(
        ideal.posterior_object_probability
    )


def test_calibrated_dephasing_limits_a_click_to_one_over_two_gamma() -> None:
    for r1 in (0.2, 0.5, 0.95):
        found = assess_noisy_measurement(r1, 1 - r1, noise=NoiseModel(dephasing=0.02))
        assert found.likelihood_ratio == pytest.approx(25.0)


def test_detection_efficiency_lowers_the_fifty_percent_limit() -> None:
    """With overall detection k the efficiency tends to k/(1+k), not 1/2."""
    noise = NoiseModel(upper_loss=0.1, lower_loss=0.1, detector_efficiency=0.7)
    k = 0.9 * 0.7
    r = np.array([0.3, 0.9, 0.9999])

    scan = scan_noisy_reflectivity(r, noise=noise)

    np.testing.assert_allclose(scan.efficiency, r * k / (1 + r * k), rtol=1e-9)
    assert scan.efficiency[-1] == pytest.approx(k / (1 + k), abs=1e-4)


def test_dark_counts_make_extreme_reflectivity_uninformative() -> None:
    """The setting with the best efficiency has the weakest evidence."""
    scan = scan_noisy_reflectivity([0.5, 0.9, 0.99, 0.999], noise=BENCH)

    assert np.all(np.diff(scan.efficiency) > 0.0)
    assert np.all(np.diff(scan.likelihood_ratio) < 0.0)


def test_recalibration_removes_the_leak_from_unequal_loss() -> None:
    noise = NoiseModel(upper_loss=0.05, lower_loss=0.4)
    r2 = recalibrated_reflectivity(0.6, upper_loss=0.05, lower_loss=0.4)

    naive = assess_noisy_measurement(0.6, 0.4, noise=noise)
    tuned = assess_noisy_measurement(0.6, r2, noise=noise)

    assert naive.false_positive_probability > 1e-3
    assert tuned.false_positive_probability == 0.0
    assert recalibrated_reflectivity(0.3) == pytest.approx(0.7)


@pytest.mark.parametrize("phase", [0.0, 0.5, np.pi / 3])
def test_most_informative_setting_beats_every_other_second_beam_splitter(
    phase: float,
) -> None:
    noise = NoiseModel(dephasing=0.1, upper_loss=0.1, lower_loss=0.3)
    visibility = 0.9 * np.cos(phase)
    best = most_informative_reflectivity(0.4, phase, noise=noise)

    ratio = assess_noisy_measurement(0.4, best, phase, noise=noise).likelihood_ratio
    others = [
        assess_noisy_measurement(0.4, r2, phase, noise=noise).likelihood_ratio
        for r2 in np.linspace(0.001, 1.0, 400)
    ]

    assert ratio == pytest.approx(1.0 / (1.0 - visibility**2))
    assert ratio >= max(others) - 1e-9


def test_most_informative_setting_blocks_the_arm_when_fringes_are_inverted() -> None:
    assert most_informative_reflectivity(0.5, np.pi) == 1.0


def test_faint_objects_are_hard_to_find_gently() -> None:
    """eta = r(1-t)/(r(1-t)+1+t) with t = sqrt(1-A), so eta -> r*A/4."""
    absorption = np.array([1e-3, 0.1, 0.5, 1.0])
    t = np.sqrt(1.0 - absorption)

    scan = scan_object_absorption(absorption, first_reflectivity=0.8)

    np.testing.assert_allclose(
        scan.efficiency, 0.8 * (1 - t) / (0.8 * (1 - t) + 1 + t), rtol=1e-6
    )
    assert scan.efficiency[0] == pytest.approx(0.8 * 1e-3 / 4, rel=1e-2)


def test_transparent_object_is_indistinguishable_from_an_empty_arm() -> None:
    found = assess_noisy_measurement(object_absorption=0.0, noise=BENCH)

    assert found.likelihood_ratio == pytest.approx(1.0)
    assert found.posterior_object_probability == pytest.approx(0.5)


def test_undefined_and_certain_evidence_are_distinguished() -> None:
    certain = assess_noisy_measurement()
    blind = assess_noisy_measurement(noise=NoiseModel(detector_efficiency=0.0))

    assert certain.likelihood_ratio == float("inf")
    assert blind.likelihood_ratio is None
    assert blind.posterior_object_probability is None
    assert blind.efficiency == 0.0


def test_evidence_map_shows_what_efficiency_hides() -> None:
    grid = map_evidence([1e-3, 1e-1], [1e-6, 1e-3], noise=BENCH)

    assert grid.efficiency.shape == (2, 2)
    assert np.ptp(grid.efficiency) < 1e-3
    assert grid.likelihood_ratio.max() / grid.likelihood_ratio.min() > 50


def test_no_light_at_the_second_beam_splitter_is_an_error() -> None:
    with pytest.raises(ValueError, match="No light"):
        recalibrated_reflectivity(1.0, upper_loss=1.0)


def test_samples_agree_with_theory_and_reproduce() -> None:
    first = run_noisy_trials(200_000, noise=BENCH, seed=5)
    second = run_noisy_trials(200_000, noise=BENCH, rng=np.random.default_rng(5))

    assert first.counts == second.counts
    assert sum(first.counts.values()) == 200_000
    for label in NOISY_OUTCOME_LABELS:
        assert first.absolute_errors[label] <= 5 * first.standard_errors[label]


def test_repeated_protocol_realizes_the_noisy_efficiency() -> None:
    objects = 50_000
    r1 = 0.8
    expected = assess_noisy_measurement(r1, 1 - r1, noise=BENCH).efficiency

    result = run_noisy_interrogation(
        objects, first_reflectivity=r1, second_reflectivity=1 - r1, noise=BENCH, seed=2
    )

    assert result.interaction_free_fraction == pytest.approx(
        expected, abs=5 * np.sqrt(expected * (1 - expected) / objects)
    )


def test_false_alarms_accumulate_when_an_empty_arm_is_probed_repeatedly() -> None:
    objects, budget = 50_000, 100
    single = assess_noisy_measurement(noise=BENCH).false_positive_probability
    expected = 1.0 - (1.0 - single) ** budget

    result = run_noisy_interrogation(
        objects, object_absorption=0.0, noise=BENCH, max_photons=budget, seed=4
    )

    assert result.absorbed == 0
    assert result.found_without_absorption / objects == pytest.approx(
        expected, abs=5 * np.sqrt(expected * (1 - expected) / objects)
    )
