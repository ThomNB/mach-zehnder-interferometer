"""Tests for interaction-free figures of merit and parameter scans."""

from __future__ import annotations

import numpy as np
import pytest

from quantum_counterfactuality.analysis.interaction_free import (
    assess_interaction_free_measurement,
    dark_port_reflectivity,
    scan_dark_port_reflectivity,
    scan_phase_error,
)
from quantum_counterfactuality.experiments.mach_zehnder import simulate_mach_zehnder


def test_balanced_efficiency_is_one_third() -> None:
    found = assess_interaction_free_measurement()

    assert found.efficiency == pytest.approx(1.0 / 3.0)
    assert found.expected_photons == pytest.approx(4.0 / 3.0)
    assert found.false_positive_probability == 0.0
    assert found.dark_port_calibrated
    assert found.posterior_object_probability == 1.0


def test_calibrated_line_keeps_d0_exactly_dark() -> None:
    for r1 in np.random.default_rng(3).random(2_000):
        empty = simulate_mach_zehnder(r1, dark_port_reflectivity(r1))
        assert empty.detector_probabilities["D0"] == 0.0


def test_reflectivity_scan_matches_closed_forms() -> None:
    r = np.linspace(0.0, 0.999, 200)
    scan = scan_dark_port_reflectivity(r)

    np.testing.assert_allclose(scan.success, r * (1.0 - r), atol=1e-14)
    np.testing.assert_allclose(scan.absorption, 1.0 - r, atol=1e-14)
    np.testing.assert_allclose(scan.inconclusive, r**2, atol=1e-14)
    np.testing.assert_allclose(scan.efficiency, r / (1.0 + r), atol=1e-12)
    np.testing.assert_allclose(scan.expected_photons, 1.0 / (1.0 - r**2), rtol=1e-10)
    assert not scan.efficiency.flags.writeable


def test_success_peaks_at_one_quarter_while_efficiency_approaches_one_half() -> None:
    scan = scan_dark_port_reflectivity(np.linspace(0.0, 1.0, 1_001))

    assert scan.success.max() == pytest.approx(0.25)
    assert scan.first_reflectivities[scan.success.argmax()] == pytest.approx(0.5)
    defined = scan.efficiency[:-1]
    assert np.all(np.diff(defined) > 0.0)
    assert 0.499 < defined[-1] < 0.5


def test_no_conclusive_photon_leaves_efficiency_undefined() -> None:
    """At R1=1 the photon never probes the object: 0/0 is not 1/2."""
    found = assess_interaction_free_measurement(1.0, 0.0)

    assert found.efficiency is None
    assert found.expected_photons is None
    assert found.posterior_object_probability is None
    assert np.isnan(scan_dark_port_reflectivity([1.0]).efficiency[0])


def test_phase_error_false_positive_matches_analytic_leak() -> None:
    phases = np.array([0.0, 1e-6, 1e-3, 0.1, 0.5])
    scan = scan_phase_error(phases)

    np.testing.assert_allclose(
        scan.false_positive,
        np.sin(phases / 2.0) ** 2,
        rtol=1e-6,
        atol=0.0,
    )
    np.testing.assert_allclose(scan.true_positive, 0.25, atol=1e-15)


def test_any_leak_forbids_certainty_until_a_tolerance_is_chosen() -> None:
    strict = assess_interaction_free_measurement(phase=1e-3)
    tolerant = assess_interaction_free_measurement(
        phase=1e-3,
        false_positive_tolerance=1e-6,
    )

    assert not strict.dark_port_calibrated
    assert strict.posterior_object_probability < 1.0
    assert tolerant.dark_port_calibrated


@pytest.mark.parametrize("first_reflectivity", [0.1, 0.5, 0.9])
def test_evidence_of_a_click_depends_on_phase_but_not_on_reflectivity(
    first_reflectivity: float,
) -> None:
    """Signal and leak both scale as R1*(1-R1), leaving 1/(4 sin^2(phi/2))."""
    phase, prior = 0.2, 0.05
    scan = scan_phase_error(
        [phase],
        first_reflectivity=first_reflectivity,
        priors=[prior],
    )
    likelihood_ratio = 1.0 / (4.0 * np.sin(phase / 2.0) ** 2)
    odds = likelihood_ratio * prior / (1.0 - prior)

    assert scan.posteriors[0, 0] == pytest.approx(odds / (1.0 + odds))


def test_click_carries_no_information_at_sixty_degrees() -> None:
    scan = scan_phase_error([np.pi / 3], priors=[0.5, 0.1])

    np.testing.assert_allclose(scan.posteriors[:, 0], [0.5, 0.1], atol=1e-12)


@pytest.mark.parametrize("prior", [-0.1, 1.1, np.nan])
def test_invalid_prior_is_rejected(prior: float) -> None:
    with pytest.raises(ValueError, match="prior"):
        assess_interaction_free_measurement(prior_object_probability=prior)


@pytest.mark.parametrize("values", [[], [[0.1]], [np.nan], [1.5]])
def test_invalid_reflectivity_scans_are_rejected(values: list) -> None:
    with pytest.raises(ValueError):
        scan_dark_port_reflectivity(values)


def test_boolean_scans_are_rejected() -> None:
    with pytest.raises(TypeError):
        scan_dark_port_reflectivity([True, False])
