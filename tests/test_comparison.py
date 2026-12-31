"""Tests for comparing schemes at equal certainty."""

from __future__ import annotations

import numpy as np
import pytest

from quantum_counterfactuality.analysis.comparison import (
    SCHEMES,
    compare_schemes,
    detector_records,
    find_gentlest,
    information_per_photon,
    map_schemes,
)
from quantum_counterfactuality.experiments.noisy_interferometer import (
    PHOTON_LABELS,
    NoiseModel,
    recorded_outcomes,
    simulate_noisy_interferometer,
)
from quantum_counterfactuality.experiments.sweeps import (
    splitter_matrices,
    sweep_direct,
    sweep_single_pass,
    sweep_zeno,
    zeno_splitters,
)
from quantum_counterfactuality.experiments.zeno import simulate_zeno
from quantum_counterfactuality.simulation.sequential import run_sequential_test

BENCH = NoiseModel(0.01, 0.05, 0.05, 0.7, 1e-4)


def _optics(loss: float, dephasing: float) -> NoiseModel:
    return NoiseModel(dephasing, loss, loss, 0.7, 1e-4)


def test_sweeps_equal_the_single_setting_engines() -> None:
    noise = NoiseModel(0.2, 0.1, 0.3, 0.6, 0.01)
    r1, r2, counts = [0.0, 0.3, 0.9], [0.1, 1.0], [2, 5, 40]

    single = sweep_single_pass(
        splitter_matrices(r1), splitter_matrices(r2), object_absorption=0.4, noise=noise
    )
    zeno = sweep_zeno(
        counts, zeno_splitters(counts, [1.0]), object_absorption=0.4, noise=noise
    )

    for i, first in enumerate(r1):
        for j, second in enumerate(r2):
            expected = simulate_noisy_interferometer(
                first, second, object_absorption=0.4, noise=noise
            ).photon_probabilities
            np.testing.assert_allclose(single[i, j], list(expected.values()), atol=1e-13)
    for k, count in enumerate(counts):
        expected = simulate_zeno(
            count, object_absorption=0.4, noise=noise
        ).photon_probabilities
        np.testing.assert_allclose(zeno[k, 0], list(expected.values()), atol=1e-13)


def test_direct_light_is_the_interferometer_without_splitting() -> None:
    noise = NoiseModel(0.3, 0.1, 0.2, 0.6, 0.01)

    once, thrice = sweep_direct([1, 3], object_absorption=0.4, noise=noise)

    corner = simulate_noisy_interferometer(0.0, 1.0, object_absorption=0.4, noise=noise)
    np.testing.assert_allclose(
        once, list(corner.photon_probabilities.values()), atol=1e-14
    )
    through = 0.6 * 0.8
    np.testing.assert_allclose(
        thrice,
        [0, through**3, 0.6 * 0.2 * (1 + through + through**2), 0.4 * (1 + through + through**2)],
        atol=1e-14,
    )


def test_records_treat_an_absorbed_photon_as_missing() -> None:
    noise = NoiseModel(detector_efficiency=0.6, dark_count_probability=0.05)
    photon = np.array([0.3, 0.2, 0.1, 0.4])

    scalar = recorded_outcomes(
        dict(zip(PHOTON_LABELS, (0.3, 0.2, 0.5, 0.0), strict=True)), noise
    )

    records = detector_records(photon, noise)
    np.testing.assert_allclose(records, list(scalar.values())[:4], atol=1e-15)
    assert records.sum() == pytest.approx(1.0)


def test_information_has_its_limiting_values() -> None:
    p, q = np.array([0.8, 0.2, 0, 0]), np.array([0.5, 0.5, 0, 0])

    assert information_per_photon(p, p) == 0.0
    assert information_per_photon(p, q) == pytest.approx(
        0.8 * np.log(1.6) + 0.2 * np.log(0.4)
    )
    assert information_per_photon(p, [1.0, 0, 0, 0]) == np.inf


def test_direct_light_has_a_known_cost() -> None:
    """Every photon is absorbed, and a missing click is the only evidence."""
    noise = NoiseModel(lower_loss=0.05, detector_efficiency=0.7)

    direct = find_gentlest("direct", noise=noise)

    assert direct.settings["passes"] == 1
    assert direct.dose_per_decade == pytest.approx(
        np.log(10) / -np.log(1 - 0.95 * 0.7)
    )


def test_optimum_beats_random_settings_of_the_same_scheme() -> None:
    rng = np.random.default_rng(7)
    optima = compare_schemes(noise=BENCH)

    def dose(simulate) -> float:
        present, empty = (
            np.array(list(simulate(absorption).photon_probabilities.values()))
            for absorption in (1.0, 0.0)
        )
        information = information_per_photon(
            detector_records(present, BENCH), detector_records(empty, BENCH)
        )
        return present[3] * np.log(10) / information

    for r1, r2 in rng.random((200, 2)):
        assert optima["single_pass"].dose_per_decade < 1.02 * dose(
            lambda a: simulate_noisy_interferometer(
                r1, r2, object_absorption=a, noise=BENCH
            )
        )
    for count in range(3, 80):
        assert optima["zeno"].dose_per_decade < 1.02 * dose(
            lambda a: simulate_zeno(count, object_absorption=a, noise=BENCH)
        )


def test_ranking_on_the_illustrative_bench() -> None:
    optima = compare_schemes(noise=BENCH)

    assert tuple(optima) == SCHEMES
    direct, single, zeno = (optima[key].dose_per_decade for key in SCHEMES)
    assert direct / zeno > 9
    assert single / zeno > 4
    assert optima["direct"].photons_per_decade < optima["zeno"].photons_per_decade


def test_zeno_loses_when_the_optics_are_bad_enough() -> None:
    lossy = compare_schemes(noise=_optics(0.6, 0.01))
    dephased = compare_schemes(noise=_optics(0.001, 1.0))

    assert lossy["single_pass"].dose_per_decade < lossy["zeno"].dose_per_decade
    assert dephased["direct"].dose_per_decade < dephased["zeno"].dose_per_decade


def test_noise_favors_turning_less_than_the_ideal_angle() -> None:
    noise = _optics(0.2, 0.1)

    free = find_gentlest("zeno", noise=noise)
    ideal = find_gentlest("zeno", noise=noise, turns=(1.0,))

    assert free.settings["turn"] < 1.0
    assert ideal.dose_per_decade > 1.2 * free.dose_per_decade


@pytest.mark.parametrize("ratio", [0.5, 2.0])
def test_gain_for_faint_objects_depends_on_object_over_loss(ratio: float) -> None:
    gains = []
    for loss in (0.05, 0.005, 0.0005):
        optima = compare_schemes(
            noise=_optics(loss, loss / 5), object_absorption=ratio * loss
        )
        gains.append(optima["direct"].dose_per_decade / optima["zeno"].dose_per_decade)

    assert max(gains) / min(gains) < 1.02
    assert 1.0 < min(gains) and max(gains) < 1.4


def test_map_agrees_with_individual_comparisons() -> None:
    grid = map_schemes([0.01, 0.1], [0.05])
    cell = compare_schemes(noise=_optics(0.1, 0.05))

    assert grid.zeno.shape == (1, 2)
    assert grid.zeno[0, 1] == cell["zeno"].dose_per_decade
    assert grid.direct[0, 1] == cell["direct"].dose_per_decade


@pytest.mark.parametrize("scheme", SCHEMES)
def test_sequential_test_keeps_its_error_rates(scheme: str) -> None:
    optimum = find_gentlest(scheme, noise=BENCH)
    runs, error = 20_000, 0.05
    slack = 5 * np.sqrt(error / runs)

    for present in (True, False):
        result = run_sequential_test(
            optimum, error=error, object_present=present, n_runs=runs, seed=3
        )
        assert result.undecided == 0
        # Wald's guarantee for each limit is error / (1 - error).
        assert 1 - result.correct <= error / (1 - error) + slack


@pytest.mark.parametrize("scheme", SCHEMES)
def test_simulated_cost_respects_and_approaches_the_bound(scheme: str) -> None:
    optimum = find_gentlest(scheme, noise=BENCH)

    loose = run_sequential_test(optimum, error=0.01, seed=1)
    strict = run_sequential_test(optimum, error=1e-9, seed=2)

    for result in (loose, strict):
        least = optimum.least_dose(result.error)
        assert result.mean_absorbed >= least - 4 * result.absorbed_standard_error
        # Wald's identity links both means exactly.
        assert result.mean_absorbed == pytest.approx(
            optimum.absorption_probability * result.mean_photons,
            abs=5 * result.absorbed_standard_error + 1e-9,
        )
    assert strict.mean_absorbed < 1.1 * optimum.least_dose(1e-9)


def test_unharmed_objects_need_a_gentle_scheme() -> None:
    results = {
        scheme: run_sequential_test(optimum, seed=5)
        for scheme, optimum in compare_schemes(noise=BENCH).items()
    }

    assert results["direct"].unharmed == 0.0
    assert results["zeno"].unharmed > 0.6 > results["single_pass"].unharmed


def test_photon_limit_is_reported_instead_of_hidden() -> None:
    result = run_sequential_test(
        find_gentlest("zeno", noise=BENCH), max_photons=1, n_runs=100, seed=1
    )

    assert result.undecided > 0


def test_equal_seeds_reproduce_and_bad_requests_fail() -> None:
    optimum = find_gentlest("zeno", noise=BENCH)

    assert run_sequential_test(optimum, seed=4, n_runs=500) == run_sequential_test(
        optimum, rng=np.random.default_rng(4), n_runs=500
    )
    with pytest.raises(ValueError, match="scheme"):
        find_gentlest("magic", noise=BENCH)
    for error in (0.0, 0.5, 0.9):
        with pytest.raises(ValueError, match="error"):
            optimum.least_dose(error)
        with pytest.raises(ValueError, match="error"):
            run_sequential_test(optimum, error=error)


def test_invisible_object_can_never_be_found() -> None:
    optimum = find_gentlest("zeno", noise=BENCH, object_absorption=0.0)

    assert optimum.dose_per_decade == np.inf


def test_documented_limits_of_the_zeno_advantage() -> None:
    """The published boundaries lie between these pairs of settings."""

    def zeno_wins(other: str, loss: float, dephasing: float) -> bool:
        optima = compare_schemes(noise=_optics(loss, dephasing))
        return optima["zeno"].dose_per_decade < optima[other].dose_per_decade

    for loss, dephasing in ((0.42, 0.001), (0.54, 0.1)):
        assert zeno_wins("single_pass", loss - 0.02, dephasing)
        assert not zeno_wins("single_pass", loss + 0.02, dephasing)
    for loss, dephasing in ((0.001, 0.69), (0.3, 0.40)):
        assert zeno_wins("direct", loss, dephasing - 0.03)
        assert not zeno_wins("direct", loss, dephasing + 0.03)
