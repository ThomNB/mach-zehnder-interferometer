"""Physics acceptance tests for quantum Zeno interrogation."""

from __future__ import annotations

import numpy as np
import pytest

from quantum_counterfactuality.analysis.noisy_interaction_free import (
    assess_noisy_measurement,
)
from quantum_counterfactuality.analysis.zeno import (
    assess_zeno,
    estimate_best_beam_splitters,
    estimate_best_efficiency,
    find_best_beam_splitters,
    scan_beam_splitters,
)
from quantum_counterfactuality.core.channels import (
    absorber_channel,
    arm_loss_channel,
    dephasing_channel,
    dephasing_from_phase_noise,
)
from quantum_counterfactuality.core.density_matrix import (
    apply_channel,
    density_from_path_state,
    embed_path_operator,
)
from quantum_counterfactuality.core.operators import beam_splitter, phase_shifter
from quantum_counterfactuality.experiments.noisy_interferometer import (
    NOISY_OUTCOME_LABELS,
    NoiseModel,
    simulate_noisy_interferometer,
)
from quantum_counterfactuality.experiments.zeno import (
    simulate_zeno,
    trace_zeno,
    zeno_reflectivity,
)
from quantum_counterfactuality.simulation.zeno_trials import run_zeno_trials


def equal_loss(loss: float, **others: float) -> NoiseModel:
    return NoiseModel(upper_loss=loss, lower_loss=loss, **others)


def test_two_beam_splitters_are_the_balanced_phase_three_experiment() -> None:
    rng = np.random.default_rng(1)
    for phase, absorption, *noise in rng.random((200, 7)):
        model = NoiseModel(*noise)
        zeno = simulate_zeno(2, 6 * phase, object_absorption=absorption, noise=model)
        balanced = simulate_noisy_interferometer(
            phase=6 * phase, object_absorption=absorption, noise=model
        )
        np.testing.assert_allclose(zeno.output, balanced.output, atol=1e-14)
        assert dict(zeno.outcome_probabilities) == pytest.approx(
            dict(balanced.outcome_probabilities), abs=1e-13
        )


@pytest.mark.parametrize("count", [2, 3, 10, 257, 5_000])
def test_ideal_outcomes_match_closed_forms(count: int) -> None:
    stay = np.cos(np.pi / (2 * count)) ** 2

    present = simulate_zeno(count).outcome_probabilities
    empty = simulate_zeno(count, object_absorption=0.0).outcome_probabilities

    assert present["D0"] == pytest.approx(stay**count, rel=1e-10)
    assert present["D1"] == pytest.approx(stay ** (count - 1) * (1 - stay), rel=1e-10)
    assert present["ABSORBED"] == pytest.approx(1 - stay ** (count - 1), rel=1e-9)
    assert empty["D0"] == 0.0
    assert empty["D1"] == 1.0


def test_efficiency_exceeds_the_single_pass_limit_and_approaches_one() -> None:
    scan = scan_beam_splitters([2, 4, 5, 10, 100, 10_000])

    assert scan.efficiency[0] == pytest.approx(1 / 3)
    assert np.all(np.diff(scan.efficiency) > 0)
    assert scan.efficiency[2] > 0.5
    assert scan.efficiency[-1] == pytest.approx(1 - np.pi**2 / 4 / 10_000, abs=1e-6)


def test_matrix_power_equals_applying_every_channel_in_turn() -> None:
    rng = np.random.default_rng(4)
    for phase, absorption, *noise in rng.random((10, 7)):
        model = NoiseModel(*(0.2 * np.array(noise[:3])), *noise[3:])
        splitter = [embed_path_operator(beam_splitter(zeno_reflectivity(9)))]
        density = apply_channel(density_from_path_state([1.0, 0.0]), splitter)
        for _ in range(8):
            for channel in (
                [embed_path_operator(phase_shifter(phase))],
                dephasing_channel(model.dephasing),
                absorber_channel(absorption),
                arm_loss_channel(model.upper_loss, model.lower_loss),
                splitter,
            ):
                density = apply_channel(density, channel)

        result = simulate_zeno(9, phase, object_absorption=absorption, noise=model)

        np.testing.assert_allclose(result.output, density, atol=1e-13)


def _trajectories(
    count: int,
    passes: int,
    sigma: float,
    absorption: float,
    noise: NoiseModel,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Follow photons through every pass with amplitudes and dice only."""
    angle = np.pi / (2 * (passes + 1))
    upper = np.full(count, np.cos(angle), dtype=complex)
    lower = np.full(count, 1j * np.sin(angle))
    fate = np.full(count, "flying", dtype="<U8")

    def jump(arm: np.ndarray, other: np.ndarray, probability: float, name: str):
        happens = rng.random(count) < probability * np.abs(arm) ** 2
        fate[(fate == "flying") & happens] = name
        arm = arm * np.sqrt(1 - probability)
        norm = np.sqrt(np.abs(arm) ** 2 + np.abs(other) ** 2)
        return arm / norm, other / norm

    for _ in range(passes):
        lower = lower * np.exp(1j * rng.normal(0.0, sigma, count))
        lower, upper = jump(lower, upper, absorption, "ABSORBED")
        lower, upper = jump(lower, upper, noise.lower_loss, "LOST")
        upper, lower = jump(upper, lower, noise.upper_loss, "LOST")
        upper, lower = (
            np.cos(angle) * upper + 1j * np.sin(angle) * lower,
            1j * np.sin(angle) * upper + np.cos(angle) * lower,
        )
    at_d0 = rng.random(count) < np.abs(upper) ** 2
    seen = (fate == "flying") & (rng.random(count) < noise.detector_efficiency)
    dark = rng.random((2, count)) < noise.dark_count_probability
    d0, d1 = (seen & at_d0) | dark[0], (seen & ~at_d0) | dark[1]
    alive = fate != "ABSORBED"
    return {
        "D0": float(np.mean(alive & d0 & ~d1)),
        "D1": float(np.mean(alive & d1 & ~d0)),
        "BOTH": float(np.mean(alive & d0 & d1)),
        "NONE": float(np.mean(alive & ~d0 & ~d1)),
        "ABSORBED": float(np.mean(~alive)),
    }


@pytest.mark.parametrize("absorption", [0.0, 0.3, 1.0])
def test_photon_by_photon_simulation_agrees(absorption: float) -> None:
    count, sigma = 300_000, 0.4
    noise = NoiseModel(dephasing_from_phase_noise(sigma), 0.03, 0.06, 0.8, 0.02)

    theory = simulate_zeno(
        8, object_absorption=absorption, noise=noise
    ).outcome_probabilities
    observed = _trajectories(count, 7, sigma, absorption, noise, np.random.default_rng(2))

    for label in NOISY_OUTCOME_LABELS:
        error = np.sqrt(theory[label] * (1 - theory[label]) / count)
        assert abs(observed[label] - theory[label]) <= 5 * error


def test_loss_with_an_object_matches_the_geometric_series() -> None:
    count, loss, detected = 12, 0.04, 0.7
    stay = np.cos(np.pi / (2 * count)) ** 2
    survive = stay * (1 - loss)
    success = detected * stay * survive ** (count - 1)
    absorbed = (1 - stay) * (1 - survive ** (count - 1)) / (1 - survive)

    found = assess_zeno(count, noise=equal_loss(loss, detector_efficiency=detected))

    assert found.success_probability == pytest.approx(success)
    assert found.absorption_probability == pytest.approx(absorbed)


@pytest.mark.parametrize("loss", [0.002, 0.01, 0.05])
def test_loss_creates_an_optimal_number_near_the_estimate(loss: float) -> None:
    best = find_best_beam_splitters(
        noise=equal_loss(loss), minimum_likelihood_ratio=10.0
    )

    assert best.beam_splitters == pytest.approx(
        estimate_best_beam_splitters(loss), rel=0.02
    )
    assert best.assessment.efficiency == pytest.approx(
        estimate_best_efficiency(loss), abs=0.006
    )
    assert not best.at_search_limit


@pytest.mark.parametrize("demanded", [5.0, 20.0, 45.0, 54.0])
def test_optimum_search_agrees_with_checking_every_number(demanded: float) -> None:
    noise = equal_loss(
        0.05, dephasing=0.01, detector_efficiency=0.7, dark_count_probability=1e-4
    )
    counts = np.arange(2, 401)
    scan = scan_beam_splitters(counts, noise=noise)
    allowed = scan.likelihood_ratio >= demanded

    best = find_best_beam_splitters(
        noise=noise, maximum=400, minimum_likelihood_ratio=demanded
    )

    assert best.beam_splitters == counts[allowed][scan.efficiency[allowed].argmax()]


def test_efficiency_without_evidence_is_a_trap() -> None:
    """Once every photon is lost, random clicks look perfectly gentle."""
    noise = equal_loss(0.05, dark_count_probability=1e-4)

    trap = find_best_beam_splitters(noise=noise, minimum_likelihood_ratio=0.0)
    honest = find_best_beam_splitters(noise=noise, minimum_likelihood_ratio=10.0)

    assert trap.assessment.efficiency > 0.99
    assert trap.assessment.likelihood_ratio == pytest.approx(1.0, abs=1e-3)
    assert honest.beam_splitters < 40
    assert honest.assessment.efficiency < 0.85


def test_search_reports_its_limit_and_impossible_demands() -> None:
    ideal = find_best_beam_splitters(maximum=50, minimum_likelihood_ratio=10.0)

    assert ideal.beam_splitters == 50 and ideal.at_search_limit
    assert (
        find_best_beam_splitters(
            noise=NoiseModel(dephasing=0.5), minimum_likelihood_ratio=1e6
        )
        is None
    )


def test_dephasing_alone_freezes_the_photon_like_an_object() -> None:
    """The interferometer watches itself: false alarms N*gamma/4, then all."""
    noise = NoiseModel(dephasing=1e-4)
    for count in (10, 50, 200):
        found = assess_zeno(count, noise=noise)
        assert found.false_positive_probability == pytest.approx(
            count * 1e-4 / 4, rel=0.02
        )

    frozen = assess_zeno(20_000, noise=NoiseModel(dephasing=0.05))
    assert frozen.false_positive_probability > 0.98
    assert frozen.likelihood_ratio == pytest.approx(1.0, abs=0.02)


def test_phase_error_false_alarms_grow_quadratically() -> None:
    for count in (20, 50, 200):
        leak = assess_zeno(count, 1e-4).false_positive_probability
        assert leak == pytest.approx((count * 1e-4 / np.pi) ** 2, rel=0.01)


def test_equal_loss_alone_never_causes_false_alarms() -> None:
    found = assess_zeno(40, noise=equal_loss(0.05))

    assert found.false_positive_probability == 0.0
    assert found.likelihood_ratio == float("inf")


def test_many_passes_find_even_a_faint_object_gently() -> None:
    """Phase 3 limited a 10% absorber to about 2.5% in a single pass."""
    single = assess_noisy_measurement(0.99, 0.01, object_absorption=0.1)
    scan = scan_beam_splitters([2, 100, 1_000, 10_000], object_absorption=0.1)

    assert single.efficiency < 0.03
    assert np.all(np.diff(scan.efficiency) > 0)
    assert scan.efficiency[-1] > 0.99


def test_history_ends_at_the_simulated_output() -> None:
    noise = equal_loss(0.02, dephasing=0.05)
    for absorption in (0.0, 1.0):
        history = trace_zeno(15, object_absorption=absorption, noise=noise)
        output = np.diag(
            simulate_zeno(15, object_absorption=absorption, noise=noise).output
        ).real

        assert history.upper.shape == (16,)
        assert (history.upper[0], history.lower[0]) == (1.0, 0.0)
        assert history.upper[-1] == pytest.approx(output[0])
        assert history.gone[-1] == pytest.approx(output[2] + output[3])


def test_samples_agree_with_theory_and_reproduce() -> None:
    noise = equal_loss(0.02, dephasing=0.01, detector_efficiency=0.7)
    first = run_zeno_trials(100_000, 20, noise=noise, seed=3)
    second = run_zeno_trials(100_000, 20, noise=noise, rng=np.random.default_rng(3))

    assert first.counts == second.counts
    for label in NOISY_OUTCOME_LABELS:
        assert first.absolute_errors[label] <= 5 * first.standard_errors[label]


@pytest.mark.parametrize("count", [1, 0, -3, 2.5, True, "4"])
def test_invalid_numbers_of_beam_splitters_are_rejected(count: object) -> None:
    with pytest.raises((TypeError, ValueError), match="beam_splitters"):
        simulate_zeno(count)  # type: ignore[arg-type]


def test_invalid_scans_and_estimates_are_rejected() -> None:
    with pytest.raises(ValueError, match="whole numbers"):
        scan_beam_splitters([2.5])
    with pytest.raises(ValueError, match="loss"):
        estimate_best_beam_splitters(1.5)
    assert estimate_best_beam_splitters(0.0) == float("inf")
    assert estimate_best_efficiency(0.0) == 1.0
