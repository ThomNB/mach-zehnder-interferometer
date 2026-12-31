"""Physics acceptance tests for the imperfect interferometer."""

from __future__ import annotations

import numpy as np
import pytest

from quantum_counterfactuality.core.channels import dephasing_from_phase_noise
from quantum_counterfactuality.experiments.elitzur_vaidman import (
    simulate_elitzur_vaidman,
)
from quantum_counterfactuality.experiments.mach_zehnder import simulate_mach_zehnder
from quantum_counterfactuality.experiments.noisy_interferometer import (
    NOISY_OUTCOME_LABELS,
    NoiseModel,
    simulate_noisy_interferometer,
)


def test_perfect_apparatus_reproduces_the_pure_state_engines() -> None:
    rng = np.random.default_rng(1)
    for r1, r2, phase in zip(
        rng.random(300), rng.random(300), rng.uniform(-9, 9, 300), strict=True
    ):
        blocked = simulate_noisy_interferometer(r1, r2, phase).outcome_probabilities
        empty = simulate_noisy_interferometer(
            r1, r2, phase, object_absorption=0.0
        ).outcome_probabilities
        ideal = simulate_elitzur_vaidman(r1, r2, phase).outcome_probabilities
        control = simulate_mach_zehnder(r1, r2, phase).detector_probabilities

        assert [blocked[key] for key in ideal] == pytest.approx(
            list(ideal.values()), abs=1e-14
        )
        assert [empty[key] for key in control] == pytest.approx(
            list(control.values()), abs=1e-14
        )
        assert blocked["BOTH"] == blocked["NONE"] == empty["ABSORBED"] == 0.0


def test_random_settings_match_independent_closed_form() -> None:
    rng = np.random.default_rng(2)
    for r1, r2, dephasing, upper, lower, eff, dark, absorb in rng.random((1_000, 8)):
        phase = rng.uniform(-9.0, 9.0)
        found = simulate_noisy_interferometer(
            r1,
            r2,
            phase,
            object_absorption=absorb,
            noise=NoiseModel(dephasing, upper, lower, eff, dark),
        )
        t1, t2, through = 1 - r1, 1 - r2, (1 - absorb) * (1 - lower)
        cross = (
            2
            * (1 - dephasing)
            * np.sqrt(r1 * r2 * t1 * t2 * (1 - upper) * through)
            * np.cos(phase)
        )
        at_d0 = r1 * r2 * (1 - upper) + t1 * t2 * through - cross
        at_d1 = r1 * t2 * (1 - upper) + t1 * r2 * through + cross
        lost = r1 * upper + t1 * (1 - absorb) * lower
        photon = [at_d0, at_d1, lost, t1 * absorb]
        quiet, missed = 1 - dark, (1 - eff) * (1 - dark)
        only_d0 = (
            at_d0 * (1 - missed) * quiet
            + at_d1 * dark * missed
            + lost * dark * quiet
        )
        silent = (at_d0 + at_d1) * missed * quiet + lost * quiet**2

        assert list(found.photon_probabilities.values()) == pytest.approx(
            photon, abs=1e-13
        )
        assert found.outcome_probabilities["D0"] == pytest.approx(only_d0, abs=1e-13)
        assert found.outcome_probabilities["NONE"] == pytest.approx(silent, abs=1e-13)
        assert sum(found.outcome_probabilities.values()) == pytest.approx(1.0)


def _trajectories(
    count: int,
    r1: float,
    r2: float,
    sigma: float,
    absorption: float,
    noise: NoiseModel,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Follow photons one by one with amplitudes and dice, no density matrix."""
    upper = np.full(count, np.sqrt(r1), dtype=complex)
    lower = 1j * np.sqrt(1 - r1) * np.exp(1j * rng.normal(0.0, sigma, count))
    fate = np.full(count, "flying", dtype="<U8")

    def jump(arm: np.ndarray, other: np.ndarray, probability: float, name: str):
        """Either remove the photon here or shrink and renormalize its state."""
        happens = rng.random(count) < probability * np.abs(arm) ** 2
        fate[(fate == "flying") & happens] = name
        arm = arm * np.sqrt(1 - probability)
        norm = np.sqrt(np.abs(arm) ** 2 + np.abs(other) ** 2)
        return arm / norm, other / norm

    lower, upper = jump(lower, upper, absorption, "ABSORBED")
    lower, upper = jump(lower, upper, noise.lower_loss, "LOST")
    upper, lower = jump(upper, lower, noise.upper_loss, "LOST")

    to_d0 = np.sqrt(r2) * upper + 1j * np.sqrt(1 - r2) * lower
    at_d0 = rng.random(count) < np.abs(to_d0) ** 2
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


@pytest.mark.parametrize("absorption", [0.0, 0.6, 1.0])
def test_photon_by_photon_simulation_agrees(absorption: float) -> None:
    """An independent unravelling: random phases, jumps, and noisy clicks."""
    count, sigma = 1_000_000, 0.8
    noise = NoiseModel(
        dephasing=dephasing_from_phase_noise(sigma),
        upper_loss=0.15,
        lower_loss=0.3,
        detector_efficiency=0.7,
        dark_count_probability=0.05,
    )

    theory = simulate_noisy_interferometer(
        0.6, 0.35, object_absorption=absorption, noise=noise
    ).outcome_probabilities
    observed = _trajectories(
        count, 0.6, 0.35, sigma, absorption, noise, np.random.default_rng(3)
    )

    for label in NOISY_OUTCOME_LABELS:
        error = np.sqrt(theory[label] * (1 - theory[label]) / count)
        assert abs(observed[label] - theory[label]) <= 5 * error


def test_visibility_is_one_minus_dephasing() -> None:
    noise = NoiseModel(dephasing=0.2)
    dark, bright = (
        simulate_noisy_interferometer(
            phase=phase, object_absorption=0.0, noise=noise
        ).outcome_probabilities["D0"]
        for phase in (0.0, np.pi)
    )

    assert (bright - dark) / (bright + dark) == pytest.approx(0.8)


def test_dephasing_cannot_change_anything_behind_a_perfect_absorber() -> None:
    clean = simulate_noisy_interferometer(0.4, 0.6)
    noisy = simulate_noisy_interferometer(0.4, 0.6, noise=NoiseModel(dephasing=0.5))

    assert dict(noisy.outcome_probabilities) == pytest.approx(
        dict(clean.outcome_probabilities)
    )


def test_loss_never_shields_the_object() -> None:
    lossy = simulate_noisy_interferometer(noise=NoiseModel(lower_loss=0.9))

    assert lossy.outcome_probabilities["ABSORBED"] == pytest.approx(0.5)


def test_efficient_bright_port_vetoes_dark_counts() -> None:
    """If D1 always sees its photon, a dark count at D0 can never stand alone."""
    noise = NoiseModel(dark_count_probability=0.01)

    empty = simulate_noisy_interferometer(object_absorption=0.0, noise=noise)

    assert empty.outcome_probabilities["D0"] == 0.0
    assert empty.outcome_probabilities["BOTH"] == pytest.approx(0.01)


@pytest.mark.parametrize(
    "arguments",
    [{"dephasing": -0.1}, {"upper_loss": 1.1}, {"detector_efficiency": np.nan}],
)
def test_invalid_noise_is_rejected(arguments: dict[str, float]) -> None:
    with pytest.raises(ValueError, match=next(iter(arguments))):
        NoiseModel(**arguments)


def test_result_contents_are_immutable() -> None:
    result = simulate_noisy_interferometer()

    with pytest.raises(ValueError):
        result.output[0, 0] = 1.0
    with pytest.raises(TypeError):
        result.outcome_probabilities["D0"] = 1.0  # type: ignore[index]
