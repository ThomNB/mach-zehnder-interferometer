"""Physics acceptance tests for the ideal Elitzur-Vaidman experiment."""

from __future__ import annotations

import numpy as np
import pytest

from quantum_counterfactuality.experiments.elitzur_vaidman import (
    OUTCOME_LABELS,
    simulate_elitzur_vaidman,
)
from quantum_counterfactuality.experiments.mach_zehnder import simulate_mach_zehnder


def test_balanced_benchmark_is_quarter_quarter_half() -> None:
    result = simulate_elitzur_vaidman()

    assert dict(result.outcome_probabilities) == pytest.approx(
        {"D0": 0.25, "D1": 0.25, "ABSORBED": 0.5},
        abs=1e-15,
    )
    assert result.survival_probability == pytest.approx(0.5)


def test_random_settings_match_independent_closed_form() -> None:
    """P(D0)=R1*R2, P(D1)=R1*(1-R2), P(absorbed)=1-R1, whatever the phase."""
    rng = np.random.default_rng(2)
    for r1, r2, phase in zip(
        rng.random(2_000),
        rng.random(2_000),
        rng.uniform(-20.0, 20.0, 2_000),
        strict=True,
    ):
        found = simulate_elitzur_vaidman(r1, r2, phase).outcome_probabilities
        assert tuple(found) == OUTCOME_LABELS
        assert [found[label] for label in OUTCOME_LABELS] == pytest.approx(
            [r1 * r2, r1 * (1.0 - r2), 1.0 - r1],
            abs=1e-14,
        )
        assert sum(found.values()) == pytest.approx(1.0, abs=1e-15)


def test_absorber_destroys_the_phase_dependence_seen_without_it() -> None:
    phases = np.linspace(0.0, 2.0 * np.pi, 13)
    blocked = [
        simulate_elitzur_vaidman(phase=phase).outcome_probabilities["D0"]
        for phase in phases
    ]
    empty = [
        simulate_mach_zehnder(phase=phase).detector_probabilities["D0"]
        for phase in phases
    ]

    np.testing.assert_allclose(blocked, 0.25, atol=1e-15)
    assert np.ptp(empty) == pytest.approx(1.0)


def test_states_match_phase_one_up_to_the_absorber() -> None:
    blocked = simulate_elitzur_vaidman(0.3, 0.6, 1.1)
    empty = simulate_mach_zehnder(0.3, 0.6, 1.1)

    np.testing.assert_array_equal(
        blocked.after_first_beam_splitter,
        empty.after_first_beam_splitter,
    )
    np.testing.assert_array_equal(
        blocked.after_phase_shifter,
        empty.after_phase_shifter,
    )


def test_conditional_and_unconditional_probabilities_differ_by_survival() -> None:
    """Guards against the 150 % bug: normalizing and forgetting the weight."""
    result = simulate_elitzur_vaidman(0.3, 0.6)

    assert result.conditional_output_state is not None
    conditional = np.abs(result.conditional_output_state) ** 2
    unconditional = np.abs(result.output_branch) ** 2
    assert conditional.sum() == pytest.approx(1.0)
    assert unconditional.sum() == pytest.approx(0.3)
    np.testing.assert_allclose(
        conditional * result.survival_probability,
        unconditional,
        atol=1e-15,
    )


def test_certain_absorption_yields_no_surviving_states() -> None:
    result = simulate_elitzur_vaidman(first_reflectivity=0.0)

    assert dict(result.outcome_probabilities) == {
        "D0": 0.0,
        "D1": 0.0,
        "ABSORBED": 1.0,
    }
    assert result.conditional_state is None
    assert result.conditional_output_state is None


def test_photon_that_never_enters_the_lower_arm_is_never_absorbed() -> None:
    result = simulate_elitzur_vaidman(first_reflectivity=1.0)

    assert result.outcome_probabilities["ABSORBED"] == 0.0
    assert result.survival_probability == 1.0


def test_result_contents_are_immutable() -> None:
    result = simulate_elitzur_vaidman()

    with pytest.raises(TypeError):
        result.outcome_probabilities["D0"] = 1.0  # type: ignore[index]
    with pytest.raises(ValueError):
        result.output_branch[0] = 1.0


@pytest.mark.parametrize(
    "arguments",
    [
        {"first_reflectivity": -0.1},
        {"second_reflectivity": 1.1},
        {"phase": np.nan},
        {"atol": 0.0},
    ],
)
def test_invalid_settings_are_rejected(arguments: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        simulate_elitzur_vaidman(**arguments)
