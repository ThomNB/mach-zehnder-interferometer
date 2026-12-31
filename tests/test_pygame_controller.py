"""Controller contracts for engine delegation and deterministic animation."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from quantum_counterfactuality.experiments.mach_zehnder import (
    simulate_mach_zehnder,
)
from quantum_counterfactuality import visualization
from quantum_counterfactuality.visualization import pygame_controller
from quantum_counterfactuality.visualization.pygame_controller import (
    TOTAL_ANIMATION_DURATION,
    advance_animation,
    commit_photon_count,
    create_initial_state,
    current_state_label,
    current_state_vector,
    path_packet_presentation,
    reset_statistics,
    run_batch_experiment,
    start_single_photon,
    update_parameters,
)
from quantum_counterfactuality.visualization.pygame_models import (
    MAX_PHOTON_COUNT,
    AnimationStage,
    PhotonAnimation,
    VisualizationParameters,
)


def _at_stage(state, stage: AnimationStage, detector: str = "D0"):
    return replace(
        state,
        animation=PhotonAnimation(
            stage=stage,
            elapsed_seconds=0.0,
            detected_at=detector if stage is not AnimationStage.IDLE else None,
        ),
    )


def test_visualization_package_exports_stable_controller_entry_points() -> None:
    assert visualization.create_initial_state is create_initial_state
    assert visualization.start_single_photon is start_single_photon
    assert visualization.run_batch_experiment is run_batch_experiment


def test_initial_state_matches_existing_engine_and_idle_output() -> None:
    parameters = VisualizationParameters(0.2, 0.8, np.pi / 3, 500)

    state = create_initial_state(parameters)
    expected = simulate_mach_zehnder(0.2, 0.8, np.pi / 3)

    np.testing.assert_array_equal(state.experiment.output_state, expected.output_state)
    assert state.experiment.detector_probabilities == expected.detector_probabilities
    np.testing.assert_array_equal(current_state_vector(state), expected.output_state)
    assert current_state_label(state) == "Output state (idle)"


def test_current_state_vector_is_a_defensive_read_only_copy() -> None:
    state = create_initial_state()

    returned = current_state_vector(state)

    assert not returned.flags.writeable
    assert not np.shares_memory(returned, state.experiment.output_state)
    with pytest.raises(ValueError):
        returned[0] = 0.0


@pytest.mark.parametrize(
    ("stage", "field_name", "label"),
    [
        (AnimationStage.IDLE, "output_state", "Output state (idle)"),
        (AnimationStage.SOURCE_TO_BS1, "input_state", "Input state |u>"),
        (
            AnimationStage.DUAL_PATH_TO_MIRRORS,
            "after_first_beam_splitter",
            "After BS1",
        ),
        (
            AnimationStage.DUAL_PATH_TO_PHASE,
            "after_first_beam_splitter",
            "After BS1",
        ),
        (
            AnimationStage.DUAL_PATH_TO_OBJECT,
            "after_phase_shifter",
            "After phase shifter",
        ),
        (
            AnimationStage.DUAL_PATH_TO_BS2,
            "after_phase_shifter",
            "After phase shifter",
        ),
        (
            AnimationStage.BS2_TO_DETECTOR,
            "output_state",
            "Output state after BS2",
        ),
    ],
)
def test_each_animation_stage_exposes_engine_state_and_clear_label(
    stage: AnimationStage,
    field_name: str,
    label: str,
) -> None:
    state = _at_stage(create_initial_state(), stage)

    np.testing.assert_array_equal(
        current_state_vector(state),
        getattr(state.experiment, field_name),
    )
    assert current_state_label(state) == label


@pytest.mark.parametrize(
    ("reflectivity", "upper_alpha", "lower_alpha"),
    [(0.0, 0, 255), (1.0, 255, 0), (0.5, 180, 180)],
)
def test_path_packet_alpha_qualitatively_tracks_engine_amplitudes(
    reflectivity: float,
    upper_alpha: int,
    lower_alpha: int,
) -> None:
    state = create_initial_state(
        VisualizationParameters(first_reflectivity=reflectivity)
    )
    state = _at_stage(state, AnimationStage.DUAL_PATH_TO_MIRRORS)

    packets = path_packet_presentation(state)

    assert (packets.upper_alpha, packets.lower_alpha) == (
        upper_alpha,
        lower_alpha,
    )


def test_no_photon_state_is_shown_after_a_detector_click() -> None:
    state = _at_stage(create_initial_state(), AnimationStage.DETECTOR_CLICK)

    assert current_state_vector(state) is None
    assert current_state_label(state) == "Detector click: D0"


def test_both_output_ports_stay_visible_until_the_click() -> None:
    """Drawing only the sampled port would suggest it was chosen at BS2."""
    state = create_initial_state(VisualizationParameters(phase=np.pi / 2))
    packets = path_packet_presentation(
        _at_stage(state, AnimationStage.BS2_TO_DETECTOR, "D0")
    )

    assert packets.upper_alpha == packets.lower_alpha > 0


def test_packets_are_hidden_outside_unmeasured_dual_path_stages() -> None:
    state = create_initial_state()

    assert path_packet_presentation(state).upper_alpha == 0
    assert path_packet_presentation(state).lower_alpha == 0


def test_physics_parameter_change_refreshes_idle_output_and_clears_runs() -> None:
    state = create_initial_state()
    state = run_batch_experiment(state, rng=np.random.default_rng(4))
    state = replace(state, last_click="D1")
    changed = VisualizationParameters(0.4, 0.7, np.pi / 2, 250)

    updated = update_parameters(state, changed)

    expected = simulate_mach_zehnder(0.4, 0.7, np.pi / 2)
    np.testing.assert_array_equal(current_state_vector(updated), expected.output_state)
    assert updated.animation.stage is AnimationStage.IDLE
    assert updated.batch_result is None
    assert updated.last_click is None
    assert updated.ui.photon_count_buffer == "250"


@pytest.mark.parametrize("valid_count", [1, MAX_PHOTON_COUNT])
def test_commit_photon_count_accepts_inclusive_limits(valid_count: int) -> None:
    state = create_initial_state()

    updated = commit_photon_count(state, str(valid_count))

    assert updated.parameters.photon_count == valid_count
    assert updated.ui.photon_count_buffer == str(valid_count)


def test_committing_unchanged_count_preserves_results_and_last_click() -> None:
    state = run_batch_experiment(
        create_initial_state(),
        rng=np.random.default_rng(10),
    )
    state = replace(
        state,
        last_click="D1",
        ui=replace(
            state.ui,
            photon_count_buffer="01000",
            photon_count_focused=True,
        ),
    )
    batch_result = state.batch_result
    experiment = state.experiment

    committed = commit_photon_count(state, "01000")

    assert committed.batch_result is batch_result
    assert committed.last_click == "D1"
    assert committed.experiment is experiment
    assert committed.ui.photon_count_buffer == "1000"
    assert not committed.ui.photon_count_focused


@pytest.mark.parametrize("invalid_buffer", ["", "0", "1000001", "12.5", "abc"])
def test_invalid_photon_count_preserves_previous_value_without_engine_call(
    invalid_buffer: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = create_initial_state(VisualizationParameters(photon_count=321))
    calls = 0

    def fail_if_called(*_: object, **__: object) -> None:
        nonlocal calls
        calls += 1
        raise AssertionError("invalid input must not call an engine")

    monkeypatch.setattr(pygame_controller, "simulate_mach_zehnder", fail_if_called)
    monkeypatch.setattr(pygame_controller, "run_trials", fail_if_called)

    updated = commit_photon_count(state, invalid_buffer)

    assert calls == 0
    assert updated.parameters.photon_count == 321
    assert updated.ui.photon_count_buffer == "321"
    assert "1..1,000,000" in updated.status


def test_batch_result_is_created_only_by_run_batch() -> None:
    state = create_initial_state(VisualizationParameters(photon_count=2_000))
    sampled = start_single_photon(state, rng=np.random.default_rng(12))

    assert sampled.batch_result is None

    batched = run_batch_experiment(sampled, rng=np.random.default_rng(12))

    assert batched.batch_result is not None
    assert batched.batch_result.n_trials == 2_000
    assert (
        batched.batch_result.theoretical_probabilities
        == batched.experiment.detector_probabilities
    )


def test_reset_statistics_does_not_change_physics_or_parameters() -> None:
    state = run_batch_experiment(
        create_initial_state(VisualizationParameters(0.3, 0.7, 0.4, 50)),
        rng=np.random.default_rng(3),
    )
    experiment = state.experiment

    reset = reset_statistics(state)

    assert reset.batch_result is None
    assert reset.experiment is experiment
    assert reset.parameters == state.parameters


def test_start_samples_once_and_advance_never_resamples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def fake_trial(**_: object) -> str:
        nonlocal calls
        calls += 1
        return "D0"

    monkeypatch.setattr(pygame_controller, "run_single_trial", fake_trial)
    started = start_single_photon(
        create_initial_state(),
        rng=np.random.default_rng(1),
    )

    assert calls == 1
    assert started.animation.detected_at == "D0"
    assert started.last_click is None

    advanced = advance_animation(started, TOTAL_ANIMATION_DURATION + 0.1)

    assert calls == 1
    assert advanced.last_click == "D0"
    assert advanced.animation.stage is AnimationStage.IDLE
    assert advanced.batch_result is None


def test_delta_partition_does_not_change_detector_outcome() -> None:
    initial = create_initial_state(
        VisualizationParameters(0.5, 0.5, np.pi / 3, 100)
    )
    one_step = start_single_photon(initial, rng=np.random.default_rng(52))
    many_steps = start_single_photon(initial, rng=np.random.default_rng(52))
    duration = TOTAL_ANIMATION_DURATION + 0.1

    one_step = advance_animation(one_step, duration)
    for _ in range(600):
        many_steps = advance_animation(many_steps, duration / 600)

    assert one_step.last_click == many_steps.last_click
    assert one_step.animation.stage is many_steps.animation.stage is AnimationStage.IDLE


@pytest.mark.parametrize("bad_delta", [-0.1, np.nan, np.inf, -np.inf])
def test_advance_animation_rejects_negative_or_nonfinite_delta(
    bad_delta: float,
) -> None:
    state = start_single_photon(
        create_initial_state(),
        rng=np.random.default_rng(2),
    )

    with pytest.raises(ValueError, match="finite and non-negative"):
        advance_animation(state, bad_delta)
