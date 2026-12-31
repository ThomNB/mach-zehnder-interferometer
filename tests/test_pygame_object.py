"""Phase 2 behavior of the Pygame laboratory with an object in the lower arm."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pygame
import pytest

from quantum_counterfactuality.experiments.elitzur_vaidman import (
    simulate_elitzur_vaidman,
)
from quantum_counterfactuality.visualization import pygame_controller
from quantum_counterfactuality.visualization.pygame_controller import (
    TOTAL_ANIMATION_DURATION,
    advance_animation,
    create_initial_state,
    current_state_label,
    current_state_vector,
    move_slider,
    outcome_verdict,
    run_batch_experiment,
    start_single_photon,
    toggle_dark_port_lock,
    toggle_object,
)
from quantum_counterfactuality.visualization.pygame_models import (
    ABSORBED_STAGE_ORDER,
    ANIMATION_STAGE_ORDER,
    AnimationStage,
    PygameAppState,
    VisualizationParameters,
)
from quantum_counterfactuality.visualization.pygame_renderer import (
    BS2,
    OBJECT_POINT,
    PHASE_POINT,
    WINDOW_SIZE,
    create_fonts,
    packet_positions,
    render_frame,
)


def _started(monkeypatch: pytest.MonkeyPatch, outcome: str, **parameters: float):
    monkeypatch.setattr(
        pygame_controller, "run_ev_single_trial", lambda **_: outcome
    )
    state = create_initial_state(
        VisualizationParameters(object_present=True, **parameters)
    )
    return start_single_photon(state, rng=np.random.default_rng(1))


def _visited(state: PygameAppState) -> list[PygameAppState]:
    """One snapshot per stage, taken just after entering it."""
    seen = [state]
    while state.animation.stage is not AnimationStage.IDLE:
        remaining = (
            pygame_controller.STAGE_DURATIONS[state.animation.stage]
            - state.animation.elapsed_seconds
        )
        state = advance_animation(state, remaining)
        seen.append(state)
    return seen


def test_toggle_swaps_engines_and_discards_old_statistics() -> None:
    empty = run_batch_experiment(create_initial_state(), rng=np.random.default_rng(1))

    placed = toggle_object(empty)
    removed = toggle_object(placed)

    expected = simulate_elitzur_vaidman()
    assert empty.object_experiment is None
    assert placed.object_experiment.outcome_probabilities == expected.outcome_probabilities
    assert placed.batch_result is None
    assert placed.assessment.efficiency == pytest.approx(1.0 / 3.0)
    assert removed.object_experiment is None and removed.assessment is None


def test_batch_with_object_reports_three_outcomes() -> None:
    state = toggle_object(create_initial_state())

    result = run_batch_experiment(state, rng=np.random.default_rng(2)).batch_result

    assert set(result.counts) == {"D0", "D1", "ABSORBED"}
    assert sum(result.counts.values()) == 1_000


def test_absorbed_photon_never_reaches_the_second_beam_splitter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _visited(_started(monkeypatch, "ABSORBED"))

    assert tuple(item.animation.stage for item in seen[:-1]) == ABSORBED_STAGE_ORDER
    assert current_state_vector(seen[-2]) is None
    assert seen[-1].last_click == "ABSORBED"
    assert outcome_verdict(seen[-1]) == "Object found, photon absorbed"


def test_surviving_photon_is_shown_in_its_conditional_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _visited(_started(monkeypatch, "D0", first_reflectivity=0.3))
    by_stage = {item.animation.stage: item for item in seen[:-1]}

    assert tuple(by_stage) == ANIMATION_STAGE_ORDER
    past_object = by_stage[AnimationStage.DUAL_PATH_TO_BS2]
    np.testing.assert_allclose(current_state_vector(past_object), [1.0, 0.0])
    assert current_state_label(past_object) == "Not absorbed: state is now |u>"
    assert past_object.path_packets.lower_alpha == 0


@pytest.mark.parametrize("outcome", ["D0", "D1", "ABSORBED"])
def test_nothing_reveals_the_outcome_before_it_happens(
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    for item in _visited(_started(monkeypatch, outcome))[:4]:
        assert item.last_click is None
        assert outcome_verdict(item) == ""
        assert outcome not in item.status and "bsorb" not in item.status


def test_verdict_claims_proof_only_with_a_dark_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    duration = TOTAL_ANIMATION_DURATION + 0.1
    calibrated = advance_animation(_started(monkeypatch, "D0"), duration)
    leaking = advance_animation(_started(monkeypatch, "D0", phase=0.01), duration)

    assert outcome_verdict(calibrated) == "Object found without absorption"
    assert "Not proof" in outcome_verdict(leaking)


def test_dark_port_lock_calibrates_every_slider_position() -> None:
    state = toggle_dark_port_lock(move_slider(create_initial_state(), "phase", 1.0))
    assert state.parameters.phase == 0.0

    for step in range(101):
        for slider in ("R1", "R2"):
            state = move_slider(state, slider, step / 100)
            assert state.experiment.detector_probabilities["D0"] == 0.0
    assert state.ui.dark_port_locked


def test_only_a_nonzero_phase_releases_the_dark_port_lock() -> None:
    locked = toggle_dark_port_lock(create_initial_state())

    assert move_slider(locked, "phase", 0.0).ui.dark_port_locked
    released = move_slider(locked, "phase", 0.5)
    assert not released.ui.dark_port_locked
    assert "released" in released.status


def test_displayed_state_changes_exactly_where_the_packet_is() -> None:
    """The phase plate and object must be reached at their stage boundaries."""
    assert packet_positions(AnimationStage.DUAL_PATH_TO_PHASE, 1.0)[1] == PHASE_POINT
    assert packet_positions(AnimationStage.DUAL_PATH_TO_OBJECT, 0.0)[1] == PHASE_POINT
    assert packet_positions(AnimationStage.DUAL_PATH_TO_OBJECT, 1.0)[1] == OBJECT_POINT
    assert packet_positions(AnimationStage.DUAL_PATH_TO_BS2, 0.0)[1] == OBJECT_POINT
    assert packet_positions(AnimationStage.DUAL_PATH_TO_BS2, 1.0) == (BS2, BS2)


@pytest.mark.parametrize("first_reflectivity", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("outcome", ["D1", "ABSORBED"])
def test_renderer_draws_every_object_stage(
    monkeypatch: pytest.MonkeyPatch,
    first_reflectivity: float,
    outcome: str,
) -> None:
    pygame.init()
    surface, fonts = pygame.Surface(WINDOW_SIZE), create_fonts()
    state = run_batch_experiment(
        _started(
            monkeypatch,
            outcome,
            first_reflectivity=first_reflectivity,
            second_reflectivity=1.0 - first_reflectivity,
        ),
        rng=np.random.default_rng(1),
    )
    state = start_single_photon(state, rng=np.random.default_rng(1))

    for item in _visited(state):
        render_frame(surface, replace(item), fonts)
