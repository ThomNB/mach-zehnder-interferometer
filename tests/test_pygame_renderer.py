"""SDL-dummy rendering tests for the Phase 1.5 laboratory."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pygame
import pytest

from quantum_counterfactuality.visualization import pygame_renderer
from quantum_counterfactuality.visualization.pygame_controller import (
    STAGE_DURATIONS,
    create_initial_state,
    path_packet_presentation,
    run_batch_experiment,
)
from quantum_counterfactuality.visualization.pygame_models import (
    AnimationStage,
    PhotonAnimation,
    VisualizationParameters,
)
from quantum_counterfactuality.visualization.pygame_renderer import (
    ANIMATE_BUTTON_RECT,
    PHOTON_INPUT_RECT,
    R1_SLIDER_RECT,
    R2_SLIDER_RECT,
    RUN_BUTTON_RECT,
    WINDOW_SIZE,
    create_fonts,
    render_frame,
    slider_value_from_x,
)


def _state_for_stage(stage: AnimationStage):
    state = create_initial_state(
        VisualizationParameters(0.2, 0.8, np.pi / 3, 100)
    )
    elapsed = 0.0 if stage is AnimationStage.IDLE else STAGE_DURATIONS[stage] / 2.0
    animation = PhotonAnimation(
        stage=stage,
        elapsed_seconds=elapsed,
        detected_at=None if stage is AnimationStage.IDLE else "D0",
    )
    staged = replace(state, animation=animation)
    return replace(staged, path_packets=path_packet_presentation(staged))


@pytest.mark.parametrize("stage", list(AnimationStage))
def test_renderer_draws_every_stage_without_mutating_engine_result(
    stage: AnimationStage,
) -> None:
    pygame.init()
    surface = pygame.Surface(WINDOW_SIZE)
    fonts = create_fonts()
    state = _state_for_stage(stage)
    before_output = state.experiment.output_state.copy()
    before_probabilities = dict(state.experiment.detector_probabilities)

    render_frame(surface, state, fonts)

    np.testing.assert_array_equal(state.experiment.output_state, before_output)
    assert dict(state.experiment.detector_probabilities) == before_probabilities
    assert pygame.surfarray.array3d(surface).sum() > 0


@pytest.mark.parametrize(
    ("x_offset", "expected"),
    [(-100, 0.0), (0, 0.0), (50, 0.5), (100, 1.0), (500, 1.0)],
)
def test_slider_value_clamps_to_requested_range(
    x_offset: int,
    expected: float,
) -> None:
    rect = pygame.Rect(100, 20, 100, 10)

    value = slider_value_from_x(100 + x_offset, rect, 0.0, 1.0)

    assert value == pytest.approx(expected)


def test_named_controls_fit_inside_window() -> None:
    window = pygame.Rect((0, 0), WINDOW_SIZE)

    for rect in (
        R1_SLIDER_RECT,
        R2_SLIDER_RECT,
        PHOTON_INPUT_RECT,
        ANIMATE_BUTTON_RECT,
        RUN_BUTTON_RECT,
    ):
        assert window.contains(rect)


def test_header_controls_leave_clear_space_below_title() -> None:
    assert R1_SLIDER_RECT.top - 25 >= 48
    assert R2_SLIDER_RECT.top - 25 >= 48


def test_mirror_label_does_not_overlap_packet_opacity_note() -> None:
    pygame.init()
    fonts = create_fonts()

    assert (
        pygame_renderer.M2_LABEL_POSITION[1] + fonts.small.get_height() + 8
        <= pygame_renderer.DISCLAIMER_POSITION[1]
    )


@pytest.mark.parametrize(
    ("reflectivity", "expected_alphas"),
    [(0.0, (0, 255)), (1.0, (255, 0))],
)
def test_renderer_accepts_hidden_zero_amplitude_path(
    reflectivity: float,
    expected_alphas: tuple[int, int],
) -> None:
    pygame.init()
    surface = pygame.Surface(WINDOW_SIZE)
    state = create_initial_state(
        VisualizationParameters(first_reflectivity=reflectivity)
    )
    staged = replace(
        state,
        animation=PhotonAnimation(
            AnimationStage.DUAL_PATH_TO_MIRRORS,
            STAGE_DURATIONS[AnimationStage.DUAL_PATH_TO_MIRRORS] / 2.0,
            "D1",
        ),
    )
    packets = path_packet_presentation(staged)
    staged = replace(staged, path_packets=packets)

    assert (packets.upper_alpha, packets.lower_alpha) == expected_alphas
    render_frame(surface, staged, create_fonts())


def test_renderer_marks_reset_disabled_during_animation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pygame.init()
    surface = pygame.Surface(WINDOW_SIZE)
    state = _state_for_stage(AnimationStage.SOURCE_TO_BS1)
    reset_enabled: list[bool] = []
    original = pygame_renderer._draw_button

    def capture_button(*args: object, **kwargs: object) -> None:
        if len(args) >= 4 and args[3] == "Reset":
            reset_enabled.append(bool(kwargs["enabled"]))
        original(*args, **kwargs)

    monkeypatch.setattr(pygame_renderer, "_draw_button", capture_button)

    render_frame(surface, state, create_fonts())

    assert reset_enabled == [False]


def test_batch_table_draws_absolute_error_column(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pygame.init()
    surface = pygame.Surface(WINDOW_SIZE)
    state = create_initial_state(
        VisualizationParameters(0.5, 0.5, np.pi / 3, 137)
    )
    state = run_batch_experiment(state, rng=np.random.default_rng(18))
    drawn_text: list[str] = []
    original = pygame_renderer._text

    def capture_text(*args: object, **kwargs: object) -> None:
        drawn_text.append(str(args[2]))
        original(*args, **kwargs)

    monkeypatch.setattr(pygame_renderer, "_text", capture_text)

    render_frame(surface, state, create_fonts())

    assert "Absolute error" in drawn_text
    assert state.batch_result is not None
    for detector in ("D0", "D1"):
        assert f"{state.batch_result.absolute_errors[detector]:.4f}" in drawn_text
