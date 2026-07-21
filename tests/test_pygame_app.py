"""Interactive shell tests running with SDL's dummy video driver."""

from __future__ import annotations

from dataclasses import replace
import importlib

import numpy as np
import pygame

from quantum_counterfactuality.visualization.pygame_app import (
    handle_count_key,
    run_pygame_app,
    update_slider_from_pointer,
)
from quantum_counterfactuality.visualization.pygame_controller import (
    create_initial_state,
    start_single_photon,
)
from quantum_counterfactuality.visualization.pygame_models import (
    PygameUIState,
)
from quantum_counterfactuality.visualization.pygame_renderer import (
    PHASE_SLIDER_RECT,
    R1_SLIDER_RECT,
)


def test_console_main_is_importable() -> None:
    module = importlib.import_module(
        "quantum_counterfactuality.visualization.pygame_app"
    )

    assert callable(module.main)


def test_app_runs_two_dummy_frames() -> None:
    assert run_pygame_app(max_frames=2, rng=np.random.default_rng(1)) == 0


def test_slider_pointer_updates_parameter_in_hundredth_steps() -> None:
    state = create_initial_state()

    updated = update_slider_from_pointer(
        state,
        "R1",
        R1_SLIDER_RECT.left + round(R1_SLIDER_RECT.width * 0.237),
    )
    phased = update_slider_from_pointer(
        updated,
        "phase",
        PHASE_SLIDER_RECT.right,
    )

    assert updated.parameters.first_reflectivity == 0.24
    assert phased.parameters.phase == 6.28
    assert phased.experiment.phase == 6.28


def test_slider_control_is_disabled_during_animation() -> None:
    state = start_single_photon(
        create_initial_state(),
        rng=np.random.default_rng(7),
    )

    updated = update_slider_from_pointer(
        state,
        "R1",
        R1_SLIDER_RECT.left,
    )

    assert updated.parameters == state.parameters
    assert updated.experiment is state.experiment
    assert "disabled" in updated.status.lower()


def test_count_key_handler_supports_digits_backspace_and_enter() -> None:
    state = create_initial_state()
    focused = replace(
        state,
        ui=PygameUIState(photon_count_buffer="", photon_count_focused=True),
    )

    typed = handle_count_key(focused, pygame.K_7, "7")
    erased = handle_count_key(typed, pygame.K_BACKSPACE, "")
    retyped = handle_count_key(erased, pygame.K_4, "4")
    committed = handle_count_key(retyped, pygame.K_RETURN, "\r")

    assert typed.ui.photon_count_buffer == "7"
    assert erased.ui.photon_count_buffer == ""
    assert committed.parameters.photon_count == 4
    assert committed.ui.photon_count_buffer == "4"
    assert not committed.ui.photon_count_focused


def test_count_key_handler_rejects_over_limit_and_keeps_previous_value() -> None:
    state = create_initial_state()
    focused = replace(
        state,
        ui=PygameUIState(
            photon_count_buffer="1000001",
            photon_count_focused=True,
        ),
    )

    committed = handle_count_key(focused, pygame.K_RETURN, "\r")

    assert committed.parameters.photon_count == 1_000
    assert committed.ui.photon_count_buffer == "1000"
    assert "1..1,000,000" in committed.status


def test_count_key_handler_ignores_non_ascii_digits() -> None:
    state = create_initial_state()
    focused = replace(
        state,
        ui=PygameUIState(photon_count_buffer="12", photon_count_focused=True),
    )

    unchanged = handle_count_key(focused, pygame.K_a, "a")

    assert unchanged is focused
