"""Interactive shell tests running with SDL's dummy video driver."""

from __future__ import annotations

from dataclasses import replace
import importlib
import math

import numpy as np
import pygame
import pytest

from quantum_counterfactuality.visualization import pygame_app
from quantum_counterfactuality.visualization.pygame_app import (
    handle_count_key,
    run_pygame_app,
    update_slider_from_pointer,
)
from quantum_counterfactuality.visualization.pygame_controller import (
    create_initial_state,
    run_batch_experiment,
    start_single_photon,
)
from quantum_counterfactuality.visualization.pygame_models import (
    PygameUIState,
)
from quantum_counterfactuality.visualization.pygame_renderer import (
    ANIMATE_BUTTON_RECT,
    DARK_PORT_BUTTON_RECT,
    OBJECT_BUTTON_RECT,
    PHASE_PRESETS,
    PHASE_SLIDER_RECT,
    R1_SLIDER_RECT,
    RESET_BUTTON_RECT,
    RUN_BUTTON_RECT,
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
    assert phased.parameters.phase == math.tau
    assert phased.experiment.phase == math.tau


def test_phase_slider_reaches_exact_quarter_turns() -> None:
    """Rounding pi to 3.14 used to leave a false dark-port leak."""
    state = create_initial_state()
    reached = {
        update_slider_from_pointer(state, "phase", x).parameters.phase
        for x in range(PHASE_SLIDER_RECT.left, PHASE_SLIDER_RECT.right + 1)
    }

    assert {k * math.pi / 2.0 for k in range(5)} <= reached
    end = update_slider_from_pointer(state, "phase", PHASE_SLIDER_RECT.right)
    assert end.experiment.detector_probabilities["D0"] == 0.0


def test_header_buttons_drive_object_lock_and_phase_presets() -> None:
    rng = np.random.default_rng(1)
    state = create_initial_state()

    state = pygame_app._handle_pointer_down(state, OBJECT_BUTTON_RECT.center, rng)
    assert state.parameters.object_present
    state = pygame_app._handle_pointer_down(state, DARK_PORT_BUTTON_RECT.center, rng)
    assert state.ui.dark_port_locked
    for _, phase, rect in PHASE_PRESETS:
        state = pygame_app._handle_pointer_down(state, rect.center, rng)
        assert state.parameters.phase == phase
    assert not state.ui.dark_port_locked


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


@pytest.mark.parametrize(
    ("button_center", "engine_name"),
    [
        (ANIMATE_BUTTON_RECT.center, "start_single_photon"),
        (RUN_BUTTON_RECT.center, "run_batch_experiment"),
    ],
)
def test_invalid_focused_count_blocks_engine_button_action(
    button_center: tuple[int, int],
    engine_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = create_initial_state()
    focused = replace(
        state,
        ui=PygameUIState(
            photon_count_buffer="1000001",
            photon_count_focused=True,
        ),
    )
    calls = 0

    def forbidden_engine(*_: object, **__: object):
        nonlocal calls
        calls += 1
        raise AssertionError("invalid count must block the requested engine action")

    monkeypatch.setattr(pygame_app, engine_name, forbidden_engine)

    updated = pygame_app._handle_pointer_down(
        focused,
        button_center,
        np.random.default_rng(9),
    )

    assert calls == 0
    assert updated.parameters.photon_count == 1_000
    assert "1..1,000,000" in updated.status


def test_reset_button_is_disabled_during_animation() -> None:
    state = run_batch_experiment(
        create_initial_state(),
        rng=np.random.default_rng(5),
    )
    batch_result = state.batch_result
    state = start_single_photon(state, rng=np.random.default_rng(6))

    updated = pygame_app._handle_pointer_down(
        state,
        RESET_BUTTON_RECT.center,
        np.random.default_rng(7),
    )

    assert updated.batch_result is batch_result
    assert "disabled" in updated.status.lower()
