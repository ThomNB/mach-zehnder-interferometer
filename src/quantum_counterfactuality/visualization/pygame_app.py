"""Interactive Pygame event loop for the quantum laboratory."""

from __future__ import annotations

import math
import sys
from dataclasses import replace

import numpy as np
import pygame

from quantum_counterfactuality.visualization.pygame_controller import (
    advance_animation,
    cancel_animation,
    commit_photon_count,
    create_initial_state,
    move_slider,
    photon_count_buffer_is_valid,
    reset_statistics,
    run_batch_experiment,
    start_single_photon,
    toggle_dark_port_lock,
    toggle_object,
)
from quantum_counterfactuality.visualization.pygame_models import (
    AnimationStage,
    PygameAppState,
    SliderName,
)
from quantum_counterfactuality.visualization.pygame_renderer import (
    ANIMATE_BUTTON_RECT,
    DARK_PORT_BUTTON_RECT,
    OBJECT_BUTTON_RECT,
    PHASE_PRESETS,
    PHASE_SLIDER_RECT,
    PHOTON_INPUT_RECT,
    R1_SLIDER_RECT,
    R2_SLIDER_RECT,
    RESET_BUTTON_RECT,
    RUN_BUTTON_RECT,
    WINDOW_SIZE,
    create_fonts,
    render_frame,
    slider_value_from_x,
)

_MAX_COUNT_BUFFER_LENGTH = 7
# One slider pixel spans about 0.029 rad, so special angles need help to be hit.
_PHASE_SNAP_RADIANS = 0.03


def update_slider_from_pointer(
    state: PygameAppState,
    slider: SliderName,
    x: int,
) -> PygameAppState:
    """Translate pointer position into a rounded controller parameter update."""
    if state.animation.stage is not AnimationStage.IDLE:
        return replace(state, status="Controls disabled while photon is in flight")

    if slider == "R1":
        value = round(slider_value_from_x(x, R1_SLIDER_RECT, 0.0, 1.0), 2)
    elif slider == "R2":
        value = round(slider_value_from_x(x, R2_SLIDER_RECT, 0.0, 1.0), 2)
    elif slider == "phase":
        value = _snap_phase(slider_value_from_x(x, PHASE_SLIDER_RECT, 0.0, math.tau))
    else:
        raise ValueError(f"Unknown slider: {slider}")
    return move_slider(state, slider, value)


def _snap_phase(phase: float) -> float:
    """Return an exact quarter turn when close to one, else hundredths."""
    quarter_turn = round(phase / (math.pi / 2.0)) * (math.pi / 2.0)
    if abs(phase - quarter_turn) <= _PHASE_SNAP_RADIANS:
        return quarter_turn
    return round(phase, 2)


def handle_count_key(
    state: PygameAppState,
    key: int,
    text: str,
) -> PygameAppState:
    """Apply one numeric-field key event without calling the batch engine."""
    if not state.ui.photon_count_focused:
        return state
    if key in {pygame.K_RETURN, pygame.K_KP_ENTER}:
        return commit_photon_count(state, state.ui.photon_count_buffer)
    if key == pygame.K_BACKSPACE:
        return replace(
            state,
            ui=replace(
                state.ui,
                photon_count_buffer=state.ui.photon_count_buffer[:-1],
            ),
        )
    if (
        len(text) == 1
        and text.isascii()
        and text.isdecimal()
        and len(state.ui.photon_count_buffer) < _MAX_COUNT_BUFFER_LENGTH
    ):
        return replace(
            state,
            ui=replace(
                state.ui,
                photon_count_buffer=state.ui.photon_count_buffer + text,
            ),
        )
    return state


def run_pygame_app(
    max_frames: int | None = None,
    rng: np.random.Generator | None = None,
) -> int:
    """Run the interactive lab, or a finite-frame SDL dummy smoke test."""
    if max_frames is not None and (
        isinstance(max_frames, bool)
        or not isinstance(max_frames, int)
        or max_frames < 0
    ):
        raise ValueError("max_frames must be a non-negative integer or None.")
    if rng is not None and not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator or None.")
    generator = np.random.default_rng() if rng is None else rng

    try:
        pygame.init()
        screen = pygame.display.set_mode(WINDOW_SIZE)
        pygame.display.set_caption("Quantum Counterfactuality Lab")
        fonts = create_fonts()
        clock = pygame.time.Clock()
    except pygame.error as error:
        print(f"Unable to initialize Pygame: {error}", file=sys.stderr)
        pygame.quit()
        return 1

    state = create_initial_state()
    running = True
    frames = 0
    try:
        while running and (max_frames is None or frames < max_frames):
            delta_seconds = clock.tick(60) / 1_000.0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        if state.animation.stage is AnimationStage.IDLE:
                            running = False
                        else:
                            state = cancel_animation(state)
                    else:
                        state = handle_count_key(state, event.key, event.unicode)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    state = _handle_pointer_down(state, event.pos, generator)
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    state = replace(
                        state,
                        ui=replace(state.ui, active_slider=None),
                    )
                elif event.type == pygame.MOUSEMOTION and state.ui.active_slider:
                    state = update_slider_from_pointer(
                        state,
                        state.ui.active_slider,
                        event.pos[0],
                    )

            state = advance_animation(state, delta_seconds)
            render_frame(screen, state, fonts)
            pygame.display.flip()
            frames += 1
    finally:
        pygame.quit()
    return 0


def _handle_pointer_down(
    state: PygameAppState,
    position: tuple[int, int],
    rng: np.random.Generator,
) -> PygameAppState:
    if state.ui.photon_count_focused and not PHOTON_INPUT_RECT.collidepoint(position):
        count_is_valid = photon_count_buffer_is_valid(
            state.ui.photon_count_buffer
        )
        state = commit_photon_count(state, state.ui.photon_count_buffer)
        if not count_is_valid:
            return state

    if state.animation.stage is not AnimationStage.IDLE:
        return replace(state, status="Controls disabled while photon is in flight")
    if RESET_BUTTON_RECT.collidepoint(position):
        return reset_statistics(state)
    if PHOTON_INPUT_RECT.collidepoint(position):
        return replace(
            state,
            ui=replace(
                state.ui,
                active_slider=None,
                photon_count_focused=True,
            ),
        )
    if ANIMATE_BUTTON_RECT.collidepoint(position):
        return start_single_photon(state, rng=rng)
    if RUN_BUTTON_RECT.collidepoint(position):
        return run_batch_experiment(state, rng=rng)
    if OBJECT_BUTTON_RECT.collidepoint(position):
        return toggle_object(state)
    if DARK_PORT_BUTTON_RECT.collidepoint(position):
        return toggle_dark_port_lock(state)
    for _, phase, preset_rect in PHASE_PRESETS:
        if preset_rect.collidepoint(position):
            return move_slider(state, "phase", phase)

    for slider, rect in (
        ("R1", R1_SLIDER_RECT),
        ("R2", R2_SLIDER_RECT),
        ("phase", PHASE_SLIDER_RECT),
    ):
        hit_rect = rect.inflate(0, 24)
        if hit_rect.collidepoint(position):
            activated = replace(
                state,
                ui=replace(
                    state.ui,
                    active_slider=slider,
                    photon_count_focused=False,
                ),
            )
            return update_slider_from_pointer(activated, slider, position[0])
    return replace(
        state,
        ui=replace(
            state.ui,
            active_slider=None,
            photon_count_focused=False,
        ),
    )


def main() -> None:
    """Console and ``python -m`` entry point."""
    exit_code = run_pygame_app()
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()


__all__ = [
    "handle_count_key",
    "main",
    "run_pygame_app",
    "update_slider_from_pointer",
]
