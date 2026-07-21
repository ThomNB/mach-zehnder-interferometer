"""Pure state transitions connecting Pygame presentation to Phase 1 engines."""

from __future__ import annotations

import math
from dataclasses import replace
from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from quantum_counterfactuality.experiments.mach_zehnder import (
    simulate_mach_zehnder,
)
from quantum_counterfactuality.simulation.monte_carlo import (
    run_single_trial,
    run_trials,
)
from quantum_counterfactuality.visualization.pygame_models import (
    ANIMATION_STAGE_ORDER,
    MAX_PATH_ALPHA,
    MAX_PHOTON_COUNT,
    MIN_PHOTON_COUNT,
    MIN_VISIBLE_PATH_ALPHA,
    PATH_ALPHA_EPSILON,
    AnimationStage,
    PathPacketPresentation,
    PhotonAnimation,
    PygameAppState,
    PygameUIState,
    VisualizationParameters,
)

STAGE_DURATIONS: Mapping[AnimationStage, float] = MappingProxyType(
    {
        AnimationStage.SOURCE_TO_BS1: 0.75,
        AnimationStage.DUAL_PATH_TO_MIRRORS: 1.0,
        AnimationStage.DUAL_PATH_TO_BS2: 1.0,
        AnimationStage.BS2_TO_DETECTOR: 0.75,
        AnimationStage.DETECTOR_CLICK: 0.45,
    }
)
TOTAL_ANIMATION_DURATION = sum(STAGE_DURATIONS.values())
_TIME_EPSILON = 1e-12


def create_initial_state(
    parameters: VisualizationParameters = VisualizationParameters(),
) -> PygameAppState:
    """Create IDLE presentation state from one deterministic engine result."""
    experiment = simulate_mach_zehnder(
        parameters.first_reflectivity,
        parameters.second_reflectivity,
        parameters.phase,
    )
    return PygameAppState(
        parameters=parameters,
        experiment=experiment,
        ui=PygameUIState(photon_count_buffer=str(parameters.photon_count)),
    )


def update_parameters(
    state: PygameAppState,
    parameters: VisualizationParameters,
) -> PygameAppState:
    """Apply validated UI parameters and refresh physical output when needed."""
    if not MIN_PHOTON_COUNT <= parameters.photon_count <= MAX_PHOTON_COUNT:
        return _invalid_count_state(state)
    if parameters == state.parameters:
        return replace(
            state,
            ui=replace(
                state.ui,
                photon_count_buffer=str(parameters.photon_count),
            ),
        )

    physics_changed = (
        state.parameters.first_reflectivity != parameters.first_reflectivity
        or state.parameters.second_reflectivity != parameters.second_reflectivity
        or state.parameters.phase != parameters.phase
    )
    experiment = state.experiment
    if physics_changed:
        experiment = simulate_mach_zehnder(
            parameters.first_reflectivity,
            parameters.second_reflectivity,
            parameters.phase,
        )

    return replace(
        state,
        parameters=parameters,
        experiment=experiment,
        batch_result=None,
        animation=PhotonAnimation.idle(),
        path_packets=PathPacketPresentation(),
        last_click=None,
        ui=replace(
            state.ui,
            photon_count_buffer=str(parameters.photon_count),
        ),
        status="Parameters updated",
    )


def commit_photon_count(state: PygameAppState, buffer: str) -> PygameAppState:
    """Commit an ASCII integer batch size or retain the previous valid value."""
    if not photon_count_buffer_is_valid(buffer):
        return _invalid_count_state(state)
    value = int(buffer)

    updated = update_parameters(
        state,
        replace(state.parameters, photon_count=value),
    )
    return replace(updated, ui=replace(updated.ui, photon_count_focused=False))


def photon_count_buffer_is_valid(buffer: str) -> bool:
    """Return whether a text buffer is an in-range ASCII photon count."""
    if not buffer.isascii() or not buffer.isdecimal():
        return False
    value = int(buffer)
    return MIN_PHOTON_COUNT <= value <= MAX_PHOTON_COUNT


def _invalid_count_state(state: PygameAppState) -> PygameAppState:
    return replace(
        state,
        ui=replace(
            state.ui,
            photon_count_buffer=str(state.parameters.photon_count),
            photon_count_focused=False,
        ),
        status="Photon count must be an integer in 1..1,000,000",
    )


def start_single_photon(
    state: PygameAppState,
    *,
    rng: np.random.Generator,
) -> PygameAppState:
    """Sample one fixed detector outcome and start its presentation timeline."""
    parameters = state.parameters
    detected_at = run_single_trial(
        first_reflectivity=parameters.first_reflectivity,
        second_reflectivity=parameters.second_reflectivity,
        phase=parameters.phase,
        rng=rng,
    )
    animation = PhotonAnimation(
        stage=AnimationStage.SOURCE_TO_BS1,
        elapsed_seconds=0.0,
        detected_at=detected_at,
    )
    return replace(
        state,
        animation=animation,
        path_packets=PathPacketPresentation(),
        last_click=None,
        status="Single photon in flight",
    )


def run_batch_experiment(
    state: PygameAppState,
    *,
    rng: np.random.Generator,
) -> PygameAppState:
    """Run the configured batch using the existing Monte Carlo engine."""
    count = state.parameters.photon_count
    if not MIN_PHOTON_COUNT <= count <= MAX_PHOTON_COUNT:
        return _invalid_count_state(state)

    parameters = state.parameters
    result = run_trials(
        count,
        first_reflectivity=parameters.first_reflectivity,
        second_reflectivity=parameters.second_reflectivity,
        phase=parameters.phase,
        rng=rng,
    )
    return replace(
        state,
        batch_result=result,
        animation=PhotonAnimation.idle(),
        path_packets=PathPacketPresentation(),
        status=f"Completed {count:,} photon batch",
    )


def reset_statistics(state: PygameAppState) -> PygameAppState:
    """Clear batch statistics without changing the current experiment."""
    return replace(state, batch_result=None, status="Batch statistics reset")


def cancel_animation(state: PygameAppState) -> PygameAppState:
    """Return to IDLE without altering physical or batch results."""
    return replace(
        state,
        animation=PhotonAnimation.idle(),
        path_packets=PathPacketPresentation(),
        status="Animation cancelled",
    )


def current_state_vector(
    state: PygameAppState,
) -> NDArray[np.complex128]:
    """Return a defensive read-only copy of the engine state for this stage."""
    stage = state.animation.stage
    if stage is AnimationStage.SOURCE_TO_BS1:
        source = state.experiment.input_state
    elif stage is AnimationStage.DUAL_PATH_TO_MIRRORS:
        source = state.experiment.after_first_beam_splitter
    elif stage is AnimationStage.DUAL_PATH_TO_BS2:
        source = state.experiment.after_phase_shifter
    else:
        source = state.experiment.output_state

    returned = np.array(source, dtype=np.complex128, copy=True)
    returned.flags.writeable = False
    return returned


def current_state_label(state: PygameAppState) -> str:
    """Return an explicit inspector label for the active animation stage."""
    stage = state.animation.stage
    if stage is AnimationStage.IDLE:
        return "Output state (idle)"
    if stage is AnimationStage.SOURCE_TO_BS1:
        return "Input state |u>"
    if stage is AnimationStage.DUAL_PATH_TO_MIRRORS:
        return "After BS1"
    if stage is AnimationStage.DUAL_PATH_TO_BS2:
        return "After phase shifter"
    if stage is AnimationStage.BS2_TO_DETECTOR:
        return "Output state after BS2"
    detector = state.animation.detected_at or "pending"
    return f"Detector click: {detector}"


def path_packet_presentation(state: PygameAppState) -> PathPacketPresentation:
    """Map existing path amplitudes to qualitative presentation opacity."""
    stage = state.animation.stage
    if stage is AnimationStage.DUAL_PATH_TO_MIRRORS:
        path_state = state.experiment.after_first_beam_splitter
    elif stage is AnimationStage.DUAL_PATH_TO_BS2:
        path_state = state.experiment.after_phase_shifter
    else:
        return PathPacketPresentation()

    return PathPacketPresentation(
        upper_alpha=_amplitude_alpha(path_state[0]),
        lower_alpha=_amplitude_alpha(path_state[1]),
    )


def _amplitude_alpha(amplitude: complex) -> int:
    magnitude = abs(amplitude)
    if magnitude <= PATH_ALPHA_EPSILON:
        return 0
    return max(
        MIN_VISIBLE_PATH_ALPHA,
        min(MAX_PATH_ALPHA, round(MAX_PATH_ALPHA * magnitude)),
    )


def advance_animation(
    state: PygameAppState,
    delta_seconds: float,
) -> PygameAppState:
    """Advance animation deterministically; no sampling occurs in this function."""
    if not math.isfinite(delta_seconds) or delta_seconds < 0.0:
        raise ValueError("delta_seconds must be finite and non-negative.")
    if state.animation.stage is AnimationStage.IDLE or delta_seconds == 0.0:
        return state

    advanced = state
    remaining = float(delta_seconds)
    while advanced.animation.stage is not AnimationStage.IDLE:
        animation = advanced.animation
        duration = STAGE_DURATIONS[animation.stage]
        until_transition = max(0.0, duration - animation.elapsed_seconds)
        if remaining + _TIME_EPSILON < until_transition:
            animation = replace(
                animation,
                elapsed_seconds=animation.elapsed_seconds + remaining,
            )
            return _with_animation(advanced, animation)

        remaining = max(0.0, remaining - until_transition)
        advanced = _enter_next_stage(advanced)
        if remaining <= _TIME_EPSILON:
            return advanced

    return advanced


def _with_animation(
    state: PygameAppState,
    animation: PhotonAnimation,
) -> PygameAppState:
    staged = replace(state, animation=animation)
    return replace(staged, path_packets=path_packet_presentation(staged))


def _enter_next_stage(state: PygameAppState) -> PygameAppState:
    animation = state.animation
    stage_index = ANIMATION_STAGE_ORDER.index(animation.stage)
    if stage_index == len(ANIMATION_STAGE_ORDER) - 1:
        detector = animation.detected_at
        return replace(
            state,
            animation=PhotonAnimation.idle(),
            path_packets=PathPacketPresentation(),
            last_click=detector,
            status=f"Last click: {detector}",
        )

    next_stage = ANIMATION_STAGE_ORDER[stage_index + 1]
    next_animation = PhotonAnimation(
        stage=next_stage,
        elapsed_seconds=0.0,
        detected_at=animation.detected_at,
    )
    staged = _with_animation(state, next_animation)
    if next_stage is AnimationStage.DETECTOR_CLICK:
        staged = replace(staged, last_click=animation.detected_at)
    return staged


__all__ = [
    "STAGE_DURATIONS",
    "TOTAL_ANIMATION_DURATION",
    "advance_animation",
    "cancel_animation",
    "commit_photon_count",
    "create_initial_state",
    "current_state_label",
    "current_state_vector",
    "path_packet_presentation",
    "photon_count_buffer_is_valid",
    "reset_statistics",
    "run_batch_experiment",
    "start_single_photon",
    "update_parameters",
]
