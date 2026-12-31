"""Pure state transitions connecting Pygame presentation to the engines."""

from __future__ import annotations

import math
from dataclasses import replace
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray

from quantum_counterfactuality.analysis.interaction_free import (
    assess_interaction_free_measurement,
    dark_port_reflectivity,
)
from quantum_counterfactuality.experiments.elitzur_vaidman import (
    simulate_elitzur_vaidman,
)
from quantum_counterfactuality.experiments.mach_zehnder import (
    simulate_mach_zehnder,
)
from quantum_counterfactuality.simulation.ev_trials import (
    run_ev_single_trial,
    run_ev_trials,
)
from quantum_counterfactuality.simulation.monte_carlo import (
    run_single_trial,
    run_trials,
)
from quantum_counterfactuality.visualization.pygame_models import (
    ABSORBED_STAGE_ORDER,
    ANIMATION_STAGE_ORDER,
    MAX_PATH_ALPHA,
    MAX_PHOTON_COUNT,
    MIN_PHOTON_COUNT,
    MIN_VISIBLE_PATH_ALPHA,
    OBJECT_FRACTION,
    PATH_ALPHA_EPSILON,
    PHASE_PLATE_FRACTION,
    AnimationStage,
    PathPacketPresentation,
    PhotonAnimation,
    PygameAppState,
    PygameUIState,
    SliderName,
    VisualizationParameters,
)

_MIRROR_TO_BS2_SECONDS = 1.4

STAGE_DURATIONS: Mapping[AnimationStage, float] = MappingProxyType(
    {
        AnimationStage.SOURCE_TO_BS1: 0.75,
        AnimationStage.DUAL_PATH_TO_MIRRORS: 1.0,
        AnimationStage.DUAL_PATH_TO_PHASE: (
            _MIRROR_TO_BS2_SECONDS * PHASE_PLATE_FRACTION
        ),
        AnimationStage.DUAL_PATH_TO_OBJECT: (
            _MIRROR_TO_BS2_SECONDS * (OBJECT_FRACTION - PHASE_PLATE_FRACTION)
        ),
        AnimationStage.ABSORPTION: 0.6,
        AnimationStage.DUAL_PATH_TO_BS2: (
            _MIRROR_TO_BS2_SECONDS * (1.0 - OBJECT_FRACTION)
        ),
        AnimationStage.BS2_TO_DETECTOR: 0.75,
        AnimationStage.DETECTOR_CLICK: 0.45,
    }
)
TOTAL_ANIMATION_DURATION = sum(
    STAGE_DURATIONS[stage] for stage in ANIMATION_STAGE_ORDER
)
_TIME_EPSILON = 1e-12


def create_initial_state(
    parameters: VisualizationParameters = VisualizationParameters(),
) -> PygameAppState:
    """Create IDLE presentation state from deterministic engine results."""
    return PygameAppState(
        parameters=parameters,
        ui=PygameUIState(photon_count_buffer=str(parameters.photon_count)),
        **_engine_results(parameters),
    )


def _engine_results(parameters: VisualizationParameters) -> dict[str, Any]:
    optics = (
        parameters.first_reflectivity,
        parameters.second_reflectivity,
        parameters.phase,
    )
    present = parameters.object_present
    return {
        "experiment": simulate_mach_zehnder(*optics),
        "object_experiment": simulate_elitzur_vaidman(*optics) if present else None,
        "assessment": (
            assess_interaction_free_measurement(*optics) if present else None
        ),
    }


def move_slider(
    state: PygameAppState,
    slider: SliderName,
    value: float,
) -> PygameAppState:
    """Set one optical parameter, honoring the dark-port lock.

    While locked, moving either reflectivity moves the other so that ``D0`` stays
    dark for an empty arm. A non-zero phase breaks calibration by definition, so
    it releases the lock instead of being ignored.
    """
    locked = state.ui.dark_port_locked and not (slider == "phase" and value != 0.0)
    parameters = state.parameters
    if slider == "phase":
        released = state.ui.dark_port_locked and not locked
        state = replace(state, ui=replace(state.ui, dark_port_locked=locked))
        updated = update_parameters(state, replace(parameters, phase=value))
        return replace(updated, status="Dark-port lock released") if released else updated
    if slider == "R1":
        partner = {"second_reflectivity": _dark_partner(value)} if locked else {}
        parameters = replace(parameters, first_reflectivity=value, **partner)
    elif slider == "R2":
        partner = {"first_reflectivity": _dark_partner(value)} if locked else {}
        parameters = replace(parameters, second_reflectivity=value, **partner)
    else:
        raise ValueError(f"Unknown slider: {slider}")
    return update_parameters(state, parameters)


def _dark_partner(reflectivity: float) -> float:
    return round(dark_port_reflectivity(reflectivity), 2)


def toggle_dark_port_lock(state: PygameAppState) -> PygameAppState:
    """Calibrate ``D0`` as the dark port and keep it there, or release it."""
    locked = not state.ui.dark_port_locked
    state = replace(state, ui=replace(state.ui, dark_port_locked=locked))
    if not locked:
        return replace(state, status="Dark-port lock released")
    calibrated = replace(
        state.parameters,
        second_reflectivity=_dark_partner(state.parameters.first_reflectivity),
        phase=0.0,
    )
    return replace(
        update_parameters(state, calibrated),
        status="D0 locked dark: R2 = 1 - R1, phi = 0",
    )


def toggle_object(state: PygameAppState) -> PygameAppState:
    """Insert or remove the ideal absorber in the lower arm."""
    present = not state.parameters.object_present
    updated = update_parameters(
        state,
        replace(state.parameters, object_present=present),
    )
    return replace(
        updated,
        status="Object placed in the lower arm" if present else "Lower arm is empty",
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
        or state.parameters.object_present != parameters.object_present
    )
    refreshed = _engine_results(parameters) if physics_changed else {}

    return replace(
        state,
        parameters=parameters,
        batch_result=None,
        animation=PhotonAnimation.idle(),
        path_packets=PathPacketPresentation(),
        last_click=None,
        ui=replace(
            state.ui,
            photon_count_buffer=str(parameters.photon_count),
        ),
        status="Parameters updated",
        **refreshed,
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
    """Sample one fixed photon outcome and start its presentation timeline."""
    parameters = state.parameters
    sample = run_ev_single_trial if parameters.object_present else run_single_trial
    detected_at = sample(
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
    sample = run_ev_trials if parameters.object_present else run_trials
    result = sample(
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
) -> NDArray[np.complex128] | None:
    """Return a read-only copy of the photon state shown for this stage.

    The result is ``None`` once the photon has been absorbed, by the object or by
    a detector, and when no photon can survive the object at all.
    """
    source = _state_for_stage(state)
    if source is None:
        return None
    returned = np.array(source, dtype=np.complex128, copy=True)
    returned.flags.writeable = False
    return returned


def _state_for_stage(state: PygameAppState) -> NDArray[np.complex128] | None:
    stage = state.animation.stage
    empty, blocked = state.experiment, state.object_experiment
    if stage is AnimationStage.SOURCE_TO_BS1:
        return empty.input_state
    if stage in {
        AnimationStage.DUAL_PATH_TO_MIRRORS,
        AnimationStage.DUAL_PATH_TO_PHASE,
    }:
        return empty.after_first_beam_splitter
    if stage is AnimationStage.DUAL_PATH_TO_OBJECT:
        return empty.after_phase_shifter
    if stage is AnimationStage.DUAL_PATH_TO_BS2:
        return empty.after_phase_shifter if blocked is None else blocked.conditional_state
    if stage in {AnimationStage.ABSORPTION, AnimationStage.DETECTOR_CLICK}:
        return None
    return empty.output_state if blocked is None else blocked.conditional_output_state


def current_state_label(state: PygameAppState) -> str:
    """Return an explicit inspector label for the active animation stage."""
    stage = state.animation.stage
    present = state.object_experiment is not None
    if stage is AnimationStage.IDLE:
        return "Output if not absorbed (idle)" if present else "Output state (idle)"
    if stage is AnimationStage.SOURCE_TO_BS1:
        return "Input state |u>"
    if stage in {
        AnimationStage.DUAL_PATH_TO_MIRRORS,
        AnimationStage.DUAL_PATH_TO_PHASE,
    }:
        return "After BS1"
    if stage is AnimationStage.DUAL_PATH_TO_OBJECT:
        return "After phase shifter"
    if stage is AnimationStage.DUAL_PATH_TO_BS2:
        return "Not absorbed: state is now |u>" if present else "After phase shifter"
    if stage is AnimationStage.BS2_TO_DETECTOR:
        return "Output state after BS2"
    if stage is AnimationStage.ABSORPTION:
        return "Photon absorbed by the object"
    detector = state.animation.detected_at or "pending"
    return f"Detector click: {detector}"


def outcome_verdict(state: PygameAppState) -> str:
    """Say what the last single photon does and does not establish."""
    outcome = state.last_click
    if outcome is None or state.assessment is None:
        return ""
    if outcome == "ABSORBED":
        return "Object found, photon absorbed"
    if outcome == "D1":
        return "Inconclusive: an empty arm gives D1 too"
    if state.assessment.dark_port_calibrated:
        return "Object found without absorption"
    return "Not proof: an empty arm can click D0"


def path_packet_presentation(state: PygameAppState) -> PathPacketPresentation:
    """Map the two displayed amplitudes to qualitative presentation opacity.

    After BS2 the two entries are the output ports leading to ``D0`` and ``D1``.
    Both stay visible until the click, because neither is chosen before it.
    """
    if state.animation.stage not in {
        AnimationStage.DUAL_PATH_TO_MIRRORS,
        AnimationStage.DUAL_PATH_TO_PHASE,
        AnimationStage.DUAL_PATH_TO_OBJECT,
        AnimationStage.DUAL_PATH_TO_BS2,
        AnimationStage.BS2_TO_DETECTOR,
    }:
        return PathPacketPresentation()
    path_state = _state_for_stage(state)
    if path_state is None:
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
    outcome = animation.detected_at
    order = ABSORBED_STAGE_ORDER if outcome == "ABSORBED" else ANIMATION_STAGE_ORDER
    stage_index = order.index(animation.stage)
    if stage_index == len(order) - 1:
        return replace(
            state,
            animation=PhotonAnimation.idle(),
            path_packets=PathPacketPresentation(),
            last_click=outcome,
            status=(
                "Photon absorbed by the object"
                if outcome == "ABSORBED"
                else f"Last click: {outcome}"
            ),
        )

    next_stage = order[stage_index + 1]
    next_animation = PhotonAnimation(
        stage=next_stage,
        elapsed_seconds=0.0,
        detected_at=outcome,
    )
    staged = _with_animation(state, next_animation)
    if next_stage is order[-1]:
        staged = replace(staged, last_click=outcome)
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
    "move_slider",
    "outcome_verdict",
    "path_packet_presentation",
    "photon_count_buffer_is_valid",
    "reset_statistics",
    "run_batch_experiment",
    "start_single_photon",
    "toggle_dark_port_lock",
    "toggle_object",
    "update_parameters",
]
