"""Immutable presentation-model contracts for the Pygame laboratory."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from quantum_counterfactuality.visualization.pygame_models import (
    ANIMATION_STAGE_ORDER,
    MAX_PHOTON_COUNT,
    MIN_PHOTON_COUNT,
    AnimationStage,
    PathPacketPresentation,
    PhotonAnimation,
    PygameUIState,
    VisualizationParameters,
)


def test_visualization_parameter_defaults_and_limits() -> None:
    parameters = VisualizationParameters()

    assert parameters == VisualizationParameters(0.5, 0.5, 0.0, 1_000)
    assert MIN_PHOTON_COUNT == 1
    assert MAX_PHOTON_COUNT == 1_000_000


@pytest.mark.parametrize(
    "model",
    [
        VisualizationParameters(),
        PhotonAnimation.idle(),
        PathPacketPresentation(),
        PygameUIState(),
    ],
)
def test_presentation_models_are_frozen(model: object) -> None:
    field_name = next(iter(model.__dataclass_fields__))  # type: ignore[attr-defined]
    with pytest.raises(FrozenInstanceError):
        setattr(model, field_name, None)


def test_photon_animation_rejects_direct_mutation() -> None:
    animation = PhotonAnimation.idle()

    with pytest.raises(FrozenInstanceError):
        animation.elapsed_seconds = 1.0  # type: ignore[misc]


def test_animation_stage_order_is_explicit() -> None:
    assert ANIMATION_STAGE_ORDER == (
        AnimationStage.SOURCE_TO_BS1,
        AnimationStage.DUAL_PATH_TO_MIRRORS,
        AnimationStage.DUAL_PATH_TO_PHASE,
        AnimationStage.DUAL_PATH_TO_OBJECT,
        AnimationStage.DUAL_PATH_TO_BS2,
        AnimationStage.BS2_TO_DETECTOR,
        AnimationStage.DETECTOR_CLICK,
    )


def test_ui_state_defaults_to_valid_photon_count_buffer() -> None:
    ui = PygameUIState()

    assert ui.photon_count_buffer == "1000"
    assert ui.active_slider is None
    assert not ui.photon_count_focused
