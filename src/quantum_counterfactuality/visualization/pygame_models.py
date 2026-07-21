"""Immutable presentation state for the Phase 1.5 Pygame laboratory."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, TypeAlias

from quantum_counterfactuality.experiments.mach_zehnder import MachZehnderResult
from quantum_counterfactuality.simulation.monte_carlo import (
    DetectorLabel,
    MonteCarloResult,
)

MIN_PHOTON_COUNT = 1
MAX_PHOTON_COUNT = 1_000_000

PATH_ALPHA_EPSILON = 1e-9
MIN_VISIBLE_PATH_ALPHA = 48
MAX_PATH_ALPHA = 255


class AnimationStage(str, Enum):
    """Ordered presentation stages for one single-photon animation."""

    IDLE = "idle"
    SOURCE_TO_BS1 = "source_to_bs1"
    DUAL_PATH_TO_MIRRORS = "dual_path_to_mirrors"
    DUAL_PATH_TO_BS2 = "dual_path_to_bs2"
    BS2_TO_DETECTOR = "bs2_to_detector"
    DETECTOR_CLICK = "detector_click"


ANIMATION_STAGE_ORDER = (
    AnimationStage.SOURCE_TO_BS1,
    AnimationStage.DUAL_PATH_TO_MIRRORS,
    AnimationStage.DUAL_PATH_TO_BS2,
    AnimationStage.BS2_TO_DETECTOR,
    AnimationStage.DETECTOR_CLICK,
)

SliderName: TypeAlias = Literal["R1", "R2", "phase"]


@dataclass(frozen=True)
class VisualizationParameters:
    """User-controlled MZI parameters and batch size."""

    first_reflectivity: float = 0.5
    second_reflectivity: float = 0.5
    phase: float = 0.0
    photon_count: int = 1_000


@dataclass(frozen=True)
class PhotonAnimation:
    """Time-local animation state with one pre-sampled detector outcome."""

    stage: AnimationStage = AnimationStage.IDLE
    elapsed_seconds: float = 0.0
    detected_at: DetectorLabel | None = None

    @classmethod
    def idle(cls) -> PhotonAnimation:
        """Return the canonical inactive animation state."""
        return cls()


@dataclass(frozen=True)
class PathPacketPresentation:
    """Presentation-only opacity for upper and lower amplitude packets."""

    upper_alpha: int = 0
    lower_alpha: int = 0


@dataclass(frozen=True)
class PygameUIState:
    """Transient UI editing state, separate from physical parameters."""

    active_slider: SliderName | None = None
    photon_count_buffer: str = "1000"
    photon_count_focused: bool = False


@dataclass(frozen=True)
class PygameAppState:
    """Complete immutable state consumed by the Pygame renderer."""

    parameters: VisualizationParameters
    experiment: MachZehnderResult
    batch_result: MonteCarloResult | None = None
    animation: PhotonAnimation = field(default_factory=PhotonAnimation.idle)
    path_packets: PathPacketPresentation = field(
        default_factory=PathPacketPresentation
    )
    last_click: DetectorLabel | None = None
    ui: PygameUIState = field(default_factory=PygameUIState)
    status: str = "Ready"


__all__ = [
    "ANIMATION_STAGE_ORDER",
    "MAX_PATH_ALPHA",
    "MAX_PHOTON_COUNT",
    "MIN_PHOTON_COUNT",
    "MIN_VISIBLE_PATH_ALPHA",
    "PATH_ALPHA_EPSILON",
    "AnimationStage",
    "PathPacketPresentation",
    "PhotonAnimation",
    "PygameAppState",
    "PygameUIState",
    "SliderName",
    "VisualizationParameters",
]
