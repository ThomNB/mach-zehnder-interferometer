"""Immutable presentation state for the interactive Pygame laboratory."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, TypeAlias

from quantum_counterfactuality.analysis.interaction_free import (
    InteractionFreeAssessment,
)
from quantum_counterfactuality.experiments.elitzur_vaidman import (
    ElitzurVaidmanResult,
)
from quantum_counterfactuality.experiments.mach_zehnder import MachZehnderResult
from quantum_counterfactuality.simulation.ev_trials import (
    EVMonteCarloResult,
    OutcomeLabel,
)
from quantum_counterfactuality.simulation.monte_carlo import MonteCarloResult

MIN_PHOTON_COUNT = 1
MAX_PHOTON_COUNT = 1_000_000

PATH_ALPHA_EPSILON = 1e-9
MIN_VISIBLE_PATH_ALPHA = 48
MAX_PATH_ALPHA = 255

# Where the phase plate and the object sit between the mirrors and BS2. Both the
# drawing and the stage timing use these, so a packet reaches each element at the
# moment the displayed state changes.
PHASE_PLATE_FRACTION = 0.3
OBJECT_FRACTION = 0.65


class AnimationStage(str, Enum):
    """Ordered presentation stages for one single-photon animation."""

    IDLE = "idle"
    SOURCE_TO_BS1 = "source_to_bs1"
    DUAL_PATH_TO_MIRRORS = "dual_path_to_mirrors"
    DUAL_PATH_TO_PHASE = "dual_path_to_phase"
    DUAL_PATH_TO_OBJECT = "dual_path_to_object"
    ABSORPTION = "absorption"
    DUAL_PATH_TO_BS2 = "dual_path_to_bs2"
    BS2_TO_DETECTOR = "bs2_to_detector"
    DETECTOR_CLICK = "detector_click"


ANIMATION_STAGE_ORDER = (
    AnimationStage.SOURCE_TO_BS1,
    AnimationStage.DUAL_PATH_TO_MIRRORS,
    AnimationStage.DUAL_PATH_TO_PHASE,
    AnimationStage.DUAL_PATH_TO_OBJECT,
    AnimationStage.DUAL_PATH_TO_BS2,
    AnimationStage.BS2_TO_DETECTOR,
    AnimationStage.DETECTOR_CLICK,
)
ABSORBED_STAGE_ORDER = (
    AnimationStage.SOURCE_TO_BS1,
    AnimationStage.DUAL_PATH_TO_MIRRORS,
    AnimationStage.DUAL_PATH_TO_PHASE,
    AnimationStage.DUAL_PATH_TO_OBJECT,
    AnimationStage.ABSORPTION,
)

SliderName: TypeAlias = Literal["R1", "R2", "phase"]


@dataclass(frozen=True)
class VisualizationParameters:
    """User-controlled optics, lower-arm object, and batch size."""

    first_reflectivity: float = 0.5
    second_reflectivity: float = 0.5
    phase: float = 0.0
    photon_count: int = 1_000
    object_present: bool = False


@dataclass(frozen=True)
class PhotonAnimation:
    """Time-local animation state with one pre-sampled photon outcome."""

    stage: AnimationStage = AnimationStage.IDLE
    elapsed_seconds: float = 0.0
    detected_at: OutcomeLabel | None = None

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
    dark_port_locked: bool = False


@dataclass(frozen=True)
class PygameAppState:
    """Complete immutable state consumed by the Pygame renderer.

    ``experiment`` always describes the empty interferometer. With an object in
    place it remains the control experiment that defines the false-alarm rate,
    while ``object_experiment`` and ``assessment`` describe the object run.
    """

    parameters: VisualizationParameters
    experiment: MachZehnderResult
    object_experiment: ElitzurVaidmanResult | None = None
    assessment: InteractionFreeAssessment | None = None
    batch_result: MonteCarloResult | EVMonteCarloResult | None = None
    animation: PhotonAnimation = field(default_factory=PhotonAnimation.idle)
    path_packets: PathPacketPresentation = field(
        default_factory=PathPacketPresentation
    )
    last_click: OutcomeLabel | None = None
    ui: PygameUIState = field(default_factory=PygameUIState)
    status: str = "Ready"


__all__ = [
    "ABSORBED_STAGE_ORDER",
    "ANIMATION_STAGE_ORDER",
    "MAX_PATH_ALPHA",
    "MAX_PHOTON_COUNT",
    "MIN_PHOTON_COUNT",
    "MIN_VISIBLE_PATH_ALPHA",
    "OBJECT_FRACTION",
    "PATH_ALPHA_EPSILON",
    "PHASE_PLATE_FRACTION",
    "AnimationStage",
    "PathPacketPresentation",
    "PhotonAnimation",
    "PygameAppState",
    "PygameUIState",
    "SliderName",
    "VisualizationParameters",
]
