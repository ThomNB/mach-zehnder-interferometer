"""Pygame-only rendering for the interactive quantum laboratory."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pygame

from quantum_counterfactuality.visualization.pygame_controller import (
    STAGE_DURATIONS,
    current_state_label,
    current_state_vector,
    outcome_verdict,
)
from quantum_counterfactuality.visualization.pygame_models import (
    OBJECT_FRACTION,
    PHASE_PLATE_FRACTION,
    AnimationStage,
    PygameAppState,
)

WINDOW_SIZE = (1280, 800)

R1_SLIDER_RECT = pygame.Rect(72, 82, 160, 8)
R2_SLIDER_RECT = pygame.Rect(292, 82, 160, 8)
PHASE_SLIDER_RECT = pygame.Rect(512, 82, 220, 8)
PHOTON_INPUT_RECT = pygame.Rect(780, 60, 142, 38)
ANIMATE_BUTTON_RECT = pygame.Rect(950, 60, 96, 38)
RUN_BUTTON_RECT = pygame.Rect(1058, 60, 110, 38)
RESET_BUTTON_RECT = pygame.Rect(1180, 60, 82, 38)
OBJECT_BUTTON_RECT = pygame.Rect(440, 12, 150, 28)
DARK_PORT_BUTTON_RECT = pygame.Rect(602, 12, 150, 28)
PHASE_PRESETS = tuple(
    (label, quarter_turns * math.pi / 2.0, pygame.Rect(998 + 54 * index, 12, 48, 28))
    for index, (label, quarter_turns) in enumerate(
        (("0", 0), ("pi/2", 1), ("pi", 2), ("3pi/2", 3), ("2pi", 4))
    )
)

SOURCE = (70, 390)
BS1 = (265, 390)
UPPER_MIRROR = (455, 215)
LOWER_MIRROR = (455, 565)
BS2 = (760, 390)
D0 = (975, 300)
D1 = (975, 490)

def _lerp(
    start: tuple[int, int],
    end: tuple[int, int],
    fraction: float,
) -> tuple[int, int]:
    return (
        round(start[0] + (end[0] - start[0]) * fraction),
        round(start[1] + (end[1] - start[1]) * fraction),
    )


PHASE_POINT = _lerp(LOWER_MIRROR, BS2, PHASE_PLATE_FRACTION)
OBJECT_POINT = _lerp(LOWER_MIRROR, BS2, OBJECT_FRACTION)
M2_LABEL_POSITION = (425, 532)
DISCLAIMER_POSITION = (36, 587)

_BACKGROUND = (10, 17, 30)
_PANEL = (18, 29, 47)
_PANEL_ALT = (23, 37, 58)
_BORDER = (55, 75, 99)
_TEXT = (231, 239, 248)
_MUTED = (148, 166, 190)
_PATH = (83, 110, 139)
_CYAN = (63, 220, 232)
_CYAN_DIM = (38, 124, 144)
_AMBER = (255, 190, 73)
_GREEN = (97, 222, 154)
_RED = (255, 109, 115)


@dataclass(frozen=True)
class FontSet:
    """Fonts shared for one rendered frame."""

    title: pygame.font.Font
    heading: pygame.font.Font
    body: pygame.font.Font
    small: pygame.font.Font
    mono: pygame.font.Font


def create_fonts() -> FontSet:
    """Create the font set after initializing Pygame."""
    if not pygame.font.get_init():
        pygame.font.init()
    return FontSet(
        title=pygame.font.SysFont("arial", 22, bold=True),
        heading=pygame.font.SysFont("arial", 17, bold=True),
        body=pygame.font.SysFont("arial", 15),
        small=pygame.font.SysFont("arial", 12),
        mono=pygame.font.SysFont("menlo,consolas,monospace", 14),
    )


def slider_value_from_x(
    x: int,
    rect: pygame.Rect,
    minimum: float,
    maximum: float,
) -> float:
    """Map an x-coordinate to a clamped linear slider value."""
    fraction = (x - rect.left) / rect.width
    fraction = max(0.0, min(1.0, fraction))
    return minimum + fraction * (maximum - minimum)


def render_frame(
    surface: pygame.Surface,
    state: PygameAppState,
    fonts: FontSet,
) -> None:
    """Render a complete frame using only immutable presentation/engine results."""
    surface.fill(_BACKGROUND)
    _draw_header(surface, state, fonts)
    _draw_apparatus(surface, state, fonts)
    _draw_inspector(surface, state, fonts)
    _draw_statistics(surface, state, fonts)


def _draw_header(
    surface: pygame.Surface,
    state: PygameAppState,
    fonts: FontSet,
) -> None:
    pygame.draw.rect(surface, _PANEL, pygame.Rect(0, 0, WINDOW_SIZE[0], 112))
    pygame.draw.line(surface, _BORDER, (0, 111), (WINDOW_SIZE[0], 111), 1)
    _text(surface, fonts.title, "Quantum counterfactuality lab", (24, 14), _TEXT)

    _draw_slider(
        surface,
        fonts,
        R1_SLIDER_RECT,
        "R1",
        state.parameters.first_reflectivity,
        0.0,
        1.0,
    )
    _draw_slider(
        surface,
        fonts,
        R2_SLIDER_RECT,
        "R2",
        state.parameters.second_reflectivity,
        0.0,
        1.0,
    )
    _draw_slider(
        surface,
        fonts,
        PHASE_SLIDER_RECT,
        "Phase phi",
        state.parameters.phase,
        0.0,
        math.tau,
        suffix=f" rad  ({state.parameters.phase / math.pi:.2f} pi)",
    )

    _text(
        surface,
        fonts.small,
        "Photon count",
        (PHOTON_INPUT_RECT.x, PHOTON_INPUT_RECT.y - 18),
        _MUTED,
    )
    input_color = _CYAN if state.ui.photon_count_focused else _BORDER
    pygame.draw.rect(surface, _PANEL_ALT, PHOTON_INPUT_RECT, border_radius=6)
    pygame.draw.rect(surface, input_color, PHOTON_INPUT_RECT, 1, border_radius=6)
    _text(
        surface,
        fonts.body,
        state.ui.photon_count_buffer,
        (PHOTON_INPUT_RECT.x + 10, PHOTON_INPUT_RECT.y + 10),
        _TEXT,
    )

    controls_enabled = state.animation.stage is AnimationStage.IDLE
    _draw_button(
        surface,
        fonts,
        ANIMATE_BUTTON_RECT,
        "Animate 1",
        enabled=controls_enabled,
        primary=True,
    )
    _draw_button(
        surface,
        fonts,
        RUN_BUTTON_RECT,
        "Run N",
        enabled=controls_enabled,
    )
    _draw_button(
        surface,
        fonts,
        RESET_BUTTON_RECT,
        "Reset",
        enabled=controls_enabled,
    )
    present = state.parameters.object_present
    _draw_button(
        surface,
        fonts,
        OBJECT_BUTTON_RECT,
        f"Object: {'present' if present else 'absent'}",
        enabled=controls_enabled,
        primary=present,
    )
    locked = state.ui.dark_port_locked
    _draw_button(
        surface,
        fonts,
        DARK_PORT_BUTTON_RECT,
        f"Keep D0 dark: {'on' if locked else 'off'}",
        enabled=controls_enabled,
        primary=locked,
    )
    _text(surface, fonts.small, "Set phi to", (930, 19), _MUTED)
    for label, _, rect in PHASE_PRESETS:
        _draw_button(surface, fonts, rect, label, enabled=controls_enabled)


def _draw_slider(
    surface: pygame.Surface,
    fonts: FontSet,
    rect: pygame.Rect,
    label: str,
    value: float,
    minimum: float,
    maximum: float,
    *,
    suffix: str = "",
) -> None:
    _text(
        surface,
        fonts.small,
        f"{label}  {value:.2f}{suffix}",
        (rect.x, rect.y - 25),
        _MUTED,
    )
    pygame.draw.rect(surface, _BORDER, rect, border_radius=4)
    fraction = (value - minimum) / (maximum - minimum)
    fraction = max(0.0, min(1.0, fraction))
    knob_x = round(rect.left + fraction * rect.width)
    fill = pygame.Rect(rect.left, rect.top, max(0, knob_x - rect.left), rect.height)
    pygame.draw.rect(surface, _CYAN_DIM, fill, border_radius=4)
    pygame.draw.circle(surface, _CYAN, (knob_x, rect.centery), 7)


def _draw_button(
    surface: pygame.Surface,
    fonts: FontSet,
    rect: pygame.Rect,
    label: str,
    *,
    enabled: bool,
    primary: bool = False,
) -> None:
    if enabled and primary:
        background, foreground = _CYAN, _BACKGROUND
    elif enabled:
        background, foreground = _PANEL_ALT, _TEXT
    else:
        background, foreground = (29, 40, 55), (91, 107, 126)
    pygame.draw.rect(surface, background, rect, border_radius=6)
    pygame.draw.rect(surface, _BORDER, rect, 1, border_radius=6)
    label_surface = fonts.small.render(label, True, foreground)
    surface.blit(label_surface, label_surface.get_rect(center=rect.center))


def _draw_apparatus(
    surface: pygame.Surface,
    state: PygameAppState,
    fonts: FontSet,
) -> None:
    region = pygame.Rect(18, 128, 980, 482)
    pygame.draw.rect(surface, _PANEL, region, border_radius=10)
    pygame.draw.rect(surface, _BORDER, region, 1, border_radius=10)
    _text(surface, fonts.heading, "Optical bench", (36, 145), _TEXT)
    _text(
        surface,
        fonts.small,
        current_state_label(state),
        (36, 174),
        _CYAN,
    )

    _path_line(surface, SOURCE, BS1)
    _path_line(surface, BS1, UPPER_MIRROR)
    _path_line(surface, BS1, LOWER_MIRROR)
    _path_line(surface, UPPER_MIRROR, BS2)
    _path_line(surface, LOWER_MIRROR, BS2)
    _path_line(surface, BS2, D0)
    _path_line(surface, BS2, D1)

    pygame.draw.circle(surface, _AMBER, SOURCE, 11)
    pygame.draw.circle(surface, _BACKGROUND, SOURCE, 4)
    _component_label(surface, fonts, "Source", (43, 415))

    _beam_splitter(surface, BS1)
    _component_label(surface, fonts, "BS1", (246, 418))
    _beam_splitter(surface, BS2)
    _component_label(surface, fonts, "BS2", (741, 418))

    _mirror(surface, UPPER_MIRROR)
    _component_label(surface, fonts, "M1", (438, 184))
    _mirror(surface, LOWER_MIRROR)
    _component_label(surface, fonts, "M2", M2_LABEL_POSITION)

    phase_point = PHASE_POINT
    pygame.draw.rect(surface, _PANEL_ALT, pygame.Rect(phase_point[0] - 7, phase_point[1] - 16, 14, 32))
    pygame.draw.rect(surface, _AMBER, pygame.Rect(phase_point[0] - 7, phase_point[1] - 16, 14, 32), 2)
    _component_label(
        surface, fonts, "P(phi)", (phase_point[0] - 16, phase_point[1] + 22)
    )
    if state.parameters.object_present:
        pygame.draw.circle(surface, _BACKGROUND, OBJECT_POINT, 15)
        pygame.draw.circle(surface, _RED, OBJECT_POINT, 15, 3)
        pygame.draw.circle(surface, _RED, OBJECT_POINT, 5)
        _component_label(
            surface, fonts, "Object", (OBJECT_POINT[0] - 10, OBJECT_POINT[1] + 22)
        )

    _detector(surface, fonts, D0, "D0", state.last_click == "D0")
    _detector(surface, fonts, D1, "D1", state.last_click == "D1")
    _draw_animation(surface, state)

    _text(
        surface,
        fonts.small,
        "Packet opacity qualitatively represents amplitude magnitude; it is not probability or a path measurement.",
        DISCLAIMER_POSITION,
        _MUTED,
    )


def _path_line(
    surface: pygame.Surface,
    start: tuple[int, int],
    end: tuple[int, int],
) -> None:
    pygame.draw.line(surface, _PATH, start, end, 2)


def _beam_splitter(surface: pygame.Surface, center: tuple[int, int]) -> None:
    x, y = center
    pygame.draw.line(surface, _CYAN, (x - 13, y + 17), (x + 13, y - 17), 5)
    pygame.draw.circle(surface, _TEXT, center, 3)


def _mirror(surface: pygame.Surface, center: tuple[int, int]) -> None:
    """Draw a mirror along the bisector that maps the BS1 ray onto the BS2 ray."""
    x, y = center
    incoming = pygame.Vector2(x - BS1[0], y - BS1[1]).normalize()
    outgoing = pygame.Vector2(BS2[0] - x, BS2[1] - y).normalize()
    half = (incoming + outgoing).normalize() * 20
    pygame.draw.line(
        surface,
        _TEXT,
        (round(x - half.x), round(y - half.y)),
        (round(x + half.x), round(y + half.y)),
        5,
    )


def _detector(
    surface: pygame.Surface,
    fonts: FontSet,
    center: tuple[int, int],
    label: str,
    clicked: bool,
) -> None:
    color = _GREEN if clicked else _MUTED
    pygame.draw.circle(surface, color, center, 18, 3)
    pygame.draw.circle(surface, _PANEL_ALT, center, 12)
    _component_label(surface, fonts, label, (center[0] - 10, center[1] + 27), color)


# Start and end fractions of the mirror-to-BS2 leg covered by each stage.
_MIRROR_TO_BS2_SPANS = {
    AnimationStage.DUAL_PATH_TO_PHASE: (0.0, PHASE_PLATE_FRACTION),
    AnimationStage.DUAL_PATH_TO_OBJECT: (PHASE_PLATE_FRACTION, OBJECT_FRACTION),
    AnimationStage.DUAL_PATH_TO_BS2: (OBJECT_FRACTION, 1.0),
}


def packet_positions(
    stage: AnimationStage,
    progress: float,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Return the upper and lower packet centers for a two-path stage."""
    if stage is AnimationStage.DUAL_PATH_TO_MIRRORS:
        return _lerp(BS1, UPPER_MIRROR, progress), _lerp(BS1, LOWER_MIRROR, progress)
    if stage in _MIRROR_TO_BS2_SPANS:
        start, end = _MIRROR_TO_BS2_SPANS[stage]
        fraction = start + (end - start) * progress
        return (
            _lerp(UPPER_MIRROR, BS2, fraction),
            _lerp(LOWER_MIRROR, BS2, fraction),
        )
    if stage is AnimationStage.BS2_TO_DETECTOR:
        return _lerp(BS2, D0, progress), _lerp(BS2, D1, progress)
    return None


def _draw_animation(surface: pygame.Surface, state: PygameAppState) -> None:
    stage = state.animation.stage
    if stage is AnimationStage.IDLE:
        return
    duration = STAGE_DURATIONS[stage]
    progress = max(0.0, min(1.0, state.animation.elapsed_seconds / duration))
    layer = pygame.Surface(WINDOW_SIZE, pygame.SRCALPHA)

    positions = packet_positions(stage, progress)
    if stage is AnimationStage.SOURCE_TO_BS1:
        _packet(layer, _lerp(SOURCE, BS1, progress), 255)
    elif positions is not None:
        _packet(layer, positions[0], state.path_packets.upper_alpha)
        _packet(layer, positions[1], state.path_packets.lower_alpha)
    elif stage is AnimationStage.ABSORPTION:
        _flash(layer, OBJECT_POINT, _RED, progress)
    else:
        target = D0 if state.animation.detected_at == "D0" else D1
        _flash(layer, target, _GREEN, progress)
    surface.blit(layer, (0, 0))


def _flash(
    layer: pygame.Surface,
    center: tuple[int, int],
    color: tuple[int, int, int],
    progress: float,
) -> None:
    alpha = max(0, 210 - round(160 * progress))
    pygame.draw.circle(layer, (*color, alpha), center, 19 + round(13 * progress), 3)


def _packet(
    layer: pygame.Surface,
    position: tuple[int, int],
    alpha: int,
) -> None:
    if alpha <= 0:
        return
    pygame.draw.circle(layer, (*_CYAN, alpha // 4), position, 15)
    pygame.draw.circle(layer, (*_CYAN, alpha), position, 8)
    pygame.draw.circle(layer, (235, 253, 255, alpha), position, 3)


def _draw_inspector(
    surface: pygame.Surface,
    state: PygameAppState,
    fonts: FontSet,
) -> None:
    panel = pygame.Rect(1012, 128, 250, 482)
    pygame.draw.rect(surface, _PANEL, panel, border_radius=10)
    pygame.draw.rect(surface, _BORDER, panel, 1, border_radius=10)
    _text(surface, fonts.heading, "Photon state", (1030, 145), _TEXT)
    _text(surface, fonts.small, current_state_label(state), (1030, 177), _CYAN)

    vector = current_state_vector(state)
    if vector is None:
        _text(surface, fonts.body, "No photon left to describe", (1030, 212), _TEXT)
    else:
        # Beyond BS2 (and when idle) the two entries are the detector ports.
        at_output = state.animation.stage in {
            AnimationStage.IDLE,
            AnimationStage.BS2_TO_DETECTOR,
        }
        names = ("to D0", "to D1") if at_output else ("upper", "lower")
        for name, amplitude, y in zip(names, vector, (208, 234), strict=True):
            _text(surface, fonts.small, name, (1030, y + 1), _MUTED)
            _text(surface, fonts.mono, _format_complex(amplitude), (1078, y), _TEXT)

    _text(surface, fonts.small, "Outcome probabilities", (1030, 276), _MUTED)
    y = 298
    for label, probability in _outcome_rows(state):
        _probability_bar(surface, fonts, label, probability, y)
        y += 42

    assessment = state.assessment
    if assessment is not None:
        efficiency = (
            "undefined"
            if assessment.efficiency is None
            else f"{assessment.efficiency:.4f}"
        )
        leak = _format_probability(assessment.false_positive_probability)
        _text(surface, fonts.small, "Interaction-free efficiency", (1030, 430), _MUTED)
        _text(surface, fonts.body, efficiency, (1030, 446), _TEXT)
        _text(surface, fonts.small, "D0 rate with an empty arm", (1030, 474), _MUTED)
        _text(
            surface,
            fonts.body,
            leak,
            (1030, 490),
            _TEXT if assessment.dark_port_calibrated else _AMBER,
        )

    click = state.last_click or "--"
    _text(surface, fonts.small, "Last single photon", (1030, 530), _MUTED)
    click_color = {"--": _TEXT, "ABSORBED": _RED}.get(click, _GREEN)
    _text(surface, fonts.heading, click, (1030, 548), click_color)
    _text(surface, fonts.small, outcome_verdict(state), (1030, 578), _TEXT)


def _outcome_rows(state: PygameAppState) -> tuple[tuple[str, float], ...]:
    """Read the engine probabilities for the configuration on the bench."""
    if state.object_experiment is not None:
        return tuple(state.object_experiment.outcome_probabilities.items())
    return (
        ("D0", state.experiment.detector_probabilities["D0"]),
        ("D1", state.experiment.detector_probabilities["D1"]),
    )


def _probability_bar(
    surface: pygame.Surface,
    fonts: FontSet,
    outcome: str,
    probability: float,
    y: int,
) -> None:
    _text(
        surface,
        fonts.body,
        f"{outcome}  {_format_probability(probability)}",
        (1030, y),
        _TEXT,
    )
    track = pygame.Rect(1030, y + 22, 200, 6)
    pygame.draw.rect(surface, _BORDER, track, border_radius=3)
    fill = pygame.Rect(track.x, track.y, round(track.width * probability), track.height)
    color = _RED if outcome == "ABSORBED" else _CYAN_DIM
    pygame.draw.rect(surface, color, fill, border_radius=3)


def _draw_statistics(
    surface: pygame.Surface,
    state: PygameAppState,
    fonts: FontSet,
) -> None:
    panel = pygame.Rect(18, 626, 1244, 156)
    pygame.draw.rect(surface, _PANEL, panel, border_radius=10)
    pygame.draw.rect(surface, _BORDER, panel, 1, border_radius=10)
    _text(surface, fonts.heading, "Batch experiment", (36, 640), _TEXT)

    result = state.batch_result
    headings = (
        "Outcome",
        "Theory",
        "Observed count",
        "Observed frequency",
        "Absolute error",
    )
    columns = (36, 155, 275, 430, 625)
    for heading, x in zip(headings, columns, strict=True):
        _text(surface, fonts.small, heading, (x, 670), _MUTED)

    for row, (outcome, theory) in enumerate(_outcome_rows(state)):
        y = 693 + row * 27
        observed = (
            ("--", "--", "--")
            if result is None
            else (
                f"{result.counts[outcome]:,}",
                f"{result.observed_frequencies[outcome]:.4f}",
                f"{result.absolute_errors[outcome]:.4f}",
            )
        )
        values = (outcome, _format_probability(theory), *observed)
        for value, x in zip(values, columns, strict=True):
            _text(surface, fonts.body, value, (x, y), _TEXT)

    _text(surface, fonts.small, "Status", (805, 670), _MUTED)
    _text(surface, fonts.body, state.status, (805, 693), _TEXT)
    _text(
        surface,
        fonts.small,
        "Single-photon clicks are not added to batch counts.",
        (805, 722),
        _MUTED,
    )
    observed_efficiency = getattr(result, "observed_efficiency", None)
    if observed_efficiency is not None:
        _text(
            surface,
            fonts.body,
            f"Observed interaction-free efficiency  {observed_efficiency:.4f} "
            f"+/- {result.efficiency_standard_error:.4f}",
            (805, 747),
            _TEXT,
        )


def _format_probability(probability: float) -> str:
    """Keep small but real probabilities distinguishable from exactly zero."""
    if probability == 0.0:
        return "0"
    if 0.0 < probability < 5e-4:
        return f"{probability:.2e}"
    return f"{probability:.4f}"


def _format_complex(value: complex) -> str:
    sign = "+" if value.imag >= 0.0 else "-"
    return f"{value.real: .3f} {sign} {abs(value.imag):.3f}i"


def _component_label(
    surface: pygame.Surface,
    fonts: FontSet,
    label: str,
    position: tuple[int, int],
    color: tuple[int, int, int] = _MUTED,
) -> None:
    _text(surface, fonts.small, label, position, color)


def _text(
    surface: pygame.Surface,
    font: pygame.font.Font,
    value: str,
    position: tuple[int, int],
    color: tuple[int, int, int],
) -> None:
    surface.blit(font.render(value, True, color), position)


__all__ = [
    "ANIMATE_BUTTON_RECT",
    "DARK_PORT_BUTTON_RECT",
    "FontSet",
    "OBJECT_BUTTON_RECT",
    "OBJECT_POINT",
    "PHASE_POINT",
    "PHASE_PRESETS",
    "PHASE_SLIDER_RECT",
    "PHOTON_INPUT_RECT",
    "R1_SLIDER_RECT",
    "R2_SLIDER_RECT",
    "RESET_BUTTON_RECT",
    "RUN_BUTTON_RECT",
    "WINDOW_SIZE",
    "create_fonts",
    "packet_positions",
    "render_frame",
    "slider_value_from_x",
]
