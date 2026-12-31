"""Shared colors and axis styling for the Phase 2 and Phase 3 figures."""

from __future__ import annotations

from typing import Final, Sequence

from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

INK: Final = "#191919"
MUTED: Final = "#666666"
GRID: Final = "#e7e7e7"
AXIS: Final = "#c2c2c2"
BLUE: Final = "#257de0"
ORANGE: Final = "#f47230"
AQUA: Final = "#00b894"
YELLOW: Final = "#f2a600"
SERIES: Final = (BLUE, ORANGE, AQUA, YELLOW)
BLUE_RAMP: Final = LinearSegmentedColormap.from_list(
    "blue_ramp",
    ("#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"),
)
RED_GRAY_BLUE: Final = LinearSegmentedColormap.from_list(
    "red_gray_blue",
    ((0.0, "#dc3c3d"), (0.5, "#efefef"), (0.65, "#84b9f3"), (0.8, "#257de0"), (1.0, "#0e3d7e")),
)


def draw_reference(axes: Axes, value: float) -> None:
    """Draw a dashed horizontal reference across the whole plot."""
    axes.axhline(value, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))


def draw_dots(
    axes: Axes,
    x: Sequence[float],
    y: Sequence[float],
    color: str,
) -> None:
    """Draw round markers with a surface-colored ring."""
    axes.plot(
        x,
        y,
        linestyle="none",
        marker="o",
        markersize=7,
        markerfacecolor=color,
        markeredgecolor="white",
        markeredgewidth=1.5,
        zorder=3,
    )


def style_axes(axes: Axes, title: str, xlabel: str) -> None:
    """Apply the quiet grid, left-aligned title, and muted ticks."""
    axes.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    axes.set_xlabel(xlabel, color=MUTED)
    axes.set_axisbelow(True)
    axes.grid(color=GRID, linewidth=0.8)
    axes.tick_params(colors=MUTED, length=0, which="both")
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(AXIS)


def add_caption(figure: Figure, text: str) -> None:
    """Lay out the figure and state its settings underneath."""
    figure.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    figure.text(0.012, 0.015, text, color=MUTED, fontsize=9)
