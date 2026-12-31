"""Matplotlib figures for Phase 5, rendered solely from precomputed results."""

from __future__ import annotations

from typing import Final, Mapping, Sequence

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, PercentFormatter
from numpy.typing import ArrayLike

from quantum_counterfactuality.analysis.comparison import SchemeMap, SchemeOptimum
from quantum_counterfactuality.simulation.sequential import SequentialResult
from quantum_counterfactuality.visualization.chart_style import (
    AQUA,
    BLUE,
    INK,
    MUTED,
    ORANGE,
    RED_GRAY_BLUE,
    SERIES,
    add_caption,
    draw_dots,
    style_axes,
)

SCHEME_NAMES: Final = {
    "direct": "Direct light",
    "single_pass": "Single-pass interferometer",
    "zeno": "Quantum Zeno",
}
SCHEME_COLORS: Final = {"direct": AQUA, "single_pass": ORANGE, "zeno": BLUE}
_PLAIN: Final = FuncFormatter(lambda value, _: f"{value:,.10g}")
_ERROR: Final = FuncFormatter(lambda value, _: f"{100 * value:.10f}".rstrip("0").rstrip(".") + "%")


def certainty_figure(
    optima: Mapping[str, SchemeOptimum],
    runs: Mapping[str, Sequence[SequentialResult]],
    caption: str,
) -> Figure:
    """Show the cost of certainty for the object and for the light source."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    for scheme, optimum in optima.items():
        color = SCHEME_COLORS[scheme]
        errors = [run.error for run in runs[scheme]]
        curve = np.geomspace(max(errors), min(errors), 60)
        for axes, bound, field in (
            (left, optimum.least_dose, "mean_absorbed"),
            (right, optimum.least_photons, "mean_photons"),
        ):
            axes.plot(
                curve,
                [bound(error) for error in curve],
                color=color,
                linewidth=2,
                label=SCHEME_NAMES[scheme],
            )
            draw_dots(axes, errors, [getattr(run, field) for run in runs[scheme]], color)
    for axes, title, ylabel in (
        (left, "What the object suffers", "Photons absorbed by the object"),
        (right, "What the light source pays", "Photons sent"),
    ):
        style_axes(axes, title, "Allowed chance of a wrong verdict")
        axes.set_xscale("log")
        axes.set_yscale("log")
        axes.invert_xaxis()
        axes.xaxis.set_major_formatter(_ERROR)
        axes.yaxis.set_major_formatter(_PLAIN)
        axes.set_ylabel(ylabel, color=MUTED)
    handles, labels = left.get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        frameon=False,
        labelcolor=INK,
        ncols=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.06),
    )
    add_caption(figure, caption)
    return figure


def advantage_map_figure(schemes: SchemeMap, caption: str) -> Figure:
    """Map how much gentler the Zeno scheme is than each alternative."""
    figure, panels = plt.subplots(1, 2, figsize=(11.0, 4.9), layout="constrained")
    for axes, other, title in zip(
        panels,
        (schemes.direct, schemes.single_pass),
        ("Zeno against direct light", "Zeno against a single pass"),
        strict=True,
    ):
        style_axes(axes, title, "Loss per pass")
        axes.grid(visible=False)
        axes.set_xscale("log")
        axes.set_yscale("log")
        axes.set_xlim(schemes.losses[0], schemes.losses[-1])
        axes.set_ylim(schemes.dephasings[0], schemes.dephasings[-1])
        axes.xaxis.set_major_formatter(_PLAIN)
        axes.yaxis.set_major_formatter(_PLAIN)
        axes.set_ylabel("Visibility lost per pass γ", color=MUTED)
        ratio = np.log10(other / schemes.zeno)
        mesh = axes.pcolormesh(
            schemes.losses,
            schemes.dephasings,
            ratio,
            norm=TwoSlopeNorm(0.0, vmin=-0.5, vmax=2.0),
            cmap=RED_GRAY_BLUE,
            shading="gouraud",
        )
        for levels, color, width in (((3.0, 10.0, 30.0), "white", 1.2), ((1.0,), INK, 2)):
            shown = [level for level in levels if ratio.min() < np.log10(level) < ratio.max()]
            if shown:
                lines = axes.contour(
                    schemes.losses,
                    schemes.dephasings,
                    ratio,
                    levels=np.log10(shown),
                    colors=color,
                    linewidths=width,
                )
                axes.clabel(lines, fmt=lambda value: f"×{10**value:.0f}", fontsize=9)
    bar = figure.colorbar(
        mesh,
        ax=panels,
        ticks=np.log10([1 / 3, 1, 3, 10, 30, 100]),
        format=FuncFormatter(lambda value, _: f"×{10**value:.3g}"),
        pad=0.02,
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=MUTED, length=0, which="both")
    bar.set_label("Times fewer photons absorbed", color=MUTED)
    figure.supxlabel(caption, x=0.01, ha="left", color=MUTED, fontsize=9)
    return figure


def object_transparency_figure(
    absorptions: ArrayLike,
    optima: Mapping[str, Sequence[SchemeOptimum]],
    gains: Mapping[str, tuple[ArrayLike, ArrayLike]],
    caption: str,
) -> Figure:
    """Show when a semi-transparent object still leaves a quantum advantage.

    ``gains`` maps an equipment label to the object absorption in units of the
    loss per pass, and to how many times gentler the Zeno scheme is than direct
    light.
    """
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    for scheme, results in optima.items():
        left.plot(
            absorptions,
            [optimum.dose_per_decade for optimum in results],
            color=SCHEME_COLORS[scheme],
            linewidth=2,
            label=SCHEME_NAMES[scheme],
        )
    style_axes(left, "Faint objects narrow the gap", "Object absorption per pass")
    left.set_xscale("log")
    left.set_yscale("log")
    left.xaxis.set_major_formatter(PercentFormatter(1.0))
    left.yaxis.set_major_formatter(_PLAIN)
    left.set_ylabel("Absorbed photons per factor of 10 in certainty", color=MUTED)
    left.legend(frameon=False, labelcolor=INK)

    for (label, (relative, gain)), color in zip(gains.items(), SERIES, strict=False):
        right.plot(relative, gain, color=color, linewidth=2, label=label)
    style_axes(
        right,
        "What counts is object against optics",
        "Object absorption ÷ loss per pass",
    )
    right.set_xscale("log")
    right.set_yscale("log")
    right.xaxis.set_major_formatter(_PLAIN)
    right.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"×{value:,.10g}"))
    right.set_ylabel("Zeno gentler than direct light by", color=MUTED)
    right.legend(frameon=False, labelcolor=INK, title="Loss per pass")
    add_caption(figure, caption)
    return figure


def scheme_cost_figure(optima: Mapping[str, SchemeOptimum], error: float) -> Figure:
    """Compare the least dose of every scheme at one certainty."""
    figure, axes = plt.subplots(figsize=(7.2, 2.8))
    names = [SCHEME_NAMES[scheme] for scheme in optima]
    doses = np.array([optimum.least_dose(error) for optimum in optima.values()])
    # A scheme that can never be certain has no bar, only its label.
    widths = np.where(np.isfinite(doses), doses, 0.0)
    axes.barh(names, widths, height=0.45, color=BLUE)
    span = widths.max() or 1.0
    for index, (dose, width) in enumerate(zip(doses, widths, strict=True)):
        text = f"{dose:.3g}" if np.isfinite(dose) else "never certain"
        axes.text(width + 0.01 * span, index, text, va="center", color=INK)
    axes.invert_yaxis()
    style_axes(axes, f"Photons the object absorbs for {1 - error:.4g} certainty", "")
    axes.grid(axis="y", visible=False)
    axes.set_xlim(0.0, 1.15 * span)
    figure.tight_layout()
    return figure
