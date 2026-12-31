"""Matplotlib figures for Phase 4, rendered solely from precomputed results."""

from __future__ import annotations

from typing import Final, Mapping, Sequence

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter

from quantum_counterfactuality.analysis.noisy_interaction_free import NoisyScan
from quantum_counterfactuality.analysis.zeno import ZenoOptimum
from quantum_counterfactuality.experiments.zeno import ZenoHistory
from quantum_counterfactuality.visualization.chart_style import (
    BLUE,
    INK,
    MUTED,
    ORANGE,
    SERIES,
    add_caption,
    draw_dots,
    draw_reference,
    style_axes,
)

_PERCENT: Final = PercentFormatter(1.0, decimals=0)
_COUNT: Final = FuncFormatter(lambda value, _: f"{value:,.10g}")
_ODDS: Final = FuncFormatter(lambda value, _: f"×{value:,.10g}")
_X_LABEL: Final = "Number of beam splitters N"


def zeno_principle_figure(
    empty: ZenoHistory,
    present: ZenoHistory,
    ideal: NoisyScan,
) -> Figure:
    """Show the frozen photon, and the efficiency that it makes possible."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    draw_history(left, empty, present)

    right.plot(ideal.values, ideal.efficiency, color=BLUE, linewidth=2)
    draw_dots(right, ideal.values[:1], ideal.efficiency[:1], BLUE)
    _count_axis(right, ideal.values, "Ideal efficiency approaches 100%")
    draw_reference(right, 0.5)
    right.text(
        ideal.values[-1], 0.52, "Single-pass limit 50%", color=MUTED, ha="right"
    )
    right.annotate(
        "Phase 2, balanced",
        (ideal.values[0], ideal.efficiency[0]),
        xytext=(10, -4),
        textcoords="offset points",
        color=INK,
    )
    right.set_ylabel("Interaction-free efficiency", color=MUTED)
    right.set_ylim(0.0, 1.02)
    right.yaxis.set_major_formatter(_PERCENT)
    add_caption(
        figure, f"Left: N = {empty.beam_splitters}. No imperfections in either panel."
    )
    return figure


def draw_history(axes: Axes, empty: ZenoHistory, present: ZenoHistory) -> None:
    """Draw how likely the photon still is in its starting arm."""
    steps = np.arange(empty.beam_splitters + 1)
    for history, color, label in (
        (present, BLUE, "Object in the lower arm"),
        (empty, ORANGE, "Lower arm empty"),
    ):
        axes.plot(steps, history.upper, color=color, linewidth=2, label=label)
    style_axes(axes, "An object freezes the photon in its arm", "Beam splitters passed")
    axes.set_ylabel("Chance of being in the upper arm", color=MUTED)
    axes.set_xlim(0, empty.beam_splitters)
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.set_ylim(0.0, 1.02)
    axes.yaxis.set_major_formatter(_PERCENT)
    axes.legend(frameon=False, labelcolor=INK, loc="lower left")


def zeno_history_figure(empty: ZenoHistory, present: ZenoHistory) -> Figure:
    """Draw one photon's history on its own."""
    figure, axes = plt.subplots(figsize=(7.2, 4.0))
    draw_history(axes, empty, present)
    figure.tight_layout()
    return figure


def zeno_loss_figure(
    by_loss: Mapping[str, NoisyScan],
    optima: Mapping[str, ZenoOptimum | None],
    losses: Sequence[float],
    best_counts: Sequence[int],
    estimated_counts: Sequence[float],
) -> Figure:
    """Show the optimum that loss creates and how it moves."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    _draw_scans(left, by_loss, "efficiency")
    for (label, optimum), color in zip(optima.items(), SERIES, strict=False):
        if optimum is not None:
            draw_dots(
                left,
                [optimum.beam_splitters],
                [optimum.assessment.efficiency],
                color,
            )
    first = next(iter(by_loss.values())).values
    _count_axis(left, first, "Loss makes too many passes harmful")
    left.set_ylabel("Interaction-free efficiency", color=MUTED)
    left.set_ylim(0.0, 1.02)
    left.yaxis.set_major_formatter(_PERCENT)
    left.legend(
        frameon=False,
        labelcolor=INK,
        title="Loss per pass",
        loc="lower left",
        ncols=2,
    )

    right.plot(
        losses, estimated_counts, color=ORANGE, linewidth=2, label="Estimate 1.59 / loss"
    )
    draw_dots(right, losses, best_counts, BLUE)
    right.plot([], [], "o", color=BLUE, label="Exact optimum")
    style_axes(right, "The best number of passes", "Loss per pass")
    right.set_xscale("log")
    right.set_yscale("log")
    right.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.10g}"))
    right.yaxis.set_major_formatter(_COUNT)
    right.set_ylabel("Most efficient N", color=MUTED)
    right.legend(frameon=False, labelcolor=INK)
    add_caption(
        figure,
        "Equal loss in both arms, no other imperfection. Dots on the left mark each "
        "optimum.",
    )
    return figure


def zeno_evidence_figure(by_dephasing: Mapping[str, NoisyScan]) -> Figure:
    """Show an imperfect interferometer mistaking itself for an object."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    first = next(iter(by_dephasing.values()))
    left.plot(
        first.values, first.success, color=INK, linewidth=2, label="Object present"
    )
    _draw_scans(left, by_dephasing, "false_positive", prefix="Empty, ")
    _count_axis(left, first.values, "Dephasing freezes the photon too")
    left.set_ylabel("Chance that D0 clicks", color=MUTED)
    left.set_ylim(0.0, 1.3)
    left.set_yticks(np.linspace(0.0, 1.0, 6))
    left.yaxis.set_major_formatter(_PERCENT)
    left.legend(frameon=False, labelcolor=INK, loc="upper left", ncols=2)

    _draw_scans(right, by_dephasing, "likelihood_ratio")
    _count_axis(right, first.values, "Beyond a few passes, the evidence fades")
    right.set_yscale("log")
    right.yaxis.set_major_formatter(_ODDS)
    right.set_ylabel("Odds multiplier per D0 click", color=MUTED)
    right.legend(frameon=False, labelcolor=INK)
    add_caption(
        figure,
        "γ is the visibility lost in each pass. No other imperfection. "
        "×1 means that a click carries no information.",
    )
    return figure


def zeno_faint_object_figure(by_absorption: Mapping[str, NoisyScan]) -> Figure:
    """Show repeated passes making a faint object look opaque."""
    figure, axes = plt.subplots(figsize=(7.2, 4.6))
    _draw_scans(axes, by_absorption, "efficiency")
    first = next(iter(by_absorption.values())).values
    _count_axis(axes, first, "Enough passes find even a faint object gently")
    axes.set_ylabel("Interaction-free efficiency", color=MUTED)
    axes.set_ylim(0.0, 1.02)
    axes.yaxis.set_major_formatter(_PERCENT)
    axes.legend(frameon=False, labelcolor=INK, title="Object absorbs per pass")
    add_caption(figure, "Otherwise perfect equipment.")
    return figure


def _draw_scans(
    axes: Axes,
    scans: Mapping[str, NoisyScan],
    field: str,
    *,
    prefix: str = "",
) -> None:
    if len(scans) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} curves can be told apart.")
    for (label, scan), color in zip(scans.items(), SERIES, strict=False):
        axes.plot(
            scan.values,
            getattr(scan, field),
            color=color,
            linewidth=2,
            label=prefix + label,
        )


def _count_axis(axes: Axes, values: Sequence[float], title: str) -> None:
    style_axes(axes, title, _X_LABEL)
    axes.set_xscale("log")
    axes.set_xlim(values[0] * 0.92, values[-1])
    axes.xaxis.set_major_formatter(_COUNT)
