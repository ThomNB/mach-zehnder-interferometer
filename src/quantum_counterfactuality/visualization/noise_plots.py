"""Matplotlib figures for Phase 3, rendered solely from precomputed results."""

from __future__ import annotations

from typing import Final, Mapping, Sequence

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, PercentFormatter
from numpy.typing import ArrayLike

from quantum_counterfactuality.analysis.noisy_interaction_free import (
    EvidenceMap,
    NoisyScan,
)
from quantum_counterfactuality.simulation.noisy_trials import NoisyMonteCarloResult
from quantum_counterfactuality.simulation.zeno_trials import ZenoMonteCarloResult
from quantum_counterfactuality.visualization.chart_style import (
    AQUA,
    BLUE,
    BLUE_RAMP,
    INK,
    MUTED,
    ORANGE,
    add_caption,
    draw_reference,
    style_axes,
)

_SERIES: Final = (BLUE, ORANGE, AQUA)
_ODDS = FuncFormatter(lambda value, _: f"×{value:,.10g}")
NOISY_OUTCOME_NAMES: Final = {
    "D0": "D0 only",
    "D1": "D1 only",
    "BOTH": "Both detectors",
    "NONE": "No click",
    "ABSORBED": "Absorbed",
}


def evidence_map_figure(evidence: EvidenceMap, caption: str) -> Figure:
    """Contrast a flat efficiency map with a collapsing evidence map."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.9))
    panels = (
        (
            left,
            evidence.efficiency,
            Normalize(0.0, 0.5),
            (),
            PercentFormatter(1.0, decimals=0),
            "Efficiency barely notices the noise",
        ),
        (
            right,
            evidence.likelihood_ratio,
            LogNorm(1.0, 1_000.0),
            (3.0, 10.0, 30.0, 100.0, 300.0),
            _ODDS,
            "Evidence from one D0 click collapses",
        ),
    )
    for axes, grid, norm, levels, formatter, title in panels:
        style_axes(axes, title, "Lost fringe visibility γ")
        axes.grid(visible=False)
        # Scales first: contour labels are placed in display coordinates.
        axes.set_xscale("log")
        axes.set_yscale("log")
        axes.set_xlim(evidence.dephasings[0], evidence.dephasings[-1])
        axes.set_ylim(evidence.dark_counts[0], evidence.dark_counts[-1])
        mesh = axes.pcolormesh(
            evidence.dephasings,
            evidence.dark_counts,
            grid,
            norm=norm,
            cmap=BLUE_RAMP,
            shading="gouraud",
        )
        if levels:
            lines = axes.contour(
                evidence.dephasings,
                evidence.dark_counts,
                grid,
                levels=levels,
                colors="white",
                linewidths=1.2,
            )
            axes.clabel(lines, fmt=lambda value: f"×{value:g}", fontsize=9)
        axes.set_ylabel("Dark counts per photon window", color=MUTED)
        bar = figure.colorbar(mesh, ax=axes, format=formatter, pad=0.02)
        bar.outline.set_visible(False)
        bar.ax.tick_params(colors=MUTED, length=0, which="both")
    add_caption(figure, caption)
    return figure


def noisy_reflectivity_figure(
    by_detection: Mapping[str, NoisyScan],
    by_dark_counts: Mapping[str, NoisyScan],
    caption: str,
) -> Figure:
    """Show why imperfect detectors forbid the high-efficiency corner.

    Both axes show ``1 - R1`` on a reversed logarithmic scale, because everything
    interesting happens as it approaches zero.
    """
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    for axes, scans, field, title in (
        (left, by_detection, "efficiency", "Missed photons lower the efficiency limit"),
        (right, by_dark_counts, "likelihood_ratio", "Dark counts erase the evidence"),
    ):
        style_axes(axes, title, "Chance that the photon enters the object's arm, 1 − R1")
        axes.set_xscale("log")
        for (label, scan), color in zip(scans.items(), _colors(scans), strict=True):
            axes.plot(
                1.0 - scan.values,
                getattr(scan, field),
                color=color,
                linewidth=2,
                label=label,
            )
        first = next(iter(scans.values())).values
        axes.set_xlim(1.0 - first.min(), 1.0 - first.max())
        axes.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.10g}"))
    left.set_ylabel("Interaction-free efficiency", color=MUTED)
    left.set_ylim(0.0, 0.6)
    left.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    draw_reference(left, 0.5)
    left.text(0.45, 0.51, "Ideal limit 50%", color=MUTED, va="bottom")
    left.legend(frameon=False, labelcolor=INK, loc="lower right")
    right.set_ylabel("Odds multiplier per D0 click", color=MUTED)
    right.set_ylim(0.0, 60.0)
    right.yaxis.set_major_formatter(_ODDS)
    right.legend(frameon=False, labelcolor=INK, loc="lower left")
    add_caption(figure, caption)
    return figure


def calibration_figure(
    losses: ArrayLike,
    uncorrected_leak: ArrayLike,
    recalibrated_leak: ArrayLike,
    dephasings: ArrayLike,
    calibrated_ratio: ArrayLike,
    best_ratio: ArrayLike,
    caption: str,
) -> Figure:
    """Show which imperfection a better beam splitter can and cannot undo."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    left.plot(losses, uncorrected_leak, color=ORANGE, linewidth=2, label="R2 = 1 − R1")
    left.plot(
        losses, recalibrated_leak, color=BLUE, linewidth=2, label="R2 recalibrated"
    )
    style_axes(left, "Unequal loss can be tuned away", "Loss in the lower arm")
    left.set_ylabel("False-alarm rate at D0", color=MUTED)
    left.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    left.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    left.legend(frameon=False, labelcolor=INK)

    right.plot(
        dephasings, calibrated_ratio, color=ORANGE, linewidth=2, label="R2 = 1 − R1"
    )
    right.plot(
        dephasings, best_ratio, color=BLUE, linewidth=2, label="Best possible R2"
    )
    style_axes(right, "Dephasing cannot", "Lost fringe visibility γ")
    right.set_ylabel("Odds multiplier per D0 click", color=MUTED)
    right.set_yscale("log")
    right.yaxis.set_major_formatter(_ODDS)
    right.legend(frameon=False, labelcolor=INK)
    for axes, values in ((left, losses), (right, dephasings)):
        axes.set_xlim(0.0, np.max(values))
    add_caption(figure, caption)
    return figure


def object_absorption_figure(
    by_reflectivity: Mapping[str, NoisyScan],
    caption: str,
) -> Figure:
    """Show how the method degrades for semi-transparent objects."""
    figure, axes = plt.subplots(figsize=(7.2, 4.6))
    for (label, scan), color in zip(
        by_reflectivity.items(), _colors(by_reflectivity), strict=True
    ):
        axes.plot(scan.values, scan.efficiency, color=color, linewidth=2, label=label)
    style_axes(axes, "Faint objects cannot be found gently", "Object absorption")
    axes.set_ylabel("Interaction-free efficiency", color=MUTED)
    axes.set_xlim(0.0, 1.0)
    axes.set_ylim(0.0, 0.52)
    axes.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes.legend(frameon=False, labelcolor=INK)
    add_caption(figure, caption)
    return figure


def noisy_outcome_figure(
    present: NoisyMonteCarloResult | ZenoMonteCarloResult,
    empty: NoisyMonteCarloResult | ZenoMonteCarloResult,
) -> Figure:
    """Compare simulated records with the object in place and with an empty arm."""
    figure, axes = plt.subplots(figsize=(7.2, 4.4))
    labels = tuple(NOISY_OUTCOME_NAMES)
    for name, result, color, offset in (
        ("Object present", present, BLUE, -0.19),
        ("Arm empty", empty, ORANGE, 0.19),
    ):
        positions = [index + offset for index in range(len(labels))]
        widths = [result.observed_frequencies[label] for label in labels]
        axes.barh(positions, widths, height=0.34, color=color, label=name)
        for position, width in zip(positions, widths, strict=True):
            axes.text(width + 0.01, position, f"{width:.2%}", va="center", color=INK)
    axes.set_yticks(
        range(len(labels)), [NOISY_OUTCOME_NAMES[label] for label in labels]
    )
    axes.invert_yaxis()
    style_axes(axes, f"Records from {present.n_trials:,} simulated photons each", "")
    axes.grid(axis="y", visible=False)
    axes.set_xlim(0.0, 1.12)
    axes.set_xticks((0.0, 0.25, 0.5, 0.75, 1.0))
    axes.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes.legend(frameon=False, labelcolor=INK, loc="lower right")
    figure.tight_layout()
    return figure


def _colors(series: Mapping[str, NoisyScan]) -> Sequence[str]:
    if len(series) > len(_SERIES):
        raise ValueError(f"at most {len(_SERIES)} curves can be told apart.")
    return _SERIES[: len(series)]
