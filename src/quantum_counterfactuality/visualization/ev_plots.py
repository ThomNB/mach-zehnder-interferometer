"""Matplotlib figures for Phase 2, rendered solely from precomputed results."""

from __future__ import annotations

from typing import Final, Sequence

from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from quantum_counterfactuality.analysis.interaction_free import (
    PhaseErrorScan,
    ReflectivityScan,
)
from quantum_counterfactuality.simulation.convergence import ConvergenceStudy
from quantum_counterfactuality.simulation.ev_trials import (
    EVMonteCarloResult,
    OutcomeLabel,
    RepeatedInterrogationResult,
)

_INK: Final = "#191919"
_MUTED: Final = "#666666"
_GRID: Final = "#e7e7e7"
_AXIS: Final = "#c2c2c2"
_BLUE: Final = "#257de0"
_ORANGE: Final = "#f47230"
_AQUA: Final = "#00b894"

OUTCOME_COLORS: Final = {"D0": _BLUE, "ABSORBED": _ORANGE, "D1": _AQUA}
OUTCOME_NAMES: Final = {
    "D0": "D0: found, not absorbed",
    "ABSORBED": "Absorbed",
    "D1": "D1: inconclusive",
}


def reflectivity_tradeoff_figure(
    scan: ReflectivityScan,
    samples: Sequence[EVMonteCarloResult],
    repeated: Sequence[RepeatedInterrogationResult],
) -> Figure:
    """Show outcome probabilities and efficiency along the calibrated line.

    Efficiency dots come from the repeated protocol: near ``R1 = 1`` a fixed
    photon budget leaves so few conclusive photons that its ratio is mostly noise.
    """
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    r1 = scan.first_reflectivities
    sampled_r1 = [sample.first_beam_splitter_reflectivity for sample in samples]

    curves = {"D0": scan.success, "ABSORBED": scan.absorption, "D1": scan.inconclusive}
    for label, curve in curves.items():
        color = OUTCOME_COLORS[label]
        left.plot(r1, curve, color=color, linewidth=2, label=OUTCOME_NAMES[label])
        _dots(
            left,
            sampled_r1,
            [sample.observed_frequencies[label] for sample in samples],
            color,
        )
    _style(left, "What happens to one photon", "First beam splitter reflectivity R1")
    left.set_ylabel("Probability per photon", color=_MUTED)
    left.legend(frameon=False, loc="upper center", labelcolor=_INK)

    right.plot(r1, scan.efficiency, color=_BLUE, linewidth=2)
    resolved = [item for item in repeated if item.interaction_free_fraction is not None]
    _dots(
        right,
        [item.first_beam_splitter_reflectivity for item in resolved],
        [item.interaction_free_fraction for item in resolved],
        _BLUE,
    )
    right.axhline(0.5, color=_MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    right.text(0.0, 0.51, "Single-pass limit 50%", color=_MUTED, va="bottom")
    _style(
        right,
        "Chance of finding the object without absorption",
        "First beam splitter reflectivity R1",
    )
    right.set_ylabel("Interaction-free efficiency", color=_MUTED)
    for axes in (left, right):
        axes.set_xlim(-0.02, 1.02)
        axes.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    left.set_ylim(-0.02, 1.02)
    right.set_ylim(-0.012, 0.6)
    _caption(
        figure,
        "R2 = 1 − R1, φ = 0. Lines: theory. Dots, left: "
        f"{max(sample.n_trials for sample in samples):,} photons each. Dots, right: "
        f"{max(item.n_objects for item in repeated):,} objects each, "
        "probed until one photon is conclusive.",
    )
    return figure


def phase_error_figure(scan: PhaseErrorScan) -> Figure:
    """Show how a phase error turns ``D0`` from proof into mere evidence."""
    prior_colors = (_BLUE, _ORANGE, _AQUA)
    if len(scan.priors) > len(prior_colors):
        raise ValueError("phase_error_figure supports at most three priors.")
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    left.plot(
        scan.phases,
        scan.true_positive,
        color=_BLUE,
        linewidth=2,
        label="Object present",
    )
    left.plot(
        scan.phases,
        scan.false_positive,
        color=_ORANGE,
        linewidth=2,
        label="Arm empty (false alarm)",
    )
    _style(left, "Chance that D0 clicks", "Phase error φ (radians)")
    left.set_ylabel("Probability per photon", color=_MUTED)
    left.legend(frameon=False, labelcolor=_INK)
    left.set_ylim(bottom=0.0)

    for prior, posterior, color in zip(
        scan.priors,
        scan.posteriors,
        prior_colors,
        strict=False,
    ):
        right.plot(
            scan.phases,
            posterior,
            color=color,
            linewidth=2,
            label=f"Prior {prior:.0%}",
        )
    _style(
        right,
        "Confidence that an object is there after a D0 click",
        "Phase error φ (radians)",
    )
    right.set_ylabel("Posterior probability", color=_MUTED)
    right.legend(frameon=False, labelcolor=_INK)
    right.set_ylim(0.0, 1.02)
    for axes in (left, right):
        axes.set_xlim(scan.phases[0], scan.phases[-1])
        axes.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    _caption(
        figure,
        f"R1 = {scan.first_beam_splitter_reflectivity:g}, R2 = 1 − R1. "
        "The right panel is the same for every R1 strictly between 0 and 1.",
    )
    return figure


def replicated_convergence_figure(
    study: ConvergenceStudy,
    outcome: OutcomeLabel = "D0",
) -> Figure:
    """Compare replicated sampling error with the binomial prediction."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    counts = study.photon_counts
    predicted = study.standard_errors[outcome]
    low, high = study.rmse_interval(outcome)

    left.plot(counts, predicted, color=_BLUE, linewidth=2)
    _dots(left, counts, study.rmse[outcome], _BLUE)
    left.set_yscale("log")
    _style(left, "Sampling error shrinks as 1/√N", "Photons per experiment N")
    left.set_ylabel(f"RMS error of the {outcome} frequency", color=_MUTED)

    right.axhline(1.0, color=_MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    right.vlines(counts, low / predicted, high / predicted, color=_BLUE, linewidth=2)
    _dots(right, counts, study.rmse[outcome] / predicted, _BLUE)
    right.set_ylim(0.85, 1.15)
    _style(right, "Measured error ÷ predicted error", "Photons per experiment N")
    right.set_ylabel("Ratio", color=_MUTED)
    for axes in (left, right):
        axes.set_xscale("log")
    _caption(
        figure,
        f"R1 = {study.first_beam_splitter_reflectivity:g}, "
        f"R2 = {study.second_beam_splitter_reflectivity:g}. "
        f"Line: √(p(1−p)/N). Dots: {study.replicates:,} repeated experiments per N, "
        "with 95% intervals on the right.",
    )
    return figure


def ev_outcome_figure(result: EVMonteCarloResult) -> Figure:
    """Compare theory and observation for the three outcomes of one batch."""
    figure, axes = plt.subplots(figsize=(7.2, 3.6))
    labels = ("D0", "D1", "ABSORBED")
    series = (
        ("Theory", result.theoretical_probabilities, _BLUE, -0.19),
        ("Observed", result.observed_frequencies, _ORANGE, 0.19),
    )
    for name, values, color, offset in series:
        positions = [index + offset for index in range(len(labels))]
        heights = [values[label] for label in labels]
        axes.barh(positions, heights, height=0.34, color=color, label=name)
        for position, height in zip(positions, heights, strict=True):
            axes.text(height + 0.01, position, f"{height:.2%}", va="center", color=_INK)
    axes.set_yticks(range(len(labels)), [OUTCOME_NAMES[label] for label in labels])
    axes.invert_yaxis()
    _style(axes, f"Theory and {result.n_trials:,} simulated photons", "")
    axes.grid(axis="y", visible=False)
    axes.set_xlim(0.0, 1.12)
    axes.set_xticks((0.0, 0.25, 0.5, 0.75, 1.0))
    axes.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes.legend(frameon=False, labelcolor=_INK, loc="lower right")
    figure.tight_layout()
    return figure


def _dots(axes: Axes, x: Sequence[float], y: Sequence[float], color: str) -> None:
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


def _style(axes: Axes, title: str, xlabel: str) -> None:
    axes.set_title(title, loc="left", color=_INK, fontsize=12, fontweight="bold")
    axes.set_xlabel(xlabel, color=_MUTED)
    axes.set_axisbelow(True)
    axes.grid(color=_GRID, linewidth=0.8)
    axes.tick_params(colors=_MUTED, length=0, which="both")
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(_AXIS)


def _caption(figure: Figure, text: str) -> None:
    figure.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    figure.text(0.012, 0.015, text, color=_MUTED, fontsize=9)
