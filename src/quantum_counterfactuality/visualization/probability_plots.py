"""Matplotlib figures rendered solely from precomputed result dataclasses."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from quantum_counterfactuality.experiments.mach_zehnder import PhaseScanResult
from quantum_counterfactuality.simulation.monte_carlo import (
    DetectorLabel,
    MonteCarloResult,
)


def phase_scan_figure(result: PhaseScanResult) -> Figure:
    """Create complementary `D0`/`D1` fringe curves from a phase-scan result."""
    figure, axes = plt.subplots(figsize=(8.0, 4.8))
    axes.plot(result.phases, result.d0_probabilities, label="D0")
    axes.plot(result.phases, result.d1_probabilities, label="D1")
    axes.set_xlabel("Phase φ (radians)")
    axes.set_ylabel("Detection probability")
    axes.set_ylim(-0.02, 1.02)
    axes.set_title("Ideal Mach–Zehnder interference fringe")
    axes.legend()
    axes.grid(alpha=0.25)
    figure.tight_layout()
    return figure


def probability_comparison_figure(result: MonteCarloResult) -> Figure:
    """Create a detector-wise bar chart of supplied theory and observation."""
    detectors = ("D0", "D1")
    positions = (0.0, 1.0)
    width = 0.36
    theoretical = [result.theoretical_probabilities[label] for label in detectors]
    observed = [result.observed_frequencies[label] for label in detectors]

    figure, axes = plt.subplots(figsize=(6.4, 4.5))
    axes.bar(
        [position - width / 2 for position in positions],
        theoretical,
        width,
        label="Theoretical",
    )
    axes.bar(
        [position + width / 2 for position in positions],
        observed,
        width,
        label="Observed",
    )
    axes.set_xticks(positions, detectors)
    axes.set_ylabel("Detection probability / frequency")
    axes.set_ylim(0.0, 1.05)
    axes.set_title(f"Theory vs Monte Carlo ({result.n_trials:,} photons)")
    axes.legend()
    figure.tight_layout()
    return figure


def convergence_figure(
    results: Sequence[MonteCarloResult],
    detector: DetectorLabel = "D0",
) -> Figure:
    """Create theory, observation, and absolute-error curves versus photon count."""
    if detector not in {"D0", "D1"}:
        raise ValueError("detector must be D0 or D1.")
    if not results:
        raise ValueError("results must contain at least one MonteCarloResult.")

    photon_counts = [result.n_trials for result in results]
    theoretical = [result.theoretical_probabilities[detector] for result in results]
    observed = [result.observed_frequencies[detector] for result in results]
    absolute_errors = [result.absolute_errors[detector] for result in results]

    figure, axes = plt.subplots(figsize=(8.0, 4.8))
    axes.plot(photon_counts, theoretical, marker="o", label=f"Theoretical {detector}")
    axes.plot(photon_counts, observed, marker="o", label=f"Observed {detector}")
    axes.plot(photon_counts, absolute_errors, marker="o", label="Absolute error")
    axes.set_xscale("log")
    axes.set_xlabel("Photon count")
    axes.set_ylabel("Probability / absolute error")
    axes.set_title(f"Monte Carlo convergence at {detector}")
    axes.legend()
    axes.grid(alpha=0.25)
    figure.tight_layout()
    return figure


def save_figure(figure: Figure, output_path: str | Path) -> Path:
    """Save a prepared figure, creating its parent directory if necessary."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    return destination

