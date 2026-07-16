"""Tests for figures built exclusively from precomputed result objects."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from quantum_counterfactuality.experiments.mach_zehnder import scan_phases
from quantum_counterfactuality.simulation.monte_carlo import run_trials
from quantum_counterfactuality.visualization import probability_plots
from quantum_counterfactuality.visualization.probability_plots import (
    convergence_figure,
    phase_scan_figure,
    probability_comparison_figure,
    save_figure,
)


def test_visualization_module_does_not_import_physics_calculators() -> None:
    """The plotting layer cannot call deterministic experiment calculations."""
    source = inspect.getsource(probability_plots)
    tree = ast.parse(source)
    imported_names = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }

    assert {
        "simulate_mach_zehnder",
        "theoretical_probabilities",
        "scan_phases",
        "run_trials",
    }.isdisjoint(imported_names)


def test_phase_scan_figure_uses_supplied_result() -> None:
    """The displayed curves exactly equal supplied precomputed arrays."""
    scan = scan_phases(np.linspace(0.0, 2.0 * np.pi, 9))

    figure = phase_scan_figure(scan)
    axes = figure.axes[0]

    assert len(axes.lines) == 2
    np.testing.assert_array_equal(axes.lines[0].get_xdata(), scan.phases)
    np.testing.assert_array_equal(axes.lines[0].get_ydata(), scan.d0_probabilities)
    np.testing.assert_array_equal(axes.lines[1].get_ydata(), scan.d1_probabilities)
    assert "Phase" in axes.get_xlabel()
    assert "probability" in axes.get_ylabel().lower()
    assert axes.get_title()
    assert axes.get_legend() is not None
    assert not scan.d0_probabilities.flags.writeable
    plt.close(figure)


def test_probability_comparison_figure_uses_supplied_statistics() -> None:
    """Theory and observation bars are read from one Monte Carlo result."""
    result = run_trials(100, phase=np.pi / 3, seed=1)

    figure = probability_comparison_figure(result)
    axes = figure.axes[0]
    bar_heights = [patch.get_height() for patch in axes.patches]

    assert bar_heights == pytest.approx(
        [
            result.theoretical_probabilities["D0"],
            result.theoretical_probabilities["D1"],
            result.observed_frequencies["D0"],
            result.observed_frequencies["D1"],
        ]
    )
    assert axes.get_legend() is not None
    plt.close(figure)


def test_convergence_figure_uses_supplied_results_and_log_count_axis() -> None:
    """The convergence plot displays theory, observation, and absolute error."""
    rng = np.random.default_rng(12)
    results = [
        run_trials(count, phase=np.pi / 3, rng=rng)
        for count in (10, 100, 1_000, 10_000)
    ]

    figure = convergence_figure(results, detector="D0")
    axes = figure.axes[0]

    assert axes.get_xscale() == "log"
    assert len(axes.lines) == 3
    np.testing.assert_array_equal(
        axes.lines[0].get_xdata(),
        np.array([result.n_trials for result in results]),
    )
    np.testing.assert_allclose(
        axes.lines[1].get_ydata(),
        np.array([result.observed_frequencies["D0"] for result in results]),
    )
    np.testing.assert_allclose(
        axes.lines[2].get_ydata(),
        np.array([result.absolute_errors["D0"] for result in results]),
    )
    plt.close(figure)


@pytest.mark.parametrize("detector", ["dark", "D2", "d0"])
def test_convergence_figure_rejects_unknown_detector(detector: str) -> None:
    """Only the two declared detector labels are accepted."""
    result = run_trials(10, seed=1)
    with pytest.raises(ValueError, match="D0 or D1"):
        convergence_figure([result], detector=detector)  # type: ignore[arg-type]


def test_convergence_figure_rejects_empty_results() -> None:
    """At least one precomputed simulation is needed for a plot."""
    with pytest.raises(ValueError, match="at least one"):
        convergence_figure([], detector="D0")


def test_save_figure_creates_parent_directory(tmp_path: Path) -> None:
    """Saving a prepared figure creates directories without changing physics."""
    figure = phase_scan_figure(scan_phases([0.0, np.pi]))
    destination = tmp_path / "nested" / "fringe.png"

    returned = save_figure(figure, destination)

    assert returned == destination
    assert destination.is_file()
    assert destination.stat().st_size > 0
    plt.close(figure)
