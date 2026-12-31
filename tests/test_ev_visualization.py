"""Phase 2 figures, the convergence study, and analysis artifacts."""

from __future__ import annotations

import ast
import csv
import inspect
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from quantum_counterfactuality.analysis.interaction_free import (
    scan_dark_port_reflectivity,
    scan_phase_error,
)
from quantum_counterfactuality.simulation.convergence import run_convergence_study
from quantum_counterfactuality.simulation.ev_trials import (
    run_ev_trials,
    run_repeated_interrogation,
)
from quantum_counterfactuality.visualization import (
    comparison_plots,
    ev_plots,
    noise_plots,
    zeno_plots,
)
from scripts.run_phase_2_analysis import run_analysis


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize("module", [ev_plots, noise_plots, zeno_plots, comparison_plots])
def test_plot_modules_only_import_result_types_from_the_engine(module) -> None:
    """Figures may name result classes but never an engine function."""
    imported = {
        alias.name
        for node in ast.walk(ast.parse(inspect.getsource(module)))
        if isinstance(node, ast.ImportFrom)
        and (node.module or "").startswith("quantum_counterfactuality")
        and "visualization" not in node.module
        for alias in node.names
    }

    assert imported
    assert all(name[0].isupper() for name in imported)


def test_tradeoff_figure_draws_supplied_curves() -> None:
    scan = scan_dark_port_reflectivity(np.linspace(0.0, 1.0, 11))
    optics = {"first_reflectivity": 0.5, "second_reflectivity": 0.5}

    figure = ev_plots.reflectivity_tradeoff_figure(
        scan,
        [run_ev_trials(100, seed=1, **optics)],
        [run_repeated_interrogation(100, seed=1, **optics)],
    )
    left, right = figure.axes

    np.testing.assert_array_equal(left.lines[0].get_ydata(), scan.success)
    np.testing.assert_array_equal(right.lines[0].get_ydata(), scan.efficiency)


def test_phase_error_figure_draws_one_curve_per_prior() -> None:
    scan = scan_phase_error([0.0, 0.1, 0.2], priors=[0.5, 0.1])

    _, right = ev_plots.phase_error_figure(scan).axes

    assert len(right.lines) == 2
    np.testing.assert_array_equal(right.lines[1].get_ydata(), scan.posteriors[1])


def test_outcome_figure_draws_theory_and_observation() -> None:
    result = run_ev_trials(100, seed=3)

    axes = ev_plots.ev_outcome_figure(result).axes[0]

    assert [patch.get_width() for patch in axes.patches[:3]] == pytest.approx(
        [result.theoretical_probabilities[key] for key in ("D0", "D1", "ABSORBED")]
    )


def test_replicated_error_follows_the_binomial_prediction() -> None:
    study = run_convergence_study([20, 2_000], replicates=800, seed=8)

    for outcome, predicted in study.standard_errors.items():
        np.testing.assert_allclose(study.rmse[outcome], predicted, rtol=0.13)
        low, high = study.rmse_interval(outcome)
        assert np.all(low < study.rmse[outcome]) and np.all(study.rmse[outcome] < high)
    assert len(ev_plots.replicated_convergence_figure(study).axes) == 2
    with pytest.raises(ValueError):
        study.rmse["D0"][0] = 0.0


def test_convergence_study_needs_a_batch_size() -> None:
    with pytest.raises(ValueError, match="at least one"):
        run_convergence_study([], replicates=10)


def test_analysis_is_reproducible_and_records_its_configuration(tmp_path: Path) -> None:
    first = run_analysis(tmp_path / "first", seed=5)
    second = run_analysis(tmp_path / "second", seed=5)

    for path in (*first.figures, *first.tables, first.metadata):
        assert path.stat().st_size > 0
    for left, right in zip(first.tables, second.tables, strict=True):
        assert left.read_text(encoding="utf-8") == right.read_text(encoding="utf-8")
    metadata = json.loads(first.metadata.read_text(encoding="utf-8"))
    assert metadata["seed"] == 5
    assert metadata["numpy"] == np.__version__


def test_committed_theory_matches_the_current_code(tmp_path: Path) -> None:
    """Published theory cannot drift from the engine that claims to make it.

    Sampled columns are skipped: NumPy may change its random streams by version.
    """
    for path in run_analysis(tmp_path).tables:
        current, committed = (
            list(csv.DictReader(source.read_text(encoding="utf-8").splitlines()))
            for source in (path, Path("results/data") / path.name)
        )
        assert len(current) == len(committed)
        for new, old in zip(current, committed, strict=True):
            for column in new:
                if column.endswith("_theory") or path.name == "ev_phase_error.csv":
                    assert float(new[column]) == pytest.approx(float(old[column]))
