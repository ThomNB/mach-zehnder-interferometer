"""Phase 3 figures and analysis artifacts."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from quantum_counterfactuality.analysis.noisy_interaction_free import (
    map_evidence,
    scan_noisy_reflectivity,
    scan_object_absorption,
)
from quantum_counterfactuality.simulation.noisy_trials import run_noisy_trials
from quantum_counterfactuality.visualization import noise_plots
from scripts.run_phase_3_analysis import BENCH, run_analysis


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory: pytest.TempPathFactory):
    return run_analysis(tmp_path_factory.mktemp("noise"))


def test_figures_draw_the_supplied_curves() -> None:
    scan = scan_noisy_reflectivity([0.5, 0.7, 0.9], noise=BENCH)
    left, right = noise_plots.noisy_reflectivity_figure(
        {"a": scan}, {"b": scan}, "caption"
    ).axes
    np.testing.assert_array_equal(left.lines[0].get_ydata(), scan.efficiency)
    np.testing.assert_array_equal(right.lines[0].get_ydata(), scan.likelihood_ratio)

    objects = scan_object_absorption([0.1, 1.0])
    axes = noise_plots.object_absorption_figure({"c": objects}, "caption").axes[0]
    np.testing.assert_array_equal(axes.lines[0].get_ydata(), objects.efficiency)


def test_evidence_map_and_outcome_figures_render(tmp_path: Path) -> None:
    grid = map_evidence([1e-3, 1e-2, 1e-1], [1e-5, 1e-3, 1e-2], noise=BENCH)
    noise_plots.evidence_map_figure(grid, "caption").savefig(tmp_path / "map.png")

    present = run_noisy_trials(500, noise=BENCH, seed=1)
    empty = run_noisy_trials(500, object_absorption=0.0, noise=BENCH, seed=1)
    axes = noise_plots.noisy_outcome_figure(present, empty).axes[0]
    assert [patch.get_width() for patch in axes.patches[:5]] == [
        present.observed_frequencies[label] for label in noise_plots.NOISY_OUTCOME_NAMES
    ]


def test_more_curves_than_distinct_colors_is_an_error() -> None:
    scan = scan_object_absorption([0.5])
    with pytest.raises(ValueError, match="told apart"):
        noise_plots.object_absorption_figure(dict.fromkeys("abcd", scan), "caption")


def test_bench_simulation_agrees_with_theory(artifacts) -> None:
    rows = _read(artifacts.tables[0])

    for row in rows:
        for column in row:
            if column.endswith("_observed"):
                theory = float(row[column.replace("_observed", "_theory")])
                error = np.sqrt(theory * (1 - theory) / 1_000_000)
                assert abs(float(row[column]) - theory) <= 5 * error


def test_committed_theory_matches_the_current_code(artifacts) -> None:
    """Published theory cannot drift from the engine that claims to make it."""
    for path in artifacts.tables:
        current, committed = _read(path), _read(Path("results/data") / path.name)
        assert len(current) == len(committed)
        for new, old in zip(current, committed, strict=True):
            for column, value in new.items():
                if column in {"study", "curve"}:
                    assert value == old[column]
                elif not column.endswith("_observed"):
                    assert float(value) == pytest.approx(
                        float(old[column]), rel=1e-6, nan_ok=True
                    )


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
