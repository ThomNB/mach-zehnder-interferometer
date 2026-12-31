"""Phase 5 figures and analysis artifacts."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from quantum_counterfactuality.analysis.comparison import compare_schemes
from quantum_counterfactuality.experiments.noisy_interferometer import NoiseModel
from quantum_counterfactuality.visualization.comparison_plots import scheme_cost_figure
from scripts.run_phase_5_analysis import BENCH, run_analysis


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory: pytest.TempPathFactory):
    return run_analysis(tmp_path_factory.mktemp("compare"), map_points=3, runs=300)


def test_cost_figure_shows_every_scheme() -> None:
    optima = compare_schemes(noise=BENCH)

    axes = scheme_cost_figure(optima, 0.01).axes[0]

    assert [patch.get_width() for patch in axes.patches] == [
        optimum.least_dose(0.01) for optimum in optima.values()
    ]
    invisible = compare_schemes(noise=BENCH, object_absorption=0.0)
    labels = [text.get_text() for text in scheme_cost_figure(invisible, 0.01).axes[0].texts]
    assert labels == ["never certain"] * 3
    plt.close("all")


def test_committed_theory_matches_the_current_code(artifacts) -> None:
    """Published theory cannot drift from the engine that claims to make it."""
    for path in artifacts.tables:
        if path.name == "compare_map.csv":
            continue  # The test run uses a smaller map, checked below.
        current, committed = _read(path), _read(Path("results/data") / path.name)
        assert len(current) == len(committed)
        for new, old in zip(current, committed, strict=True):
            for column, value in new.items():
                if column.endswith("_simulated"):
                    continue
                try:
                    number = float(value)
                except ValueError:
                    assert value == old[column]
                else:
                    assert number == pytest.approx(float(old[column]), rel=1e-6)


def test_committed_map_matches_the_engine_at_sampled_points() -> None:
    rows = _read(Path("results/data/compare_map.csv"))
    assert len(rows) == 625

    for index in np.random.default_rng(1).choice(len(rows), 12, replace=False):
        row = rows[index]
        loss = float(row["loss_per_pass"])
        noise = NoiseModel(float(row["dephasing_per_pass"]), loss, loss, 0.7, 1e-4)
        for scheme, optimum in compare_schemes(noise=noise).items():
            assert optimum.dose_per_decade == pytest.approx(
                float(row[f"{scheme}_dose_per_decade"]), rel=1e-6
            )


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
