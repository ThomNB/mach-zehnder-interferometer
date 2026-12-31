"""Phase 4 figures and analysis artifacts."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from quantum_counterfactuality.analysis.zeno import scan_beam_splitters
from quantum_counterfactuality.experiments.zeno import trace_zeno
from quantum_counterfactuality.visualization import zeno_plots
from scripts.run_phase_4_analysis import run_analysis


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory: pytest.TempPathFactory):
    return run_analysis(tmp_path_factory.mktemp("zeno"))


def test_figures_draw_the_supplied_curves() -> None:
    empty, present = trace_zeno(6, object_absorption=0.0), trace_zeno(6)
    scan = scan_beam_splitters([2, 5, 20])

    left, right = zeno_plots.zeno_principle_figure(empty, present, scan).axes
    alone = zeno_plots.zeno_history_figure(empty, present).axes[0]

    for axes in (left, alone):
        np.testing.assert_array_equal(axes.lines[0].get_ydata(), present.upper)
        np.testing.assert_array_equal(axes.lines[1].get_ydata(), empty.upper)
    np.testing.assert_array_equal(right.lines[0].get_ydata(), scan.efficiency)


def test_more_curves_than_distinct_colors_is_an_error() -> None:
    scan = scan_beam_splitters([2, 3])
    with pytest.raises(ValueError, match="told apart"):
        zeno_plots.zeno_faint_object_figure(dict.fromkeys("abcde", scan))


def test_bench_simulation_agrees_with_theory(artifacts) -> None:
    for row in _read(artifacts.tables[0]):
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
                        float(old[column]), rel=1e-6, abs=1e-12, nan_ok=True
                    )


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
