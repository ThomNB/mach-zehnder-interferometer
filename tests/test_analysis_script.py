"""Tests for Phase 1 analysis artifact generation."""

from __future__ import annotations

import csv
from dataclasses import FrozenInstanceError
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pytest

from scripts.run_phase_1_analysis import AnalysisArtifacts, run_analysis


def test_analysis_script_writes_required_artifacts(tmp_path: Path) -> None:
    """One analysis run creates both figures and the convergence CSV."""
    artifacts = run_analysis(output_root=tmp_path, seed=20260716)

    assert isinstance(artifacts, AnalysisArtifacts)
    assert artifacts.phase_scan_figure == tmp_path / "figures/mzi_phase_scan.png"
    assert artifacts.convergence_figure == (
        tmp_path / "figures/mzi_monte_carlo_convergence.png"
    )
    assert artifacts.convergence_csv == (
        tmp_path / "data/mzi_monte_carlo_convergence.csv"
    )
    for path in (
        artifacts.phase_scan_figure,
        artifacts.convergence_figure,
        artifacts.convergence_csv,
    ):
        assert path.is_file()
        assert path.stat().st_size > 0


def test_convergence_csv_contains_precomputed_two_detector_statistics(
    tmp_path: Path,
) -> None:
    """CSV rows expose theory, observation, error, and scale for both ports."""
    artifacts = run_analysis(output_root=tmp_path, seed=20260716)

    with artifacts.convergence_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert [int(row["photon_count"]) for row in rows] == [10, 100, 1_000, 10_000]
    required_columns = {
        "photon_count",
        "D0_count",
        "D1_count",
        "D0_theoretical_probability",
        "D1_theoretical_probability",
        "D0_observed_frequency",
        "D1_observed_frequency",
        "D0_absolute_error",
        "D1_absolute_error",
        "D0_standard_error",
        "D1_standard_error",
    }
    assert set(rows[0]) == required_columns
    for row in rows:
        photon_count = int(row["photon_count"])
        assert int(row["D0_count"]) + int(row["D1_count"]) == photon_count
        assert float(row["D0_theoretical_probability"]) == pytest.approx(0.25)
        assert float(row["D1_theoretical_probability"]) == pytest.approx(0.75)


def test_analysis_is_reproducible_for_the_same_seed(tmp_path: Path) -> None:
    """Fresh output roots receive identical numerical CSV data for one seed."""
    first = run_analysis(output_root=tmp_path / "first", seed=20260716)
    second = run_analysis(output_root=tmp_path / "second", seed=20260716)

    assert first.convergence_csv.read_text(encoding="utf-8") == (
        second.convergence_csv.read_text(encoding="utf-8")
    )


def test_analysis_artifact_record_is_frozen(tmp_path: Path) -> None:
    """Artifact metadata cannot be reassigned accidentally."""
    artifacts = run_analysis(output_root=tmp_path, seed=1)

    with pytest.raises(FrozenInstanceError):
        artifacts.convergence_csv = tmp_path / "other.csv"  # type: ignore[misc]
