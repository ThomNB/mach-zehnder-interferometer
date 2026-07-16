"""Generate the required Phase 1 phase-scan and convergence artifacts."""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib import pyplot as plt

from quantum_counterfactuality.core.validation import validate_seed
from quantum_counterfactuality.experiments.mach_zehnder import scan_phases
from quantum_counterfactuality.simulation.monte_carlo import (
    MonteCarloResult,
    run_trials,
)
from quantum_counterfactuality.visualization.probability_plots import (
    convergence_figure,
    phase_scan_figure,
    save_figure,
)

CONVERGENCE_PHOTON_COUNTS = (10, 100, 1_000, 10_000)
CONVERGENCE_PHASE = np.pi / 3


@dataclass(frozen=True)
class AnalysisArtifacts:
    """Paths and immutable simulation records produced by a Phase 1 analysis."""

    phase_scan_figure: Path
    convergence_figure: Path
    convergence_csv: Path
    convergence_results: tuple[MonteCarloResult, ...]


def write_convergence_csv(
    results: Sequence[MonteCarloResult],
    output_path: str | Path,
) -> Path:
    """Write precomputed two-detector convergence statistics to CSV."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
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
    ]
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "photon_count": result.n_trials,
                    "D0_count": result.counts["D0"],
                    "D1_count": result.counts["D1"],
                    "D0_theoretical_probability": result.theoretical_probabilities["D0"],
                    "D1_theoretical_probability": result.theoretical_probabilities["D1"],
                    "D0_observed_frequency": result.observed_frequencies["D0"],
                    "D1_observed_frequency": result.observed_frequencies["D1"],
                    "D0_absolute_error": result.absolute_errors["D0"],
                    "D1_absolute_error": result.absolute_errors["D1"],
                    "D0_standard_error": result.standard_errors["D0"],
                    "D1_standard_error": result.standard_errors["D1"],
                }
            )
    return destination


def run_analysis(
    output_root: str | Path = "results",
    seed: int = 20260716,
) -> AnalysisArtifacts:
    """Run the fixed Phase 1 scan and seeded convergence experiment."""
    root = Path(output_root)
    validated_seed = validate_seed(seed)

    scan = scan_phases(np.linspace(0.0, 2.0 * np.pi, 361))
    scan_plot = phase_scan_figure(scan)
    scan_path = save_figure(scan_plot, root / "figures/mzi_phase_scan.png")
    plt.close(scan_plot)

    generator = np.random.default_rng(validated_seed)
    convergence_results = tuple(
        run_trials(
            photon_count,
            phase=CONVERGENCE_PHASE,
            rng=generator,
        )
        for photon_count in CONVERGENCE_PHOTON_COUNTS
    )
    convergence_plot = convergence_figure(convergence_results, detector="D0")
    convergence_path = save_figure(
        convergence_plot,
        root / "figures/mzi_monte_carlo_convergence.png",
    )
    plt.close(convergence_plot)
    csv_path = write_convergence_csv(
        convergence_results,
        root / "data/mzi_monte_carlo_convergence.csv",
    )

    return AnalysisArtifacts(
        phase_scan_figure=scan_path,
        convergence_figure=convergence_path,
        convergence_csv=csv_path,
        convergence_results=convergence_results,
    )


def main() -> None:
    """Run the default analysis and print artifact paths and numerical rows."""
    artifacts = run_analysis()
    print(f"Phase scan figure: {artifacts.phase_scan_figure}")
    print(f"Convergence figure: {artifacts.convergence_figure}")
    print(f"Convergence CSV: {artifacts.convergence_csv}")
    print("N, D0 theory, D0 observed, D0 absolute error")
    for result in artifacts.convergence_results:
        print(
            f"{result.n_trials}, "
            f"{result.theoretical_probabilities['D0']:.6f}, "
            f"{result.observed_frequencies['D0']:.6f}, "
            f"{result.absolute_errors['D0']:.6f}"
        )


if __name__ == "__main__":
    main()

