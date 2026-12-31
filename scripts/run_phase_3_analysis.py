"""Generate the Phase 3 figures and tables for an imperfect apparatus."""

from __future__ import annotations

import csv
import json
import platform
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib import pyplot as plt

from quantum_counterfactuality.analysis.noisy_interaction_free import (
    NoisyScan,
    assess_noisy_measurement,
    map_evidence,
    most_informative_reflectivity,
    recalibrated_reflectivity,
    scan_noisy_reflectivity,
    scan_object_absorption,
)
from quantum_counterfactuality.core.validation import validate_seed
from quantum_counterfactuality.experiments.noisy_interferometer import (
    NOISY_OUTCOME_LABELS,
    NoiseModel,
)
from quantum_counterfactuality.simulation.noisy_trials import run_noisy_trials
from quantum_counterfactuality.visualization.noise_plots import (
    calibration_figure,
    evidence_map_figure,
    noisy_reflectivity_figure,
    object_absorption_figure,
)
from quantum_counterfactuality.visualization.probability_plots import save_figure

DEFAULT_SEED = 20261231
PHOTONS_PER_SETTING = 1_000_000

# An illustrative apparatus, not a description of a particular experiment.
BENCH = NoiseModel(
    dephasing=0.01,
    upper_loss=0.05,
    lower_loss=0.05,
    detector_efficiency=0.7,
    dark_count_probability=1e-4,
)
REFLECTIVITIES = (0.1, 0.3, 0.5, 0.7, 0.9, 0.99)


@dataclass(frozen=True)
class Phase3Artifacts:
    """Paths produced by one Phase 3 analysis run."""

    figures: tuple[Path, ...]
    tables: tuple[Path, ...]
    metadata: Path


def run_analysis(
    output_root: str | Path = "results",
    seed: int = DEFAULT_SEED,
) -> Phase3Artifacts:
    """Run every Phase 3 study from one seed and write its artifacts."""
    root = Path(output_root)
    rng = np.random.default_rng(validate_seed(seed))

    evidence = map_evidence(
        np.logspace(-3, -1, 41),
        np.logspace(-6, -2, 41),
        noise=BENCH,
    )

    r1 = 1.0 - np.logspace(np.log10(0.5), -4, 120)
    by_detection = {
        f"{efficiency:.0%} of photons detected": scan_noisy_reflectivity(
            r1, noise=NoiseModel(detector_efficiency=efficiency)
        )
        for efficiency in (1.0, 0.7, 0.4)
    }
    by_dark_counts = {
        label: scan_noisy_reflectivity(
            r1, noise=replace(BENCH, dark_count_probability=probability)
        )
        for label, probability in (
            ("No dark counts", 0.0),
            ("1 in 10,000", 1e-4),
            ("1 in 1,000", 1e-3),
        )
    }

    losses = np.linspace(0.0, 0.9, 91)
    leaks = [
        [
            assess_noisy_measurement(
                0.5, r2, noise=NoiseModel(lower_loss=loss)
            ).false_positive_probability
            for r2 in (0.5, recalibrated_reflectivity(0.5, lower_loss=loss))
        ]
        for loss in losses.tolist()
    ]
    dephasings = np.linspace(0.005, 1.0, 200)
    ratios = [
        [
            assess_noisy_measurement(0.5, r2, noise=noise).likelihood_ratio
            for r2 in (0.5, most_informative_reflectivity(0.5, noise=noise))
        ]
        for noise in (NoiseModel(dephasing=value) for value in dephasings.tolist())
    ]

    # Dense near a perfect absorber, where the curves rise like a square root.
    # An exactly transparent object is skipped: its efficiency is 0/0.
    absorptions = 1.0 - np.linspace(0.9995, 0.0, 101) ** 2
    by_reflectivity = {
        f"R1 = {value:g}": scan_object_absorption(absorptions, first_reflectivity=value)
        for value in (0.99, 0.9, 0.5)
    }

    bench_text = (
        f"{BENCH.upper_loss:.0%} loss per arm, "
        f"{BENCH.detector_efficiency:.0%} detector efficiency"
    )
    figures = []
    for name, figure in (
        (
            "noise_evidence_map",
            evidence_map_figure(
                evidence,
                f"R1 = R2 = 0.5, {bench_text}. Right: factor by which one click "
                "multiplies the odds that an object is there; ×1 means no information.",
            ),
        ),
        (
            "noise_reflectivity",
            noisy_reflectivity_figure(
                by_detection,
                by_dark_counts,
                "R2 = 1 − R1. Left: no other imperfection. Right: γ = "
                f"{BENCH.dephasing:g}, {bench_text}; dark counts per photon window.",
            ),
        ),
        (
            "noise_calibration",
            calibration_figure(
                losses,
                [row[0] for row in leaks],
                [row[1] for row in leaks],
                dephasings,
                [row[0] for row in ratios],
                [row[1] for row in ratios],
                "R1 = 0.5, one imperfection at a time, perfect detectors.",
            ),
        ),
        (
            "noise_object_absorption",
            object_absorption_figure(
                by_reflectivity,
                "R2 = 1 − R1, φ = 0, otherwise perfect apparatus.",
            ),
        ),
    ):
        figures.append(save_figure(figure, root / f"figures/{name}.png"))
        plt.close(figure)

    tables = (
        _write_csv(_bench_rows(rng), root / "data/noise_bench.csv"),
        _write_csv(
            [
                {
                    "dephasing": column,
                    "dark_count_probability": row,
                    "efficiency": evidence.efficiency[i, j],
                    "likelihood_ratio": evidence.likelihood_ratio[i, j],
                }
                for i, row in enumerate(evidence.dark_counts)
                for j, column in enumerate(evidence.dephasings)
            ],
            root / "data/noise_evidence_map.csv",
        ),
        _write_csv(
            _scan_rows("detected", by_detection)
            + _scan_rows("dark_counts", by_dark_counts)
            + _scan_rows("object_absorption", by_reflectivity),
            root / "data/noise_scans.csv",
        ),
    )
    metadata = root / "data/noise_run_metadata.json"
    metadata.write_text(
        json.dumps(
            {
                "seed": seed,
                "photons_per_setting": PHOTONS_PER_SETTING,
                "bench": asdict(BENCH),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "matplotlib": matplotlib.__version__,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return Phase3Artifacts(tuple(figures), tables, metadata)


def _bench_rows(rng: np.random.Generator) -> list[dict[str, object]]:
    """Theory and simulation for the illustrative bench at several R1."""
    rows = []
    for r1 in REFLECTIVITIES:
        r2 = recalibrated_reflectivity(
            r1, upper_loss=BENCH.upper_loss, lower_loss=BENCH.lower_loss
        )
        found = assess_noisy_measurement(
            r1, r2, noise=BENCH, prior_object_probability=0.01
        )
        row: dict[str, object] = {
            "R1": r1,
            "R2": round(r2, 12),
            "efficiency_theory": found.efficiency,
            "likelihood_ratio_theory": found.likelihood_ratio,
            "posterior_from_1_percent_prior_theory": found.posterior_object_probability,
        }
        for name, absorption in (("object", 1.0), ("empty", 0.0)):
            batch = run_noisy_trials(
                PHOTONS_PER_SETTING,
                first_reflectivity=r1,
                second_reflectivity=r2,
                object_absorption=absorption,
                noise=BENCH,
                rng=rng,
            )
            for label in NOISY_OUTCOME_LABELS:
                row[f"{name}_{label}_theory"] = batch.theoretical_probabilities[label]
                row[f"{name}_{label}_observed"] = batch.observed_frequencies[label]
        rows.append(row)
    return rows


def _scan_rows(
    study: str,
    scans: Mapping[str, NoisyScan],
) -> list[dict[str, object]]:
    return [
        {
            "study": study,
            "curve": label,
            "value": value,
            "efficiency": scan.efficiency[index],
            "likelihood_ratio": scan.likelihood_ratio[index],
        }
        for label, scan in scans.items()
        for index, value in enumerate(scan.values)
    ]


def _write_csv(rows: Sequence[Mapping[str, object]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def main() -> None:
    """Run the default analysis and list what it wrote."""
    artifacts = run_analysis()
    for path in (*artifacts.figures, *artifacts.tables, artifacts.metadata):
        print(path)


if __name__ == "__main__":
    main()
