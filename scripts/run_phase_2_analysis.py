"""Generate the Phase 2 interaction-free measurement figures and tables."""

from __future__ import annotations

import csv
import json
import platform
import sys
from dataclasses import dataclass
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

from quantum_counterfactuality.analysis.interaction_free import (
    dark_port_reflectivity,
    scan_dark_port_reflectivity,
    scan_phase_error,
)
from quantum_counterfactuality.core.validation import validate_seed
from quantum_counterfactuality.experiments.elitzur_vaidman import OUTCOME_LABELS
from quantum_counterfactuality.simulation.convergence import run_convergence_study
from quantum_counterfactuality.simulation.ev_trials import (
    run_ev_trials,
    run_repeated_interrogation,
)
from quantum_counterfactuality.visualization.ev_plots import (
    phase_error_figure,
    reflectivity_tradeoff_figure,
    replicated_convergence_figure,
)
from quantum_counterfactuality.visualization.probability_plots import save_figure

DEFAULT_SEED = 20261230
SAMPLED_REFLECTIVITIES = (0.1, 0.3, 0.5, 0.7, 0.9, 0.99)
PHOTONS_PER_SETTING = 20_000
OBJECTS_PER_SETTING = 20_000
PHASE_ERRORS = np.linspace(0.0, np.pi / 2.0, 181)
PRIORS = (0.5, 0.1, 0.01)
CONVERGENCE_COUNTS = (10, 100, 1_000, 10_000, 100_000)
CONVERGENCE_REPLICATES = 1_000


@dataclass(frozen=True)
class Phase2Artifacts:
    """Paths produced by one Phase 2 analysis run."""

    figures: tuple[Path, ...]
    tables: tuple[Path, ...]
    metadata: Path


def run_analysis(
    output_root: str | Path = "results",
    seed: int = DEFAULT_SEED,
) -> Phase2Artifacts:
    """Run every Phase 2 study from one seed and write its artifacts."""
    root = Path(output_root)
    validated_seed = validate_seed(seed)
    # Independent streams: changing one study cannot shift another's numbers.
    batch_rng, repeat_rng, convergence_rng = (
        np.random.default_rng(child)
        for child in np.random.SeedSequence(validated_seed).spawn(3)
    )

    batches = []
    interrogations = []
    tradeoff_rows = []
    exact = scan_dark_port_reflectivity(SAMPLED_REFLECTIVITIES)
    for index, r1 in enumerate(SAMPLED_REFLECTIVITIES):
        optics = {
            "first_reflectivity": r1,
            "second_reflectivity": dark_port_reflectivity(r1),
        }
        batch = run_ev_trials(PHOTONS_PER_SETTING, rng=batch_rng, **optics)
        repeated = run_repeated_interrogation(
            OBJECTS_PER_SETTING,
            rng=repeat_rng,
            **optics,
        )
        batches.append(batch)
        interrogations.append(repeated)
        tradeoff_rows.append(
            {
                "R1": r1,
                "R2": round(optics["second_reflectivity"], 12),
                "success_theory": exact.success[index],
                "success_observed": batch.observed_frequencies["D0"],
                "absorbed_theory": exact.absorption[index],
                "absorbed_observed": batch.observed_frequencies["ABSORBED"],
                "inconclusive_theory": exact.inconclusive[index],
                "inconclusive_observed": batch.observed_frequencies["D1"],
                "efficiency_theory": exact.efficiency[index],
                "efficiency_repeated_protocol": repeated.interaction_free_fraction,
                "photons_per_object_theory": exact.expected_photons[index],
                "photons_per_object_repeated_protocol": repeated.mean_photons,
            }
        )

    curve = scan_dark_port_reflectivity(np.linspace(0.0, 1.0, 401))
    phase_scan = scan_phase_error(PHASE_ERRORS, priors=PRIORS)
    study = run_convergence_study(
        CONVERGENCE_COUNTS,
        CONVERGENCE_REPLICATES,
        first_reflectivity=0.7,
        second_reflectivity=dark_port_reflectivity(0.7),
        rng=convergence_rng,
    )

    figures = []
    for name, figure in (
        (
            "ev_reflectivity_tradeoff",
            reflectivity_tradeoff_figure(curve, batches, interrogations),
        ),
        ("ev_phase_error", phase_error_figure(phase_scan)),
        ("ev_convergence", replicated_convergence_figure(study)),
    ):
        figures.append(save_figure(figure, root / f"figures/{name}.png"))
        plt.close(figure)

    phase_rows = [
        {
            "phase_error": phase,
            "true_positive": phase_scan.true_positive[index],
            "false_positive": phase_scan.false_positive[index],
            **{
                f"posterior_prior_{prior:g}": phase_scan.posteriors[row, index]
                for row, prior in enumerate(PRIORS)
            },
        }
        for index, phase in enumerate(phase_scan.phases)
    ]
    convergence_rows = [
        {
            "photon_count": count,
            "replicates": study.replicates,
            "outcome": label,
            "mean_frequency": study.mean_frequencies[label][index],
            "rmse": study.rmse[label][index],
            "rmse_95_low": study.rmse_interval(label)[0][index],
            "rmse_95_high": study.rmse_interval(label)[1][index],
            "standard_error_theory": study.standard_errors[label][index],
        }
        for index, count in enumerate(study.photon_counts)
        for label in OUTCOME_LABELS
    ]
    tables = (
        _write_csv(tradeoff_rows, root / "data/ev_reflectivity_tradeoff.csv"),
        _write_csv(phase_rows, root / "data/ev_phase_error.csv"),
        _write_csv(convergence_rows, root / "data/ev_convergence.csv"),
    )
    return Phase2Artifacts(
        figures=tuple(figures),
        tables=tables,
        metadata=_write_metadata(validated_seed, root / "data/ev_run_metadata.json"),
    )


def _write_csv(rows: Sequence[Mapping[str, object]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _write_metadata(seed: int, path: Path) -> Path:
    metadata = {
        "seed": seed,
        "photons_per_setting": PHOTONS_PER_SETTING,
        "objects_per_setting": OBJECTS_PER_SETTING,
        "convergence_replicates": CONVERGENCE_REPLICATES,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
    }
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return path


def main() -> None:
    """Run the default analysis and list what it wrote."""
    artifacts = run_analysis()
    for path in (*artifacts.figures, *artifacts.tables, artifacts.metadata):
        print(path)


if __name__ == "__main__":
    main()
