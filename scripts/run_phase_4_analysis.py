"""Generate the Phase 4 quantum Zeno figures and tables."""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib import pyplot as plt

from quantum_counterfactuality.analysis.noisy_interaction_free import NoisyScan
from quantum_counterfactuality.analysis.zeno import (
    assess_zeno,
    estimate_best_beam_splitters,
    estimate_best_efficiency,
    find_best_beam_splitters,
    scan_beam_splitters,
)
from quantum_counterfactuality.core.validation import validate_seed
from quantum_counterfactuality.experiments.noisy_interferometer import (
    NOISY_OUTCOME_LABELS,
    NoiseModel,
)
from quantum_counterfactuality.experiments.zeno import trace_zeno
from quantum_counterfactuality.reporting import write_csv, write_metadata
from quantum_counterfactuality.simulation.zeno_trials import run_zeno_trials
from quantum_counterfactuality.visualization.probability_plots import save_figure
from quantum_counterfactuality.visualization.zeno_plots import (
    zeno_evidence_figure,
    zeno_faint_object_figure,
    zeno_loss_figure,
    zeno_principle_figure,
)

DEFAULT_SEED = 20270101
PHOTONS_PER_SETTING = 1_000_000

# The Phase 3 apparatus, now with its optical imperfections in every pass.
BENCH = NoiseModel(
    dephasing=0.01,
    upper_loss=0.05,
    lower_loss=0.05,
    detector_efficiency=0.7,
    dark_count_probability=1e-4,
)
BENCH_COUNTS = (2, 3, 5, 10, 20, 32, 200)

# Least odds multiplier demanded from a click when searching for the best N.
TRUSTWORTHY_ODDS = 10.0


@dataclass(frozen=True)
class Phase4Artifacts:
    """Paths produced by one Phase 4 analysis run."""

    figures: tuple[Path, ...]
    tables: tuple[Path, ...]
    metadata: Path


def run_analysis(
    output_root: str | Path = "results",
    seed: int = DEFAULT_SEED,
) -> Phase4Artifacts:
    """Run every Phase 4 study from one seed and write its artifacts."""
    root = Path(output_root)
    rng = np.random.default_rng(validate_seed(seed))
    counts = _counts(1_000)

    by_loss, optima = {}, {}
    for label, loss in (("None", 0.0), ("0.1%", 1e-3), ("1%", 1e-2), ("5%", 5e-2)):
        noise = NoiseModel(upper_loss=loss, lower_loss=loss)
        by_loss[label] = scan_beam_splitters(_counts(5_000), noise=noise)
        optima[label] = (
            find_best_beam_splitters(
                noise=noise, minimum_likelihood_ratio=TRUSTWORTHY_ODDS
            )
            if loss
            else None
        )

    losses = np.logspace(-3, np.log10(0.3), 12)
    optimum_rows = []
    for loss in losses.tolist():
        best = find_best_beam_splitters(
            noise=NoiseModel(upper_loss=loss, lower_loss=loss),
            minimum_likelihood_ratio=TRUSTWORTHY_ODDS,
        )
        assert best is not None
        optimum_rows.append(
            {
                "loss_per_pass": loss,
                "best_beam_splitters": best.beam_splitters,
                "estimated_beam_splitters": estimate_best_beam_splitters(loss),
                "best_efficiency": best.assessment.efficiency,
                "estimated_efficiency": estimate_best_efficiency(loss),
                "found_per_photon": best.assessment.success_probability,
            }
        )

    by_dephasing = {
        f"γ = {value:g}": scan_beam_splitters(counts, noise=NoiseModel(dephasing=value))
        for value in (0.001, 0.01, 0.1)
    }
    by_absorption = {
        label: scan_beam_splitters(_counts(10_000), object_absorption=value)
        for label, value in (("100%", 1.0), ("10%", 0.1), ("1%", 0.01))
    }

    figures = []
    for name, figure in (
        (
            "zeno_principle",
            zeno_principle_figure(
                trace_zeno(20, object_absorption=0.0),
                trace_zeno(20),
                scan_beam_splitters(counts),
            ),
        ),
        (
            "zeno_loss",
            zeno_loss_figure(
                by_loss,
                optima,
                losses,
                [row["best_beam_splitters"] for row in optimum_rows],
                [row["estimated_beam_splitters"] for row in optimum_rows],
            ),
        ),
        ("zeno_evidence", zeno_evidence_figure(by_dephasing)),
        ("zeno_faint_objects", zeno_faint_object_figure(by_absorption)),
    ):
        figures.append(save_figure(figure, root / f"figures/{name}.png"))
        plt.close(figure)

    tables = (
        write_csv(_bench_rows(rng), root / "data/zeno_bench.csv"),
        write_csv(optimum_rows, root / "data/zeno_optimum.csv"),
        write_csv(
            _scan_rows("loss", by_loss)
            + _scan_rows("dephasing", by_dephasing)
            + _scan_rows("object_absorption", by_absorption),
            root / "data/zeno_scans.csv",
        ),
    )
    metadata = write_metadata(
        {
            "seed": seed,
            "photons_per_setting": PHOTONS_PER_SETTING,
            "bench_per_pass": asdict(BENCH),
            "trustworthy_odds": TRUSTWORTHY_ODDS,
        },
        root / "data/zeno_run_metadata.json",
    )
    return Phase4Artifacts(tuple(figures), tables, metadata)


def _counts(maximum: int) -> np.ndarray:
    """Whole numbers from 2 to ``maximum``, evenly spaced on a log axis."""
    return np.unique(np.geomspace(2, maximum, 70).round())


def _bench_rows(rng: np.random.Generator) -> list[dict[str, object]]:
    """Theory and simulation for the illustrative bench at several N."""
    rows = []
    for count in BENCH_COUNTS:
        found = assess_zeno(count, noise=BENCH, prior_object_probability=0.01)
        row: dict[str, object] = {
            "beam_splitters": count,
            "efficiency_theory": found.efficiency,
            "likelihood_ratio_theory": found.likelihood_ratio,
            "posterior_from_1_percent_prior_theory": found.posterior_object_probability,
        }
        for name, absorption in (("object", 1.0), ("empty", 0.0)):
            batch = run_zeno_trials(
                PHOTONS_PER_SETTING,
                count,
                object_absorption=absorption,
                noise=BENCH,
                rng=rng,
            )
            for label in NOISY_OUTCOME_LABELS:
                row[f"{name}_{label}_theory"] = batch.theoretical_probabilities[label]
                row[f"{name}_{label}_observed"] = batch.observed_frequencies[label]
        rows.append(row)
    return rows


def _scan_rows(study: str, scans: Mapping[str, NoisyScan]) -> list[dict[str, object]]:
    return [
        {
            "study": study,
            "curve": label,
            "beam_splitters": int(value),
            "efficiency": scan.efficiency[index],
            "false_positive": scan.false_positive[index],
            "likelihood_ratio": scan.likelihood_ratio[index],
        }
        for label, scan in scans.items()
        for index, value in enumerate(scan.values)
    ]


def main() -> None:
    """Run the default analysis and list what it wrote."""
    artifacts = run_analysis()
    for path in (*artifacts.figures, *artifacts.tables, artifacts.metadata):
        print(path)


if __name__ == "__main__":
    main()
