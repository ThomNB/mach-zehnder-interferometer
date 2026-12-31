"""Generate the Phase 5 comparison of all schemes at equal certainty."""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

import matplotlib

matplotlib.use("Agg")

import numpy as np
from matplotlib import pyplot as plt

from quantum_counterfactuality.analysis.comparison import (
    SCHEMES,
    SchemeOptimum,
    compare_schemes,
    find_gentlest,
    map_schemes,
)
from quantum_counterfactuality.core.validation import validate_seed
from quantum_counterfactuality.experiments.noisy_interferometer import NoiseModel
from quantum_counterfactuality.reporting import write_csv, write_metadata
from quantum_counterfactuality.simulation.sequential import run_sequential_test
from quantum_counterfactuality.visualization.comparison_plots import (
    advantage_map_figure,
    certainty_figure,
    object_transparency_figure,
)
from quantum_counterfactuality.visualization.probability_plots import save_figure

DEFAULT_SEED = 20270102
RUNS_PER_SETTING = 20_000
ERRORS = (0.2, 0.05, 0.01, 1e-3, 1e-4, 1e-5, 1e-6)

# The illustrative apparatus of Phases 3 and 4, with optical noise in every pass.
BENCH = NoiseModel(
    dephasing=0.01,
    upper_loss=0.05,
    lower_loss=0.05,
    detector_efficiency=0.7,
    dark_count_probability=1e-4,
)
BENCH_TEXT = "1% visibility and 5% light lost per pass, 70% detector efficiency"


@dataclass(frozen=True)
class Phase5Artifacts:
    """Paths produced by one Phase 5 analysis run."""

    figures: tuple[Path, ...]
    tables: tuple[Path, ...]
    metadata: Path


def run_analysis(
    output_root: str | Path = "results",
    seed: int = DEFAULT_SEED,
    *,
    map_points: int = 25,
    runs: int = RUNS_PER_SETTING,
) -> Phase5Artifacts:
    """Run every Phase 5 study from one seed and write its artifacts."""
    root = Path(output_root)
    rng = np.random.default_rng(validate_seed(seed))

    optima = compare_schemes(noise=BENCH)
    tests = {
        scheme: [
            run_sequential_test(optimum, error=error, n_runs=runs, rng=rng)
            for error in ERRORS
        ]
        for scheme, optimum in optima.items()
    }
    alarms = {
        scheme: [
            run_sequential_test(
                optimum, error=error, n_runs=runs, object_present=False, rng=rng
            )
            for error in ERRORS
        ]
        for scheme, optimum in optima.items()
    }
    schemes = map_schemes(
        np.geomspace(1e-3, 0.7, map_points),
        np.geomspace(1e-3, 1.0, map_points),
    )
    # Dense near a perfect absorber, where the curves turn sharply.
    absorptions = np.concatenate(
        [np.geomspace(0.01, 0.8, 14), 1.0 - np.geomspace(0.15, 1e-3, 9), [1.0]]
    )
    by_absorption = {
        scheme: [
            find_gentlest(scheme, noise=BENCH, object_absorption=value)
            for value in absorptions.tolist()
        ]
        for scheme in SCHEMES
    }

    gains = {}
    for label, loss in (("5%", 0.05), ("0.5%", 0.005), ("0.05%", 0.0005)):
        noise = replace(BENCH, dephasing=loss / 5.0, upper_loss=loss, lower_loss=loss)
        relative = np.geomspace(0.2, 1.0 / loss, 16)
        gains[label] = (
            relative,
            [
                _gain_over_direct_light(noise, min(1.0, value * loss))
                for value in relative.tolist()
            ],
        )

    figures = []
    for name, figure in (
        (
            "compare_certainty",
            certainty_figure(
                optima,
                tests,
                f"Perfect absorber, {BENCH_TEXT}. Lines: least possible for any "
                "analysis. Dots: simulated experiments.",
            ),
        ),
        (
            "compare_map",
            advantage_map_figure(
                schemes,
                "Perfect absorber, 70% detector efficiency, 1e-4 dark counts. Every "
                "setting of every scheme is optimized at each point. Red: Zeno is worse.",
            ),
        ),
        (
            "compare_transparency",
            object_transparency_figure(
                absorptions,
                by_absorption,
                gains,
                f"Left: {BENCH_TEXT}. Right: visibility lost per pass is a fifth of "
                "the loss. Direct light may cross the object repeatedly.",
            ),
        ),
    ):
        figures.append(save_figure(figure, root / f"figures/{name}.png"))
        plt.close(figure)

    tables = (
        write_csv(
            [
                {
                    "scheme": scheme,
                    "error": test.error,
                    "least_absorbed_theory": optima[scheme].least_dose(test.error),
                    "absorbed_simulated": test.mean_absorbed,
                    "absorbed_standard_error_simulated": test.absorbed_standard_error,
                    "least_photons_theory": optima[scheme].least_photons(test.error),
                    "photons_simulated": test.mean_photons,
                    "found_simulated": test.correct,
                    "found_unharmed_simulated": test.unharmed,
                    "empty_recognized_simulated": alarm.correct,
                }
                for scheme in SCHEMES
                for test, alarm in zip(tests[scheme], alarms[scheme], strict=True)
            ],
            root / "data/compare_certainty.csv",
        ),
        write_csv(_equipment_rows(), root / "data/compare_equipment.csv"),
        write_csv(
            [
                {
                    "loss_per_pass": loss,
                    "dephasing_per_pass": dephasing,
                    **{
                        f"{scheme}_dose_per_decade": getattr(schemes, scheme)[i, j]
                        for scheme in SCHEMES
                    },
                }
                for i, dephasing in enumerate(schemes.dephasings)
                for j, loss in enumerate(schemes.losses)
            ],
            root / "data/compare_map.csv",
        ),
        write_csv(
            [
                _optimum_row(
                    by_absorption[scheme][index], {"object_absorption": absorption}
                )
                for scheme in SCHEMES
                for index, absorption in enumerate(absorptions)
            ],
            root / "data/compare_transparency.csv",
        ),
        write_csv(
            [
                {
                    "loss_per_pass": label,
                    "absorption_over_loss": relative,
                    "gain_over_direct_light": gain,
                }
                for label, curve in gains.items()
                for relative, gain in zip(*curve, strict=True)
            ],
            root / "data/compare_gain.csv",
        ),
    )
    metadata = write_metadata(
        {"seed": seed, "runs_per_setting": runs, "bench_per_pass": asdict(BENCH)},
        root / "data/compare_run_metadata.json",
    )
    return Phase5Artifacts(tuple(figures), tables, metadata)


def _gain_over_direct_light(noise: NoiseModel, absorption: float) -> float:
    direct, zeno = (
        find_gentlest(scheme, noise=noise, object_absorption=absorption)
        for scheme in ("direct", "zeno")
    )
    return direct.dose_per_decade / zeno.dose_per_decade


def _equipment_rows() -> list[dict[str, object]]:
    """Optimize every scheme for several qualities of equipment."""
    cases = {
        "bench": BENCH,
        "better optics": replace(
            BENCH, dephasing=0.001, upper_loss=0.005, lower_loss=0.005
        ),
        "worse optics": replace(BENCH, dephasing=0.1, upper_loss=0.2, lower_loss=0.2),
        "poor optics": replace(BENCH, dephasing=0.5, upper_loss=0.5, lower_loss=0.5),
        "95% detectors": replace(BENCH, detector_efficiency=0.95),
        "30% detectors": replace(BENCH, detector_efficiency=0.3),
        "100x dark counts": replace(BENCH, dark_count_probability=0.01),
    }
    return [
        _optimum_row(optimum, {"equipment": name})
        for name, noise in cases.items()
        for optimum in compare_schemes(noise=noise).values()
    ]


def _optimum_row(
    optimum: SchemeOptimum,
    condition: dict[str, object],
) -> dict[str, object]:
    return {
        **condition,
        "scheme": optimum.scheme,
        "dose_per_decade": optimum.dose_per_decade,
        "photons_per_decade": optimum.photons_per_decade,
        "settings": "; ".join(
            f"{name}={value:g}" for name, value in optimum.settings.items()
        ),
    }


def main() -> None:
    """Run the default analysis and list what it wrote."""
    artifacts = run_analysis()
    for path in (*artifacts.figures, *artifacts.tables, artifacts.metadata):
        print(path)


if __name__ == "__main__":
    main()
