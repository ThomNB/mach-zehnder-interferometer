"""Replicated convergence study for the three-outcome sampler."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from quantum_counterfactuality.core.arrays import readonly_float
from quantum_counterfactuality.core.validation import validate_trial_count
from quantum_counterfactuality.experiments.elitzur_vaidman import OUTCOME_LABELS
from quantum_counterfactuality.simulation.ev_trials import run_ev_trials
from quantum_counterfactuality.simulation.monte_carlo import resolve_rng


@dataclass(frozen=True)
class ConvergenceStudy:
    """Error statistics over ``replicates`` independent batches per photon count.

    Every mapping is keyed by outcome and holds one value per photon count.
    One batch per count shows a single lucky or unlucky draw; replication is what
    makes the root-mean-square error comparable with ``sqrt(p*(1-p)/N)``.
    """

    first_beam_splitter_reflectivity: float
    second_beam_splitter_reflectivity: float
    phase: float
    replicates: int
    photon_counts: tuple[int, ...]
    mean_frequencies: Mapping[str, NDArray[np.float64]]
    rmse: Mapping[str, NDArray[np.float64]]
    standard_errors: Mapping[str, NDArray[np.float64]]

    def __post_init__(self) -> None:
        """Defensively freeze all statistics."""
        for name in ("mean_frequencies", "rmse", "standard_errors"):
            frozen = {key: readonly_float(v) for key, v in getattr(self, name).items()}
            object.__setattr__(self, name, MappingProxyType(frozen))

    def rmse_interval(
        self,
        outcome: str,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return a normal-approximation 95% interval for the RMS error.

        The relative standard error of an RMS over ``M`` replicates is
        ``1/sqrt(2*M)``, so the interval is meaningful for large ``M`` only.
        """
        half_width = 1.96 / np.sqrt(2.0 * self.replicates)
        return self.rmse[outcome] * (1.0 - half_width), self.rmse[outcome] * (
            1.0 + half_width
        )


def run_convergence_study(
    photon_counts: Sequence[int],
    replicates: int,
    *,
    first_reflectivity: float = 0.5,
    second_reflectivity: float = 0.5,
    phase: float = 0.0,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> ConvergenceStudy:
    """Repeat each batch size ``replicates`` times with independent photons."""
    counts = tuple(validate_trial_count(count) for count in photon_counts)
    if not counts:
        raise ValueError("photon_counts must contain at least one batch size.")
    repeats = validate_trial_count(replicates)
    generator = resolve_rng(rng, seed)

    means: dict[str, list[float]] = {label: [] for label in OUTCOME_LABELS}
    rmse: dict[str, list[float]] = {label: [] for label in OUTCOME_LABELS}
    standard: dict[str, list[float]] = {label: [] for label in OUTCOME_LABELS}
    for count in counts:
        batches = [
            run_ev_trials(
                count,
                first_reflectivity=first_reflectivity,
                second_reflectivity=second_reflectivity,
                phase=phase,
                rng=generator,
            )
            for _ in range(repeats)
        ]
        for label in OUTCOME_LABELS:
            observed = np.array([item.observed_frequencies[label] for item in batches])
            theory = batches[0].theoretical_probabilities[label]
            means[label].append(float(observed.mean()))
            rmse[label].append(float(np.sqrt(np.mean((observed - theory) ** 2))))
            standard[label].append(batches[0].standard_errors[label])
    return ConvergenceStudy(
        first_beam_splitter_reflectivity=float(first_reflectivity),
        second_beam_splitter_reflectivity=float(second_reflectivity),
        phase=float(phase),
        replicates=repeats,
        photon_counts=counts,
        mean_frequencies=means,
        rmse=rmse,
        standard_errors=standard,
    )
