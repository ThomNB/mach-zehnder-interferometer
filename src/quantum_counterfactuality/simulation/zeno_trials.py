"""Sampling of the Zeno interrogation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from quantum_counterfactuality.core.arrays import (
    readonly_float_mapping,
    readonly_int_mapping,
)
from quantum_counterfactuality.core.validation import validate_trial_count
from quantum_counterfactuality.experiments.noisy_interferometer import NoiseModel
from quantum_counterfactuality.experiments.zeno import simulate_zeno
from quantum_counterfactuality.simulation.monte_carlo import resolve_rng
from quantum_counterfactuality.simulation.statistics import sample_outcomes


@dataclass(frozen=True)
class ZenoMonteCarloResult:
    """Immutable five-outcome statistics for one Zeno setting."""

    beam_splitters: int
    phase: float
    object_absorption: float
    noise: NoiseModel
    n_trials: int
    counts: Mapping[str, int]
    observed_frequencies: Mapping[str, float]
    theoretical_probabilities: Mapping[str, float]
    absolute_errors: Mapping[str, float]
    standard_errors: Mapping[str, float]

    def __post_init__(self) -> None:
        """Defensively freeze all outcome mappings."""
        object.__setattr__(self, "counts", readonly_int_mapping(self.counts))
        for name in (
            "observed_frequencies",
            "theoretical_probabilities",
            "absolute_errors",
            "standard_errors",
        ):
            object.__setattr__(self, name, readonly_float_mapping(getattr(self, name)))


def run_zeno_trials(
    n_trials: int,
    beam_splitters: int,
    phase: float = 0.0,
    *,
    object_absorption: float = 1.0,
    noise: NoiseModel = NoiseModel(),
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> ZenoMonteCarloResult:
    """Send independent photons through one Zeno setting."""
    trials = validate_trial_count(n_trials)
    generator = resolve_rng(rng, seed)
    result = simulate_zeno(
        beam_splitters,
        phase,
        object_absorption=object_absorption,
        noise=noise,
    )
    return ZenoMonteCarloResult(
        beam_splitters=result.beam_splitters,
        phase=result.phase,
        object_absorption=result.object_absorption,
        noise=noise,
        n_trials=trials,
        **sample_outcomes(result.outcome_probabilities, trials, generator),
    )
