"""Sampling of the imperfect interferometer, with an object or an empty arm."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from quantum_counterfactuality.core.arrays import (
    readonly_float_mapping,
    readonly_int_mapping,
)
from quantum_counterfactuality.core.validation import validate_trial_count
from quantum_counterfactuality.experiments.noisy_interferometer import (
    NoiseModel,
    simulate_noisy_interferometer,
)
from quantum_counterfactuality.simulation.ev_trials import RepeatedInterrogationResult
from quantum_counterfactuality.simulation.monte_carlo import resolve_rng
from quantum_counterfactuality.simulation.statistics import interrogate, sample_outcomes


@dataclass(frozen=True)
class NoisyMonteCarloResult:
    """Immutable five-outcome statistics for one imperfect setting."""

    first_beam_splitter_reflectivity: float
    second_beam_splitter_reflectivity: float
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


def run_noisy_trials(
    n_trials: int,
    *,
    first_reflectivity: float = 0.5,
    second_reflectivity: float = 0.5,
    phase: float = 0.0,
    object_absorption: float = 1.0,
    noise: NoiseModel = NoiseModel(),
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> NoisyMonteCarloResult:
    """Send independent photons through one imperfect setting."""
    trials = validate_trial_count(n_trials)
    generator = resolve_rng(rng, seed)
    result = simulate_noisy_interferometer(
        first_reflectivity,
        second_reflectivity,
        phase,
        object_absorption=object_absorption,
        noise=noise,
    )
    return NoisyMonteCarloResult(
        first_beam_splitter_reflectivity=result.first_beam_splitter_reflectivity,
        second_beam_splitter_reflectivity=result.second_beam_splitter_reflectivity,
        phase=result.phase,
        object_absorption=result.object_absorption,
        noise=noise,
        n_trials=trials,
        **sample_outcomes(result.outcome_probabilities, trials, generator),
    )


def run_noisy_interrogation(
    n_objects: int,
    *,
    first_reflectivity: float = 0.5,
    second_reflectivity: float = 0.5,
    phase: float = 0.0,
    object_absorption: float = 1.0,
    noise: NoiseModel = NoiseModel(),
    max_photons: int = 10_000,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> RepeatedInterrogationResult:
    """Probe each object until a lone ``D0`` click or an absorption.

    With ``object_absorption=0`` there is nothing to find, so every
    ``found_without_absorption`` is a false alarm and ``unresolved`` counts the
    empty arms that were correctly left unclaimed within the photon budget.
    """
    objects = validate_trial_count(n_objects)
    photon_limit = validate_trial_count(max_photons)
    generator = resolve_rng(rng, seed)
    result = simulate_noisy_interferometer(
        first_reflectivity,
        second_reflectivity,
        phase,
        object_absorption=object_absorption,
        noise=noise,
    )
    outcomes = result.outcome_probabilities
    clicked, absorbed, unresolved, photons = interrogate(
        objects,
        photon_limit,
        (
            outcomes["D0"],
            outcomes["ABSORBED"],
            outcomes["D1"] + outcomes["BOTH"] + outcomes["NONE"],
        ),
        generator,
    )
    return RepeatedInterrogationResult(
        first_beam_splitter_reflectivity=result.first_beam_splitter_reflectivity,
        second_beam_splitter_reflectivity=result.second_beam_splitter_reflectivity,
        phase=result.phase,
        n_objects=objects,
        max_photons=photon_limit,
        found_without_absorption=clicked,
        absorbed=absorbed,
        unresolved=unresolved,
        photons_sent=photons,
    )
