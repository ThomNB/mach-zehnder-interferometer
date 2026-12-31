"""Reproducible photon-by-photon sampling of the Elitzur-Vaidman experiment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, TypeAlias, cast

import numpy as np

from quantum_counterfactuality.core.arrays import (
    readonly_float_mapping,
    readonly_int_mapping,
)
from quantum_counterfactuality.core.validation import validate_trial_count
from quantum_counterfactuality.experiments.elitzur_vaidman import (
    OUTCOME_LABELS,
    simulate_elitzur_vaidman,
)
from quantum_counterfactuality.simulation.monte_carlo import resolve_rng

OutcomeLabel: TypeAlias = Literal["D0", "D1", "ABSORBED"]


@dataclass(frozen=True)
class EVMonteCarloResult:
    """Immutable three-outcome statistics with an absorber in the lower arm.

    ``observed_efficiency`` is ``D0 / (D0 + ABSORBED)`` from the counts, with a
    binomial standard error over the conclusive photons only. Both are ``None``
    when no photon was conclusive.
    """

    first_beam_splitter_reflectivity: float
    second_beam_splitter_reflectivity: float
    phase: float
    n_trials: int
    counts: Mapping[str, int]
    observed_frequencies: Mapping[str, float]
    theoretical_probabilities: Mapping[str, float]
    absolute_errors: Mapping[str, float]
    standard_errors: Mapping[str, float]
    observed_efficiency: float | None
    efficiency_standard_error: float | None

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


@dataclass(frozen=True)
class RepeatedInterrogationResult:
    """Fate of many identical objects, each probed until a conclusive photon.

    ``unresolved`` objects were still inconclusive after ``max_photons``.
    """

    first_beam_splitter_reflectivity: float
    second_beam_splitter_reflectivity: float
    phase: float
    n_objects: int
    max_photons: int
    found_without_absorption: int
    absorbed: int
    unresolved: int
    photons_sent: int

    @property
    def interaction_free_fraction(self) -> float | None:
        """Fraction of resolved objects that were found without absorption."""
        resolved = self.found_without_absorption + self.absorbed
        return self.found_without_absorption / resolved if resolved else None

    @property
    def mean_photons(self) -> float:
        """Average number of photons sent per object."""
        return self.photons_sent / self.n_objects


def run_ev_single_trial(
    *,
    first_reflectivity: float = 0.5,
    second_reflectivity: float = 0.5,
    phase: float = 0.0,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> OutcomeLabel:
    """Sample the outcome of one photon with the absorber present."""
    generator = resolve_rng(rng, seed)
    probabilities = _outcome_vector(first_reflectivity, second_reflectivity, phase)
    index = int(np.argmax(generator.multinomial(1, probabilities)))
    return cast(OutcomeLabel, OUTCOME_LABELS[index])


def run_ev_trials(
    n_trials: int,
    *,
    first_reflectivity: float = 0.5,
    second_reflectivity: float = 0.5,
    phase: float = 0.0,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> EVMonteCarloResult:
    """Send ``n_trials`` independent photons at a (replaced) absorber."""
    trials = validate_trial_count(n_trials)
    generator = resolve_rng(rng, seed)
    vector = _outcome_vector(first_reflectivity, second_reflectivity, phase)
    sampled = generator.multinomial(trials, vector)

    counts = dict(zip(OUTCOME_LABELS, sampled.tolist(), strict=True))
    theory = dict(zip(OUTCOME_LABELS, vector, strict=True))
    observed = {label: counts[label] / trials for label in OUTCOME_LABELS}
    conclusive = counts["D0"] + counts["ABSORBED"]
    efficiency = counts["D0"] / conclusive if conclusive else None
    return EVMonteCarloResult(
        first_beam_splitter_reflectivity=float(first_reflectivity),
        second_beam_splitter_reflectivity=float(second_reflectivity),
        phase=float(phase),
        n_trials=trials,
        counts=counts,
        observed_frequencies=observed,
        theoretical_probabilities=theory,
        absolute_errors={
            label: abs(observed[label] - theory[label]) for label in OUTCOME_LABELS
        },
        standard_errors={
            label: float(np.sqrt(theory[label] * (1.0 - theory[label]) / trials))
            for label in OUTCOME_LABELS
        },
        observed_efficiency=efficiency,
        efficiency_standard_error=(
            None
            if efficiency is None
            else float(np.sqrt(efficiency * (1.0 - efficiency) / conclusive))
        ),
    )


def run_repeated_interrogation(
    n_objects: int,
    *,
    first_reflectivity: float = 0.5,
    second_reflectivity: float = 0.5,
    phase: float = 0.0,
    max_photons: int = 10_000,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> RepeatedInterrogationResult:
    """Probe each object with one photon at a time until ``D0`` or absorption.

    This simulates the protocol itself: objects whose photon ended in ``D1`` go
    on to the next round. It therefore tests, rather than assumes, that the
    interaction-free fraction equals ``success / (success + absorption)``.
    """
    objects = validate_trial_count(n_objects)
    photon_limit = validate_trial_count(max_photons)
    generator = resolve_rng(rng, seed)
    probabilities = _outcome_vector(first_reflectivity, second_reflectivity, phase)

    pending, found, absorbed, photons = objects, 0, 0, 0
    for _ in range(photon_limit):
        photons += pending
        clicked, pending, lost = generator.multinomial(pending, probabilities).tolist()
        found += clicked
        absorbed += lost
        if pending == 0:
            break
    return RepeatedInterrogationResult(
        first_beam_splitter_reflectivity=float(first_reflectivity),
        second_beam_splitter_reflectivity=float(second_reflectivity),
        phase=float(phase),
        n_objects=objects,
        max_photons=photon_limit,
        found_without_absorption=found,
        absorbed=absorbed,
        unresolved=pending,
        photons_sent=photons,
    )


def _outcome_vector(
    first_reflectivity: float,
    second_reflectivity: float,
    phase: float,
) -> list[float]:
    probabilities = simulate_elitzur_vaidman(
        first_reflectivity,
        second_reflectivity,
        phase,
    ).outcome_probabilities
    return [probabilities[label] for label in OUTCOME_LABELS]
