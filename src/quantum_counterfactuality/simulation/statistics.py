"""Multinomial sampling statistics shared by the photon experiments."""

from __future__ import annotations

from typing import Mapping, TypedDict

import numpy as np


class OutcomeStatistics(TypedDict):
    """Counts and errors for one batch, keyed by outcome."""

    counts: dict[str, int]
    observed_frequencies: dict[str, float]
    theoretical_probabilities: dict[str, float]
    absolute_errors: dict[str, float]
    standard_errors: dict[str, float]


def sample_outcomes(
    probabilities: Mapping[str, float],
    trials: int,
    rng: np.random.Generator,
) -> OutcomeStatistics:
    """Draw ``trials`` independent photons and compare them with theory."""
    theory = dict(probabilities)
    sampled = rng.multinomial(trials, list(theory.values())).tolist()
    counts = dict(zip(theory, sampled, strict=True))
    observed = {label: count / trials for label, count in counts.items()}
    return OutcomeStatistics(
        counts=counts,
        observed_frequencies=observed,
        theoretical_probabilities=theory,
        absolute_errors={label: abs(observed[label] - theory[label]) for label in theory},
        standard_errors={
            label: float(np.sqrt(value * (1.0 - value) / trials))
            for label, value in theory.items()
        },
    )


def interrogate(
    objects: int,
    max_photons: int,
    outcome_probabilities: tuple[float, float, float],
    rng: np.random.Generator,
) -> tuple[int, int, int, int]:
    """Probe each object until its photon is conclusive or the budget ends.

    ``outcome_probabilities`` are (click, absorbed, inconclusive). Returns the
    numbers of clicked, absorbed and unresolved objects and of photons sent.
    """
    pending, clicked, absorbed, photons = objects, 0, 0, 0
    for _ in range(max_photons):
        photons += pending
        clicks, losses, pending = rng.multinomial(pending, outcome_probabilities).tolist()
        clicked += clicks
        absorbed += losses
        if pending == 0:
            break
    return clicked, absorbed, pending, photons
