"""How many weak looks are best, and what a click is worth after them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from quantum_counterfactuality.analysis.interaction_free import finite_vector
from quantum_counterfactuality.analysis.noisy_interaction_free import (
    NoisyAssessment,
    NoisyScan,
    collect_scan,
    compare_outcomes,
)
from quantum_counterfactuality.core.validation import validate_probability
from quantum_counterfactuality.experiments.noisy_interferometer import NoiseModel
from quantum_counterfactuality.experiments.zeno import (
    simulate_zeno,
    validate_beam_splitters,
)

# Maximizer of x^2/(e^x - 1), and that maximum times 4/pi^2. See estimate below.
_LOSS_TIMES_OPTIMUM = 1.5936
_EFFICIENCY_SCALE = 0.2625


@dataclass(frozen=True)
class ZenoOptimum:
    """The number of beam splitters with the best efficiency, and its merits.

    ``at_search_limit`` warns that more beam splitters might do better still.
    """

    beam_splitters: int
    assessment: NoisyAssessment
    at_search_limit: bool


def assess_zeno(
    beam_splitters: int,
    phase: float = 0.0,
    *,
    object_absorption: float = 1.0,
    noise: NoiseModel = NoiseModel(),
    prior_object_probability: float = 0.5,
) -> NoisyAssessment:
    """Compare the object with an empty arm in the same Zeno apparatus."""
    present, empty = (
        simulate_zeno(
            beam_splitters,
            phase,
            object_absorption=absorption,
            noise=noise,
        ).outcome_probabilities
        for absorption in (object_absorption, 0.0)
    )
    return compare_outcomes(
        present,
        empty,
        prior_object_probability=prior_object_probability,
    )


def scan_beam_splitters(
    beam_splitters: ArrayLike,
    phase: float = 0.0,
    *,
    object_absorption: float = 1.0,
    noise: NoiseModel = NoiseModel(),
) -> NoisyScan:
    """Assess each number of beam splitters with the same noise per pass."""
    values = finite_vector(beam_splitters, name="beam_splitters")
    if np.any(values != np.round(values)):
        raise ValueError("beam_splitters must contain whole numbers.")
    return collect_scan(
        values,
        [
            assess_zeno(
                int(count),
                phase,
                object_absorption=object_absorption,
                noise=noise,
            )
            for count in values
        ],
    )


def find_best_beam_splitters(
    *,
    minimum_likelihood_ratio: float,
    object_absorption: float = 1.0,
    noise: NoiseModel = NoiseModel(),
    maximum: int = 10_000,
) -> ZenoOptimum | None:
    """Return the most efficient trustworthy number of beam splitters.

    ``minimum_likelihood_ratio`` is how much one click must multiply the odds. It
    has no default because efficiency alone is the wrong target: after enough
    lossy passes no photon is left, ``D0`` only shows dark counts, and since those
    never touch the object the efficiency climbs to 100% while a click means
    nothing. ``None`` is returned when no setting is trustworthy enough.

    A logarithmic grid up to ``maximum`` locates the peak, which is then refined
    to a single whole number.
    """
    limit = validate_beam_splitters(maximum)
    cache: dict[int, NoisyAssessment] = {}

    def score(count: int) -> float:
        if count not in cache:
            cache[count] = assess_zeno(
                count,
                object_absorption=object_absorption,
                noise=noise,
            )
        found = cache[count]
        if (
            found.efficiency is None
            or found.likelihood_ratio is None
            or found.likelihood_ratio < minimum_likelihood_ratio
        ):
            return -1.0
        return found.efficiency

    low, high = 2, limit
    grid = np.unique(np.geomspace(low, high, 60).round().astype(int)).tolist()
    while True:
        best = max(range(len(grid)), key=lambda index: score(grid[index]))
        low = grid[max(best - 1, 0)]
        high = grid[min(best + 1, len(grid) - 1)]
        if high - low <= 2 * len(grid):
            break
        grid = np.unique(np.linspace(low, high, 40).round().astype(int)).tolist()
    winner = max(range(low, high + 1), key=score)
    if score(winner) < 0.0:
        return None
    return ZenoOptimum(winner, cache[winner], at_search_limit=winner == limit)


def estimate_best_beam_splitters(loss: float) -> float:
    """Estimate the most efficient number for small equal loss per pass.

    With ``x = loss * N``, the ratio of success to absorption approaches
    ``4/(pi^2 * loss) * x^2/(e^x - 1)``, which peaks at ``x = 1.5936``.
    """
    value = validate_probability(loss, name="loss")
    return float("inf") if value == 0.0 else _LOSS_TIMES_OPTIMUM / value


def estimate_best_efficiency(loss: float, detector_efficiency: float = 1.0) -> float:
    """Estimate the efficiency at that optimum: ``1/(1 + loss/(0.2625*eta_d))``."""
    value = validate_probability(loss, name="loss")
    detected = validate_probability(detector_efficiency, name="detector_efficiency")
    scale = _EFFICIENCY_SCALE * detected
    return 0.0 if scale == 0.0 else scale / (scale + value)
