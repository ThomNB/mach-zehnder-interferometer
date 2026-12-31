"""Simulated experiments that stop as soon as they are certain enough.

Photons are sent one at a time and the evidence of every record is added up.
Wald's sequential probability ratio test stops at the first moment the evidence
reaches either limit. For given error rates no other test needs fewer photons on
average, so every scheme is judged by its own best decision rule.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quantum_counterfactuality.analysis.comparison import (
    SchemeOptimum,
    detector_records,
)
from quantum_counterfactuality.core.validation import (
    validate_probability,
    validate_trial_count,
)
from quantum_counterfactuality.simulation.monte_carlo import resolve_rng


@dataclass(frozen=True)
class SequentialResult:
    """Outcome of many independent sequential experiments.

    ``correct`` is the fraction that reached the right verdict, and ``unharmed``
    the fraction that did so before the object absorbed anything. Standard errors
    refer to the two means. ``undecided`` runs hit the photon limit, so their
    presence means that both means are too low.
    """

    scheme: str
    object_present: bool
    error: float
    n_runs: int
    mean_photons: float
    photons_standard_error: float
    mean_absorbed: float
    absorbed_standard_error: float
    correct: float
    unharmed: float
    undecided: int


def run_sequential_test(
    optimum: SchemeOptimum,
    *,
    error: float = 0.01,
    object_present: bool = True,
    n_runs: int = 20_000,
    max_photons: int = 100_000,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> SequentialResult:
    """Repeat the sequential test with an object in place or an empty arm.

    ``error`` is the allowed probability of each kind of wrong verdict.
    """
    allowed = validate_probability(error, name="error")
    if not 0.0 < allowed < 0.5:
        raise ValueError("error must lie strictly between 0 and 0.5.")
    runs = validate_trial_count(n_runs)
    limit = validate_trial_count(max_photons)
    generator = resolve_rng(rng, seed)

    # Joint outcomes: four records without and four with an absorption.
    truth = optimum.photon_present if object_present else optimum.photon_empty
    spared, taken = truth.copy(), np.zeros(4)
    spared[3], taken[3] = 0.0, truth[3]
    joint = np.concatenate(
        [detector_records(part, optimum.noise) for part in (spared, taken)]
    )
    steps = np.cumsum(joint / joint.sum())

    present = detector_records(optimum.photon_present, optimum.noise)
    empty = detector_records(optimum.photon_empty, optimum.noise)
    with np.errstate(divide="ignore", invalid="ignore"):
        evidence_of = np.log(present) - np.log(empty)
    target = float(np.log((1.0 - allowed) / allowed))

    evidence = np.zeros(runs)
    photons = np.zeros(runs, dtype=np.int64)
    absorbed = np.zeros(runs, dtype=np.int64)
    active = np.arange(runs)
    for _ in range(limit):
        outcome = np.searchsorted(steps, generator.random(active.size), side="right")
        outcome = np.minimum(outcome, 7)
        photons[active] += 1
        absorbed[active] += outcome >= 4
        evidence[active] += evidence_of[outcome % 4]
        active = active[np.abs(evidence[active]) < target]
        if active.size == 0:
            break
    right = evidence >= target if object_present else evidence <= -target
    return SequentialResult(
        scheme=optimum.scheme,
        object_present=object_present,
        error=allowed,
        n_runs=runs,
        mean_photons=float(photons.mean()),
        photons_standard_error=float(photons.std() / np.sqrt(runs)),
        mean_absorbed=float(absorbed.mean()),
        absorbed_standard_error=float(absorbed.std() / np.sqrt(runs)),
        correct=float(right.mean()),
        unharmed=float(np.mean(right & (absorbed == 0))),
        undecided=int(active.size),
    )
