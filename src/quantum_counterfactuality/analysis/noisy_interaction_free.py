"""How much a ``D0`` click is worth when the apparatus is imperfect.

Two numbers are needed. *Efficiency* says how gently the object is found.
*Likelihood ratio* says whether a click means anything. Efficiency alone is
misleading: a detector that clicks at random still "finds" objects gently.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

from quantum_counterfactuality.analysis.interaction_free import (
    finite_vector,
    freeze_arrays,
    nan_if_none,
)
from quantum_counterfactuality.core.validation import (
    validate_phase,
    validate_probability,
    validate_reflectivity,
)
from quantum_counterfactuality.experiments.noisy_interferometer import (
    NoiseModel,
    simulate_noisy_interferometer,
)


@dataclass(frozen=True)
class NoisyAssessment:
    """Figures of merit for one imperfect setting, per incident photon.

    ``success_probability`` is a lone ``D0`` click with the object unharmed.
    ``false_positive_probability`` is the same record with the arm empty.
    ``likelihood_ratio`` is their quotient, the factor by which one click
    multiplies the odds that an object is there: ``inf`` when an empty arm never
    clicks ``D0``, ``None`` when ``D0`` never clicks at all.
    """

    success_probability: float
    absorption_probability: float
    inconclusive_probability: float
    false_positive_probability: float
    efficiency: float | None
    likelihood_ratio: float | None
    prior_object_probability: float
    posterior_object_probability: float | None


def assess_noisy_measurement(
    first_reflectivity: float = 0.5,
    second_reflectivity: float = 0.5,
    phase: float = 0.0,
    *,
    object_absorption: float = 1.0,
    noise: NoiseModel = NoiseModel(),
    prior_object_probability: float = 0.5,
) -> NoisyAssessment:
    """Compare the object with an empty arm in the same imperfect apparatus."""
    present, empty = (
        simulate_noisy_interferometer(
            first_reflectivity,
            second_reflectivity,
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


def compare_outcomes(
    present: Mapping[str, float],
    empty: Mapping[str, float],
    *,
    prior_object_probability: float = 0.5,
) -> NoisyAssessment:
    """Assess any scheme from its two five-outcome distributions."""
    prior = validate_probability(
        prior_object_probability,
        name="prior_object_probability",
    )
    success, absorbed, false_positive = present["D0"], present["ABSORBED"], empty["D0"]
    conclusive = success + absorbed
    evidence = success * prior + false_positive * (1.0 - prior)
    if false_positive > 0.0:
        likelihood_ratio = success / false_positive
    else:
        likelihood_ratio = float("inf") if success > 0.0 else None
    return NoisyAssessment(
        success_probability=success,
        absorption_probability=absorbed,
        inconclusive_probability=present["D1"] + present["BOTH"] + present["NONE"],
        false_positive_probability=false_positive,
        efficiency=success / conclusive if conclusive > 0.0 else None,
        likelihood_ratio=likelihood_ratio,
        prior_object_probability=prior,
        posterior_object_probability=(
            success * prior / evidence if evidence > 0.0 else None
        ),
    )


def recalibrated_reflectivity(
    first_reflectivity: float,
    *,
    upper_loss: float = 0.0,
    lower_loss: float = 0.0,
) -> float:
    """Return the ``R2`` that restores a dark ``D0`` despite unequal arm loss.

    It matches the two surviving amplitudes at ``D0``. Without loss, or with
    equal loss, it is the familiar ``1 - R1``.
    """
    return _matched_reflectivity(first_reflectivity, upper_loss, lower_loss, 1.0)


def most_informative_reflectivity(
    first_reflectivity: float,
    phase: float = 0.0,
    *,
    noise: NoiseModel = NoiseModel(),
) -> float:
    """Return the ``R2`` whose ``D0`` click has the largest likelihood ratio.

    Assumes a perfect absorber and ignores dark counts. With effective
    visibility ``V = (1 - dephasing) * cos(phase)`` the best ratio is
    ``1/(1 - V^2)`` instead of the calibrated ``1/(2*(1 - V))``: better by
    ``2/(1 + V)``, so by less than a factor of two while ``V`` is positive.
    """
    visibility = (1.0 - noise.dephasing) * np.cos(validate_phase(phase))
    if visibility <= 0.0:
        return 1.0
    return _matched_reflectivity(
        first_reflectivity,
        noise.upper_loss,
        noise.lower_loss,
        float(visibility),
    )


def _matched_reflectivity(
    first_reflectivity: float,
    upper_loss: float,
    lower_loss: float,
    amplitude_ratio: float,
) -> float:
    """Solve for ``R2`` with lower/upper ``D0`` amplitudes in the given ratio."""
    r1 = validate_reflectivity(first_reflectivity, name="first_reflectivity")
    upper = r1 * (1.0 - validate_probability(upper_loss, name="upper_loss"))
    lower = (1.0 - r1) * (1.0 - validate_probability(lower_loss, name="lower_loss"))
    denominator = lower + amplitude_ratio**2 * upper
    if denominator == 0.0:
        raise ValueError("No light reaches the second beam splitter.")
    return lower / denominator


@dataclass(frozen=True)
class NoisyScan:
    """Read-only figures of merit along one varied setting.

    Undefined values are ``nan`` and certain evidence is ``inf``.
    """

    values: NDArray[np.float64]
    success: NDArray[np.float64]
    absorption: NDArray[np.float64]
    false_positive: NDArray[np.float64]
    efficiency: NDArray[np.float64]
    likelihood_ratio: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Defensively freeze all curves."""
        freeze_arrays(self)


@dataclass(frozen=True)
class EvidenceMap:
    """Efficiency and evidence over dephasing (columns) and dark counts (rows)."""

    first_beam_splitter_reflectivity: float
    dephasings: NDArray[np.float64]
    dark_counts: NDArray[np.float64]
    efficiency: NDArray[np.float64]
    likelihood_ratio: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Defensively freeze all grids."""
        freeze_arrays(self)


def scan_noisy_reflectivity(
    first_reflectivities: ArrayLike,
    *,
    noise: NoiseModel = NoiseModel(),
) -> NoisyScan:
    """Vary ``R1`` while ``R2`` keeps the empty arm as dark as loss allows."""
    values = finite_vector(first_reflectivities, name="first_reflectivities")
    return collect_scan(
        values,
        [
            assess_noisy_measurement(
                r1,
                recalibrated_reflectivity(
                    r1,
                    upper_loss=noise.upper_loss,
                    lower_loss=noise.lower_loss,
                ),
                noise=noise,
            )
            for r1 in values.tolist()
        ],
    )


def scan_object_absorption(
    absorptions: ArrayLike,
    *,
    first_reflectivity: float = 0.5,
    noise: NoiseModel = NoiseModel(),
) -> NoisyScan:
    """Vary how strongly the object absorbs, from transparent to perfect."""
    values = finite_vector(absorptions, name="absorptions")
    second = recalibrated_reflectivity(
        first_reflectivity,
        upper_loss=noise.upper_loss,
        lower_loss=noise.lower_loss,
    )
    return collect_scan(
        values,
        [
            assess_noisy_measurement(
                first_reflectivity,
                second,
                object_absorption=absorption,
                noise=noise,
            )
            for absorption in values.tolist()
        ],
    )


def map_evidence(
    dephasings: ArrayLike,
    dark_counts: ArrayLike,
    *,
    first_reflectivity: float = 0.5,
    noise: NoiseModel = NoiseModel(),
) -> EvidenceMap:
    """Assess a calibrated setting over a grid of the two evidence killers.

    ``noise`` supplies the loss and detector efficiency shared by all cells.
    """
    columns = finite_vector(dephasings, name="dephasings")
    rows = finite_vector(dark_counts, name="dark_counts")
    second = recalibrated_reflectivity(
        first_reflectivity,
        upper_loss=noise.upper_loss,
        lower_loss=noise.lower_loss,
    )
    grid = [
        [
            assess_noisy_measurement(
                first_reflectivity,
                second,
                noise=replace(noise, dephasing=column, dark_count_probability=row),
            )
            for column in columns.tolist()
        ]
        for row in rows.tolist()
    ]
    return EvidenceMap(
        first_beam_splitter_reflectivity=float(first_reflectivity),
        dephasings=columns,
        dark_counts=rows,
        efficiency=[[nan_if_none(cell.efficiency) for cell in row] for row in grid],
        likelihood_ratio=[
            [nan_if_none(cell.likelihood_ratio) for cell in row] for row in grid
        ],
    )


def collect_scan(
    values: NDArray[np.float64],
    assessments: list[NoisyAssessment],
) -> NoisyScan:
    """Arrange one assessment per scanned value into read-only curves."""
    return NoisyScan(
        values=values,
        success=[item.success_probability for item in assessments],
        absorption=[item.absorption_probability for item in assessments],
        false_positive=[item.false_positive_probability for item in assessments],
        efficiency=[nan_if_none(item.efficiency) for item in assessments],
        likelihood_ratio=[nan_if_none(item.likelihood_ratio) for item in assessments],
    )
