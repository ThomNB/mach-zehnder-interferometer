"""What a ``D0`` click is worth as evidence for an unseen absorber.

``D0`` is the signal port. Every figure of merit compares two complete
experiments with identical optics: one with the absorber in the lower arm and
one with the arm empty. Nothing here evolves a quantum state.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from numpy.typing import ArrayLike, NDArray

from quantum_counterfactuality.core.arrays import readonly_float
from quantum_counterfactuality.core.validation import (
    validate_probability,
    validate_reflectivity,
)
from quantum_counterfactuality.experiments.elitzur_vaidman import (
    simulate_elitzur_vaidman,
)
from quantum_counterfactuality.experiments.mach_zehnder import simulate_mach_zehnder


@dataclass(frozen=True)
class InteractionFreeAssessment:
    """Figures of merit for one optical setting.

    ``success_probability``, ``absorption_probability`` and
    ``inconclusive_probability`` are per incident photon with the object
    present. ``false_positive_probability`` is ``P(D0)`` with the arm empty.

    ``efficiency`` is ``success / (success + absorption)``. It equals the chance
    that an object is eventually found without absorption when photons are sent
    until one is conclusive, which costs ``expected_photons`` on average. Both
    are ``None`` when no photon can ever be conclusive (``R1 = 1``, ``R2 = 0``).

    ``posterior_object_probability`` is ``P(object | D0)`` for the given prior,
    or ``None`` when ``D0`` cannot click under either hypothesis.
    """

    success_probability: float
    absorption_probability: float
    inconclusive_probability: float
    false_positive_probability: float
    efficiency: float | None
    expected_photons: float | None
    prior_object_probability: float
    posterior_object_probability: float | None
    dark_port_calibrated: bool


def dark_port_reflectivity(first_reflectivity: float) -> float:
    """Return the ``R2 = 1 - R1`` that keeps ``D0`` dark at zero phase.

    With the arm empty and ``phi = 0`` the ``D0`` amplitude is
    ``sqrt(R1*R2) - sqrt((1-R1)*(1-R2))``, which vanishes only for this ``R2``.
    """
    return 1.0 - validate_reflectivity(first_reflectivity, name="first_reflectivity")


def assess_interaction_free_measurement(
    first_reflectivity: float = 0.5,
    second_reflectivity: float = 0.5,
    phase: float = 0.0,
    *,
    prior_object_probability: float = 0.5,
    false_positive_tolerance: float = 0.0,
) -> InteractionFreeAssessment:
    """Compare the object-present and empty-arm experiments for one setting.

    ``false_positive_tolerance`` is an experimental acceptance threshold for the
    dark port. It is separate from every numerical tolerance, and its default of
    zero means that only an exactly dark ``D0`` proves an object is present.
    """
    prior = validate_probability(
        prior_object_probability,
        name="prior_object_probability",
    )
    tolerance = validate_probability(
        false_positive_tolerance,
        name="false_positive_tolerance",
    )
    present = simulate_elitzur_vaidman(
        first_reflectivity,
        second_reflectivity,
        phase,
    ).outcome_probabilities
    false_positive = simulate_mach_zehnder(
        first_reflectivity,
        second_reflectivity,
        phase,
    ).detector_probabilities["D0"]

    success, absorbed = present["D0"], present["ABSORBED"]
    conclusive = success + absorbed
    evidence = success * prior + false_positive * (1.0 - prior)
    return InteractionFreeAssessment(
        success_probability=success,
        absorption_probability=absorbed,
        inconclusive_probability=present["D1"],
        false_positive_probability=false_positive,
        efficiency=success / conclusive if conclusive > 0.0 else None,
        expected_photons=1.0 / conclusive if conclusive > 0.0 else None,
        prior_object_probability=prior,
        posterior_object_probability=(
            success * prior / evidence if evidence > 0.0 else None
        ),
        dark_port_calibrated=false_positive <= tolerance,
    )


@dataclass(frozen=True)
class ReflectivityScan:
    """Read-only curves along the calibrated line ``R2 = 1 - R1``, ``phi = 0``.

    Undefined efficiencies and photon numbers are ``nan``.
    """

    first_reflectivities: NDArray[np.float64]
    success: NDArray[np.float64]
    absorption: NDArray[np.float64]
    inconclusive: NDArray[np.float64]
    efficiency: NDArray[np.float64]
    expected_photons: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Defensively freeze all curves."""
        freeze_arrays(self)


@dataclass(frozen=True)
class PhaseErrorScan:
    """Read-only ``D0`` evidence curves versus an uncorrected phase error.

    ``posteriors`` has one row per entry of ``priors``.
    """

    first_beam_splitter_reflectivity: float
    phases: NDArray[np.float64]
    true_positive: NDArray[np.float64]
    false_positive: NDArray[np.float64]
    priors: NDArray[np.float64]
    posteriors: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Defensively freeze all curves."""
        freeze_arrays(self)


def scan_dark_port_reflectivity(first_reflectivities: ArrayLike) -> ReflectivityScan:
    """Assess every ``R1`` with the interferometer kept calibrated."""
    values = finite_vector(first_reflectivities, name="first_reflectivities")
    rows = [
        assess_interaction_free_measurement(value, dark_port_reflectivity(value))
        for value in values.tolist()
    ]
    return ReflectivityScan(
        first_reflectivities=values,
        success=[row.success_probability for row in rows],
        absorption=[row.absorption_probability for row in rows],
        inconclusive=[row.inconclusive_probability for row in rows],
        efficiency=[nan_if_none(row.efficiency) for row in rows],
        expected_photons=[nan_if_none(row.expected_photons) for row in rows],
    )


def scan_phase_error(
    phases: ArrayLike,
    *,
    first_reflectivity: float = 0.5,
    priors: ArrayLike = (0.5,),
) -> PhaseErrorScan:
    """Track ``D0`` evidence as the phase drifts away from calibration."""
    phase_values = finite_vector(phases, name="phases")
    prior_values = finite_vector(priors, name="priors")
    second_reflectivity = dark_port_reflectivity(first_reflectivity)
    rows = [
        [
            assess_interaction_free_measurement(
                first_reflectivity,
                second_reflectivity,
                phase,
                prior_object_probability=prior,
            )
            for phase in phase_values.tolist()
        ]
        for prior in prior_values.tolist()
    ]
    return PhaseErrorScan(
        first_beam_splitter_reflectivity=float(first_reflectivity),
        phases=phase_values,
        true_positive=[item.success_probability for item in rows[0]],
        false_positive=[item.false_positive_probability for item in rows[0]],
        priors=prior_values,
        posteriors=[
            [nan_if_none(item.posterior_object_probability) for item in row]
            for row in rows
        ],
    )


def freeze_arrays(record: object) -> None:
    """Replace every non-scalar field of a frozen record by a read-only array."""
    for field in fields(record):  # type: ignore[arg-type]
        value = getattr(record, field.name)
        if not isinstance(value, float):
            object.__setattr__(record, field.name, readonly_float(value))


def nan_if_none(value: float | None) -> float:
    """Return ``nan`` for an undefined figure of merit."""
    return float("nan") if value is None else value


def finite_vector(values: ArrayLike, *, name: str) -> NDArray[np.float64]:
    """Return a non-empty finite one-dimensional array of real numbers."""
    raw = np.asarray(values)
    if raw.dtype.kind not in {"i", "u", "f"}:
        raise TypeError(f"{name} must contain real numbers, not booleans.")
    vector = raw.astype(np.float64)
    if vector.ndim != 1 or vector.size == 0 or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be a non-empty finite one-dimensional array.")
    return vector
