"""Which scheme harms the object least for the same certainty?

Efficiency and evidence pull in opposite directions, so schemes are compared by
one number that combines them: how many photons the object absorbs while the
experimenter gains a factor of ten in certainty.

    dose per decade = P(absorbed) * ln(10) / D

``D`` is the Kullback-Leibler divergence between the detector records with and
without the object. By Wald's inequality no way of analyzing the records can do
better, and because information adds up, neither can switching between settings.
The best sequential test reaches this value as the demanded certainty grows.

Unlike in earlier phases the object does **not** announce an absorption here. An
absorbed photon simply never arrives, and the records have to show it.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Final, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from quantum_counterfactuality.analysis.interaction_free import (
    finite_vector,
    freeze_arrays,
)
from quantum_counterfactuality.core.arrays import readonly_float, readonly_float_mapping
from quantum_counterfactuality.core.validation import validate_probability
from quantum_counterfactuality.experiments.noisy_interferometer import NoiseModel
from quantum_counterfactuality.experiments.sweeps import (
    splitter_matrices,
    sweep_direct,
    sweep_single_pass,
    sweep_zeno,
    zeno_splitters,
)

RECORD_LABELS: Final[tuple[str, ...]] = ("D0", "D1", "BOTH", "NONE")
SCHEMES: Final[tuple[str, ...]] = ("direct", "single_pass", "zeno")

# Differences in information below this value are numerical noise.
_LEAST_INFORMATION: Final = 1e-13


def _whole_numbers(first: int, last: int, points: int) -> tuple[int, ...]:
    values = np.unique(np.geomspace(first, last, points).round().astype(int))
    return tuple(values.tolist())


# Search grids. The dose is flat around each optimum, so these are fine enough.
DIRECT_PASSES: Final = _whole_numbers(1, 2_000, 50)
REFLECTIVITIES: Final = tuple(np.linspace(0.0, 1.0, 51).tolist()) + (0.985, 0.995)
# Two beam splitters are a single pass, so the Zeno scheme starts at three.
BEAM_SPLITTERS: Final = _whole_numbers(3, 10_000, 48)
TURNS: Final = tuple(
    [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0]
)


@dataclass(frozen=True)
class SchemeOptimum:
    """The gentlest setting found for one scheme and what it costs.

    ``photon_present`` and ``photon_empty`` hold the photon's destinations in the
    order ``D0, D1, LOST, ABSORBED``.
    """

    scheme: str
    settings: Mapping[str, float]
    dose_per_decade: float
    photons_per_decade: float
    absorption_probability: float
    photon_present: NDArray[np.float64]
    photon_empty: NDArray[np.float64]
    noise: NoiseModel

    def __post_init__(self) -> None:
        """Defensively freeze array and mapping contents."""
        object.__setattr__(self, "settings", readonly_float_mapping(self.settings))
        for name in ("photon_present", "photon_empty"):
            object.__setattr__(self, name, readonly_float(getattr(self, name)))

    def least_dose(self, error: float) -> float:
        """Bound the mean absorbed photons of any test with this error rate.

        ``error`` limits both the false alarms and the misses.
        """
        return self.dose_per_decade * _decades(error)

    def least_photons(self, error: float) -> float:
        """Bound the mean photons sent by any test with this error rate."""
        return self.photons_per_decade * _decades(error)


@dataclass(frozen=True)
class SchemeMap:
    """Best dose per decade of every scheme over loss (columns) and dephasing."""

    losses: NDArray[np.float64]
    dephasings: NDArray[np.float64]
    direct: NDArray[np.float64]
    single_pass: NDArray[np.float64]
    zeno: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Defensively freeze all grids."""
        freeze_arrays(self)


def detector_records(
    photon: ArrayLike,
    noise: NoiseModel,
) -> NDArray[np.float64]:
    """Turn photon destinations into ``D0, D1, BOTH, NONE`` probabilities.

    Lost and absorbed photons look the same to the detectors.
    """
    destinations = np.asarray(photon, dtype=np.float64)
    dark = noise.dark_count_probability
    quiet = 1.0 - dark
    seen = 1.0 - (1.0 - noise.detector_efficiency) * quiet
    missed = 1.0 - seen
    at_d0, at_d1 = destinations[..., 0], destinations[..., 1]
    nowhere = destinations[..., 2] + destinations[..., 3]
    return np.stack(
        [
            at_d0 * seen * quiet + at_d1 * dark * missed + nowhere * dark * quiet,
            at_d1 * seen * quiet + at_d0 * dark * missed + nowhere * dark * quiet,
            (at_d0 + at_d1) * seen * dark + nowhere * dark**2,
            (at_d0 + at_d1) * missed * quiet + nowhere * quiet**2,
        ],
        axis=-1,
    )


def information_per_photon(
    present: ArrayLike,
    empty: ArrayLike,
) -> NDArray[np.float64]:
    """Return the mean evidence (in nats) for a present object per photon.

    It is infinite when some record can only occur with the object in place.
    """
    p, q = np.asarray(present, dtype=float), np.asarray(empty, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0.0, p * np.log(p / q), 0.0)
    information = terms.sum(axis=-1)
    return np.where(information > _LEAST_INFORMATION, information, 0.0)


def find_gentlest(
    scheme: str,
    *,
    noise: NoiseModel,
    object_absorption: float = 1.0,
    turns: Sequence[float] = TURNS,
) -> SchemeOptimum:
    """Return the setting of ``scheme`` with the smallest dose per decade.

    ``direct`` chooses how often the photon crosses the object, ``single_pass``
    chooses both beam splitters, and ``zeno`` chooses the number of beam splitters
    and how far they turn the photon. Pass ``turns=(1.0,)`` for the ideal angle.
    """
    absorption = validate_probability(object_absorption, name="object_absorption")
    names, axes, sweep = _family(scheme, tuple(turns))
    present = sweep(object_absorption=absorption, noise=noise)
    empty = sweep(object_absorption=0.0, noise=noise)
    information = information_per_photon(
        detector_records(present, noise),
        detector_records(empty, noise),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        photons = np.log(10.0) / information
        dose = np.where(information > 0.0, present[..., 3] * photons, np.inf)
    best = np.unravel_index(int(np.argmin(dose)), dose.shape)
    return SchemeOptimum(
        scheme=scheme,
        settings={
            name: axis[index]
            for name, axis, index in zip(names, axes, best, strict=True)
        },
        dose_per_decade=float(dose[best]),
        photons_per_decade=float(photons[best]),
        absorption_probability=float(present[best][3]),
        photon_present=present[best],
        photon_empty=empty[best],
        noise=noise,
    )


def compare_schemes(
    *,
    noise: NoiseModel,
    object_absorption: float = 1.0,
) -> dict[str, SchemeOptimum]:
    """Optimize every scheme for the same equipment and object."""
    return {
        scheme: find_gentlest(scheme, noise=noise, object_absorption=object_absorption)
        for scheme in SCHEMES
    }


def map_schemes(
    losses: ArrayLike,
    dephasings: ArrayLike,
    *,
    detector_efficiency: float = 0.7,
    dark_count_probability: float = 1e-4,
    object_absorption: float = 1.0,
) -> SchemeMap:
    """Optimize every scheme over a grid of loss and dephasing per pass."""
    columns = finite_vector(losses, name="losses")
    rows = finite_vector(dephasings, name="dephasings")
    cells = [
        [
            compare_schemes(
                noise=NoiseModel(
                    dephasing=dephasing,
                    upper_loss=loss,
                    lower_loss=loss,
                    detector_efficiency=detector_efficiency,
                    dark_count_probability=dark_count_probability,
                ),
                object_absorption=object_absorption,
            )
            for loss in columns.tolist()
        ]
        for dephasing in rows.tolist()
    ]
    return SchemeMap(
        losses=columns,
        dephasings=rows,
        **{
            scheme: [[cell[scheme].dose_per_decade for cell in row] for row in cells]
            for scheme in SCHEMES
        },
    )


def _family(scheme: str, turns: tuple[float, ...]):
    """Return setting names, their grids, and the matching sweep function."""
    if scheme == "direct":
        return (
            ("passes",),
            (DIRECT_PASSES,),
            lambda **physics: sweep_direct(DIRECT_PASSES, **physics),
        )
    if scheme == "single_pass":
        splitters = _single_pass_splitters()
        return (
            ("first_reflectivity", "second_reflectivity"),
            (REFLECTIVITIES, REFLECTIVITIES),
            lambda **physics: sweep_single_pass(splitters, splitters, **physics),
        )
    if scheme == "zeno":
        return (
            ("beam_splitters", "turn"),
            (BEAM_SPLITTERS, turns),
            lambda **physics: sweep_zeno(
                BEAM_SPLITTERS, _zeno_splitters(turns), **physics
            ),
        )
    raise ValueError(f"scheme must be one of {', '.join(SCHEMES)}.")


@lru_cache(maxsize=1)
def _single_pass_splitters() -> NDArray[np.complex128]:
    return splitter_matrices(REFLECTIVITIES)


@lru_cache(maxsize=4)
def _zeno_splitters(turns: tuple[float, ...]) -> NDArray[np.complex128]:
    return zeno_splitters(BEAM_SPLITTERS, turns)


def _decades(error: float) -> float:
    """Return the certainty that both error rates demand, in factors of ten."""
    value = validate_probability(error, name="error")
    if not 0.0 < value < 0.5:
        raise ValueError("error must lie strictly between 0 and 0.5.")
    return float((1.0 - 2.0 * value) * np.log10((1.0 - value) / value))
