"""Reproducible single-photon sampling for the ideal Mach-Zehnder model."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping, TypeAlias, cast

import numpy as np
from numpy.typing import ArrayLike

from quantum_counterfactuality.core.validation import (
    DEFAULT_ATOL,
    DETECTOR_LABELS,
    validate_seed,
    validate_trial_count,
)
from quantum_counterfactuality.experiments.mach_zehnder import theoretical_probabilities

DetectorLabel: TypeAlias = Literal["D0", "D1"]


def _readonly_int_mapping(values: Mapping[str, int]) -> Mapping[str, int]:
    return MappingProxyType({key: int(value) for key, value in values.items()})


def _readonly_float_mapping(values: Mapping[str, float]) -> Mapping[str, float]:
    return MappingProxyType({key: float(value) for key, value in values.items()})


def _resolve_rng(
    rng: np.random.Generator | None,
    seed: int | None,
) -> np.random.Generator:
    if rng is not None and seed is not None:
        raise ValueError("Provide either rng or seed, not both.")
    if rng is not None:
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator.")
        return rng
    validated_seed = validate_seed(seed) if seed is not None else None
    return np.random.default_rng(validated_seed)


@dataclass(frozen=True)
class MonteCarloResult:
    """Immutable counts and statistics from repeated single-photon trials."""

    first_beam_splitter_reflectivity: float
    second_beam_splitter_reflectivity: float
    phase: float
    n_trials: int
    counts: Mapping[str, int]
    observed_frequencies: Mapping[str, float]
    theoretical_probabilities: Mapping[str, float]
    absolute_errors: Mapping[str, float]
    standard_errors: Mapping[str, float]

    def __post_init__(self) -> None:
        """Defensively freeze all detector mappings."""
        object.__setattr__(self, "counts", _readonly_int_mapping(self.counts))
        for field_name in (
            "observed_frequencies",
            "theoretical_probabilities",
            "absolute_errors",
            "standard_errors",
        ):
            object.__setattr__(
                self,
                field_name,
                _readonly_float_mapping(getattr(self, field_name)),
            )


def run_single_trial(
    *,
    first_reflectivity: float = 0.5,
    second_reflectivity: float = 0.5,
    phase: float = 0.0,
    input_state: ArrayLike | None = None,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    atol: float = DEFAULT_ATOL,
) -> DetectorLabel:
    """Sample one `D0` or `D1` detection from ideal theoretical probabilities."""
    generator = _resolve_rng(rng, seed)
    probabilities = theoretical_probabilities(
        first_reflectivity,
        second_reflectivity,
        phase,
        input_state,
        atol=atol,
    )
    detected = "D0" if generator.random() < probabilities["D0"] else "D1"
    return cast(DetectorLabel, detected)


def run_trials(
    n_trials: int,
    *,
    first_reflectivity: float = 0.5,
    second_reflectivity: float = 0.5,
    phase: float = 0.0,
    input_state: ArrayLike | None = None,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
    atol: float = DEFAULT_ATOL,
) -> MonteCarloResult:
    """Run repeated ideal detections and return counts and binomial statistics."""
    trial_count = validate_trial_count(n_trials)
    generator = _resolve_rng(rng, seed)
    probabilities = theoretical_probabilities(
        first_reflectivity,
        second_reflectivity,
        phase,
        input_state,
        atol=atol,
    )
    sampled_counts = generator.multinomial(
        trial_count,
        [probabilities["D0"], probabilities["D1"]],
    )
    counts = {
        detector: int(sampled_counts[index])
        for index, detector in enumerate(DETECTOR_LABELS)
    }
    observed_frequencies = {
        detector: counts[detector] / trial_count for detector in DETECTOR_LABELS
    }
    absolute_errors = {
        detector: abs(observed_frequencies[detector] - probabilities[detector])
        for detector in DETECTOR_LABELS
    }
    standard_errors = {
        detector: float(
            np.sqrt(
                probabilities[detector]
                * (1.0 - probabilities[detector])
                / trial_count
            )
        )
        for detector in DETECTOR_LABELS
    }

    return MonteCarloResult(
        first_beam_splitter_reflectivity=float(first_reflectivity),
        second_beam_splitter_reflectivity=float(second_reflectivity),
        phase=float(phase),
        n_trials=trial_count,
        counts=counts,
        observed_frequencies=observed_frequencies,
        theoretical_probabilities=probabilities,
        absolute_errors=absolute_errors,
        standard_errors=standard_errors,
    )
