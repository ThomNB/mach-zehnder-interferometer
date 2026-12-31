"""Photon destinations for whole grids of settings at once.

These functions use the same channel matrices as the single-setting engines and
exist only for speed: comparing schemes fairly means optimizing every free
setting of each one, which takes thousands of evaluations per noise level.

Every result ends with an axis of length four in the order of ``PHOTON_LABELS``.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from quantum_counterfactuality.core.density_matrix import (
    DIMENSION,
    channel_matrix,
    density_from_path_state,
    embed_path_operator,
)
from quantum_counterfactuality.core.operators import beam_splitter
from quantum_counterfactuality.core.states import lower_path_state, upper_path_state
from quantum_counterfactuality.experiments.noisy_interferometer import NoiseModel
from quantum_counterfactuality.experiments.zeno import (
    optics_matrix,
    validate_beam_splitters,
)

_POPULATIONS = np.arange(DIMENSION) * (DIMENSION + 1)


def splitter_matrices(reflectivities: Sequence[float]) -> NDArray[np.complex128]:
    """Return one channel matrix per beam splitter reflectivity."""
    return np.array(
        [
            channel_matrix([embed_path_operator(beam_splitter(float(value)))])
            for value in reflectivities
        ]
    )


def sweep_direct(
    passes: Sequence[int],
    *,
    object_absorption: float,
    noise: NoiseModel,
) -> NDArray[np.float64]:
    """Shine the photon straight through the object's arm, once or repeatedly.

    There is no interference: the photon starts and stays in the lower arm and
    is looked for at ``D1``. The result has shape ``(passes, 4)``.
    """
    optics = optics_matrix(object_absorption, noise)
    start = density_from_path_state(lower_path_state()).reshape(-1)
    return np.array(
        [_populations(np.linalg.matrix_power(optics, int(n)) @ start) for n in passes]
    )


def sweep_single_pass(
    first: NDArray[np.complex128],
    second: NDArray[np.complex128],
    *,
    object_absorption: float,
    noise: NoiseModel,
) -> NDArray[np.float64]:
    """Combine every first with every second beam splitter around one pass.

    ``first`` and ``second`` come from :func:`splitter_matrices`. The result has
    shape ``(first, second, 4)``.
    """
    start = density_from_path_state(upper_path_state()).reshape(-1)
    arriving = (first @ start) @ optics_matrix(object_absorption, noise).T
    readout = second[:, _POPULATIONS, :]
    return _clean(np.einsum("spk,fk->fsp", readout, arriving).real)


def zeno_splitters(
    counts: Sequence[int],
    turns: Sequence[float],
) -> NDArray[np.complex128]:
    """Return beam splitters with angle ``turn * pi / (2N)``.

    ``turn = 1`` is the ideal scheme, whose photon fully changes arms when the
    lower arm is empty. The result has shape ``(counts, turns, 16, 16)``.
    """
    return np.array(
        [
            splitter_matrices(
                [
                    np.cos(turn * np.pi / (2.0 * validate_beam_splitters(count))) ** 2
                    for turn in turns
                ]
            )
            for count in counts
        ]
    )


def sweep_zeno(
    counts: Sequence[int],
    splitters: NDArray[np.complex128],
    *,
    object_absorption: float,
    noise: NoiseModel,
) -> NDArray[np.float64]:
    """Evaluate every number of beam splitters with every turn.

    ``splitters`` comes from :func:`zeno_splitters` for the same ``counts``. The
    result has shape ``(counts, turns, 4)``.
    """
    optics = optics_matrix(object_absorption, noise)
    start = density_from_path_state(upper_path_state()).reshape(-1)
    rows = []
    for count, stack in zip(counts, splitters, strict=True):
        passes = np.linalg.matrix_power(stack @ optics, int(count) - 1)
        rows.append(_populations((passes @ (stack @ start)[..., None])[..., 0]))
    return np.array(rows)


def _populations(flat: NDArray[np.complex128]) -> NDArray[np.float64]:
    return _clean(flat[..., _POPULATIONS].real)


def _clean(populations: NDArray[np.float64]) -> NDArray[np.float64]:
    """Remove negative roundoff and restore exact normalization."""
    clipped = np.clip(populations, 0.0, None)
    return clipped / clipped.sum(axis=-1, keepdims=True)
