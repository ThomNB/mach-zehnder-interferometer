"""Density matrices for one photon that may leave the interferometer.

A lossy two-path model cannot conserve probability on its own, so the state
space gets two sinks that record *how* the photon disappeared:

    |upper>, |lower>      the photon is still in an arm (or output port)
    |lost>                it left through the optics
    |absorbed>            the object took it

The sinks are orthogonal because the environment ends up in different states (a
warm mirror is not a triggered object). Every channel acts on all four levels and
preserves the trace exactly.
"""

from __future__ import annotations

from typing import Final, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from quantum_counterfactuality.core.validation import (
    DEFAULT_ATOL,
    validate_atol,
    validate_state,
)

PHOTON_BASIS: Final[tuple[str, str, str, str]] = ("upper", "lower", "lost", "absorbed")
DIMENSION: Final[int] = len(PHOTON_BASIS)

# Density-matrix probabilities are sums of O(1) terms, so a dark port cancels only
# to about one machine epsilon, not to its square as with amplitudes. Leaks below
# this value cannot be resolved here; use the pure-state engine for those.
DENSITY_ROUNDOFF: Final[float] = float(16.0 * np.finfo(np.float64).eps)


def density_from_path_state(
    state: ArrayLike,
    *,
    atol: float = DEFAULT_ATOL,
) -> NDArray[np.complex128]:
    """Return the pure density matrix of a normalized two-path state."""
    vector = np.zeros(DIMENSION, dtype=np.complex128)
    vector[:2] = validate_state(state, atol=atol)
    return np.outer(vector, vector.conj())


def validate_density_matrix(
    density: ArrayLike,
    *,
    atol: float = DEFAULT_ATOL,
) -> NDArray[np.complex128]:
    """Return a copy of a Hermitian, unit-trace, positive density matrix."""
    tolerance = validate_atol(atol)
    matrix = np.array(density, dtype=np.complex128, copy=True)
    if matrix.shape != (DIMENSION, DIMENSION):
        raise ValueError(
            f"density must have shape ({DIMENSION}, {DIMENSION}), "
            f"received {matrix.shape}."
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("density entries must be finite.")
    if not np.allclose(matrix, matrix.conj().T, rtol=0.0, atol=tolerance):
        raise ValueError("density must be Hermitian.")
    if abs(np.trace(matrix).real - 1.0) > tolerance:
        raise ValueError("density must have unit trace.")
    if np.linalg.eigvalsh(matrix).min() < -tolerance:
        raise ValueError("density must have no negative eigenvalues.")
    return matrix


def embed_path_operator(operator: ArrayLike) -> NDArray[np.complex128]:
    """Extend a two-path operator so that it leaves both sinks untouched."""
    matrix = np.asarray(operator, dtype=np.complex128)
    if matrix.shape != (2, 2):
        raise ValueError(f"operator must have shape (2, 2), received {matrix.shape}.")
    embedded = np.eye(DIMENSION, dtype=np.complex128)
    embedded[:2, :2] = matrix
    return embedded


def apply_channel(
    density: ArrayLike,
    operators: Sequence[ArrayLike],
    *,
    atol: float = DEFAULT_ATOL,
) -> NDArray[np.complex128]:
    """Return ``sum_k K_k rho K_k^dagger`` for a complete set of operators.

    A unitary is the special case of a single operator. Incomplete sets raise,
    because they would silently create or destroy probability.
    """
    matrix = validate_density_matrix(density, atol=atol)
    kraus = _complete_operators(operators, atol=atol)
    return sum(item @ matrix @ item.conj().T for item in kraus)


def channel_matrix(
    operators: Sequence[ArrayLike],
    *,
    atol: float = DEFAULT_ATOL,
) -> NDArray[np.complex128]:
    """Return the matrix that applies a channel to a flattened density matrix.

    Channels then compose by matrix multiplication, so repeating one ``n`` times
    is a matrix power that costs ``log(n)`` steps instead of ``n``.
    """
    return sum(
        np.kron(item, item.conj())
        for item in _complete_operators(operators, atol=atol)
    )


def apply_channel_matrix(
    density: ArrayLike,
    matrix: ArrayLike,
    *,
    atol: float = DEFAULT_ATOL,
) -> NDArray[np.complex128]:
    """Apply a composed channel and check that the result is still physical."""
    flat = validate_density_matrix(density, atol=atol).reshape(-1)
    result = (np.asarray(matrix, dtype=np.complex128) @ flat).reshape(
        DIMENSION, DIMENSION
    )
    return validate_density_matrix(result, atol=atol)


def _complete_operators(
    operators: Sequence[ArrayLike],
    *,
    atol: float,
) -> list[NDArray[np.complex128]]:
    kraus = [np.asarray(operator, dtype=np.complex128) for operator in operators]
    if not kraus or any(item.shape != (DIMENSION, DIMENSION) for item in kraus):
        raise ValueError(f"operators must be {DIMENSION}x{DIMENSION} matrices.")
    completeness = sum(item.conj().T @ item for item in kraus)
    if not np.allclose(completeness, np.eye(DIMENSION), rtol=0.0, atol=atol):
        raise ValueError("operators must satisfy sum_k K_k^dagger K_k = I.")
    return kraus
