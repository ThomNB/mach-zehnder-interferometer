"""Path-basis states for the ideal two-dimensional optical model."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def upper_path_state() -> NDArray[np.complex128]:
    """Return a fresh complex vector for the upper path state ``|u>``."""
    return np.array([1.0, 0.0], dtype=np.complex128)


def lower_path_state() -> NDArray[np.complex128]:
    """Return a fresh complex vector for the lower path state ``|l>``."""
    return np.array([0.0, 1.0], dtype=np.complex128)

