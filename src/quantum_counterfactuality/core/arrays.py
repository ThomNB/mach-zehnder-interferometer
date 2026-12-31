"""Defensive read-only containers shared by immutable result records."""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray


def readonly_complex(values: ArrayLike) -> NDArray[np.complex128]:
    """Return a read-only complex copy of ``values``."""
    array = np.array(values, dtype=np.complex128, copy=True)
    array.flags.writeable = False
    return array


def readonly_float(values: ArrayLike) -> NDArray[np.float64]:
    """Return a read-only float copy of ``values``."""
    array = np.array(values, dtype=np.float64, copy=True)
    array.flags.writeable = False
    return array


def readonly_float_mapping(values: Mapping[str, float]) -> Mapping[str, float]:
    """Return a read-only float copy of a mapping."""
    return MappingProxyType({key: float(value) for key, value in values.items()})


def readonly_int_mapping(values: Mapping[str, int]) -> Mapping[str, int]:
    """Return a read-only integer copy of a mapping."""
    return MappingProxyType({key: int(value) for key, value in values.items()})
