"""Tests for density matrices, channels, and probability conservation."""

from __future__ import annotations

import numpy as np
import pytest

from quantum_counterfactuality.core.channels import (
    absorber_channel,
    arm_loss_channel,
    dephasing_channel,
    dephasing_from_phase_noise,
)
from quantum_counterfactuality.core.density_matrix import (
    apply_channel,
    density_from_path_state,
    embed_path_operator,
    validate_density_matrix,
)
from quantum_counterfactuality.core.operators import beam_splitter

SUPERPOSITION = np.array([0.6, 0.8j])


@pytest.mark.parametrize("strength", [0.0, 1e-9, 0.3, 1.0])
def test_every_channel_is_trace_preserving_and_positive(strength: float) -> None:
    density = density_from_path_state(SUPERPOSITION)

    for channel in (
        dephasing_channel(strength),
        absorber_channel(strength),
        arm_loss_channel(strength, 1.0 - strength),
        arm_loss_channel(0.2, strength),
    ):
        validate_density_matrix(apply_channel(density, channel))


def test_dephasing_scales_only_the_arm_coherence() -> None:
    density = density_from_path_state(SUPERPOSITION)

    result = apply_channel(density, dephasing_channel(0.3))

    assert result[0, 1] == pytest.approx(0.7 * density[0, 1])
    np.testing.assert_allclose(np.diag(result), np.diag(density), atol=1e-15)


def test_losses_and_absorption_fill_their_own_sinks() -> None:
    density = density_from_path_state(SUPERPOSITION)

    lost = np.diag(apply_channel(density, arm_loss_channel(0.5, 0.25))).real
    absorbed = np.diag(apply_channel(density, absorber_channel(0.5))).real

    np.testing.assert_allclose(lost, [0.18, 0.48, 0.34, 0.0], atol=1e-15)
    np.testing.assert_allclose(absorbed, [0.36, 0.32, 0.0, 0.32], atol=1e-15)


def test_loss_keeps_the_surviving_photon_coherent() -> None:
    """Equal loss must dim both arms without dephasing them."""
    density = density_from_path_state(SUPERPOSITION)

    result = apply_channel(density, arm_loss_channel(0.4, 0.4))

    np.testing.assert_allclose(result[:2, :2], 0.6 * density[:2, :2], atol=1e-15)


def test_phase_noise_average_equals_the_dephasing_channel() -> None:
    """Average pure states over Gaussian phases by quadrature, not sampling."""
    sigma = 0.7
    nodes, weights = np.polynomial.hermite_e.hermegauss(60)
    weights = weights / weights.sum()
    averaged = sum(
        weight
        * density_from_path_state(
            [SUPERPOSITION[0], SUPERPOSITION[1] * np.exp(1j * sigma * node)]
        )
        for node, weight in zip(nodes, weights, strict=True)
    )
    channel = dephasing_channel(dephasing_from_phase_noise(sigma))

    np.testing.assert_allclose(
        averaged,
        apply_channel(density_from_path_state(SUPERPOSITION), channel),
        atol=1e-12,
    )


def test_incomplete_operators_are_rejected() -> None:
    density = density_from_path_state(SUPERPOSITION)

    with pytest.raises(ValueError, match="= I"):
        apply_channel(density, absorber_channel(0.5)[:1])
    with pytest.raises(ValueError, match="matrices"):
        apply_channel(density, [])
    with pytest.raises(ValueError, match="shape"):
        embed_path_operator(np.eye(3))


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        (np.eye(3) / 3.0, "shape"),
        (np.eye(4), "trace"),
        (np.diag([1.5, -0.5, 0.0, 0.0]), "negative"),
        (np.diag([1.0, 0, 0, 0]) + np.triu(np.ones((4, 4)), 1), "Hermitian"),
        (np.full((4, 4), np.nan), "finite"),
    ],
)
def test_unphysical_density_matrices_are_rejected(matrix, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_density_matrix(matrix)


@pytest.mark.parametrize("sigma", [-0.1, np.nan, np.inf])
def test_invalid_phase_noise_is_rejected(sigma: float) -> None:
    with pytest.raises(ValueError, match="standard_deviation"):
        dephasing_from_phase_noise(sigma)


def test_embedded_unitary_leaves_the_sinks_alone() -> None:
    embedded = embed_path_operator(beam_splitter(0.3))

    np.testing.assert_allclose(embedded.conj().T @ embedded, np.eye(4), atol=1e-15)
    np.testing.assert_array_equal(embedded[2:, 2:], np.eye(2))
