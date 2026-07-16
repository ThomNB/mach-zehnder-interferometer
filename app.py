"""Minimal Streamlit teaching interface for the ideal Phase 1 experiment."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import ArrayLike

PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

import streamlit as st

from quantum_counterfactuality.core.states import upper_path_state
from quantum_counterfactuality.core.validation import validate_state
from quantum_counterfactuality.experiments.mach_zehnder import (
    scan_phases,
    simulate_mach_zehnder,
)
from quantum_counterfactuality.simulation.monte_carlo import run_trials
from quantum_counterfactuality.visualization.probability_plots import (
    phase_scan_figure,
    probability_comparison_figure,
)

PAGE_TITLE = "Quantum Counterfactuality Lab — Phase 1: Mach–Zehnder Interferometer"


class StateRow(TypedDict):
    """One display row for a path amplitude and its probability weight."""

    path: str
    amplitude: str
    probability: float


def state_rows(state: ArrayLike) -> list[StateRow]:
    """Format a normalized two-path state as complex amplitudes and weights."""
    vector = validate_state(state)
    rows: list[StateRow] = []
    for path, amplitude in zip(("upper", "lower"), vector, strict=True):
        rows.append(
            {
                "path": path,
                "amplitude": (
                    f"{amplitude.real:.6f}{amplitude.imag:+.6f}j"
                ),
                "probability": float(np.abs(amplitude) ** 2),
            }
        )
    return rows


def main() -> None:
    """Render the Phase 1 Streamlit laboratory using the public package APIs."""
    st.set_page_config(page_title=PAGE_TITLE, layout="wide")
    st.title(PAGE_TITLE)
    st.caption(
        "Ideal single-photon, two-path state model. Phase is applied to the "
        "lower arm; no loss, detector imperfections, or absorbing object is included."
    )

    st.sidebar.header("Experiment controls")
    first_reflectivity = st.sidebar.slider(
        "First beam splitter reflectivity (R₁)",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.01,
    )
    second_reflectivity = st.sidebar.slider(
        "Second beam splitter reflectivity (R₂)",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.01,
    )
    phase = st.sidebar.slider(
        "Lower-path phase φ (radians)",
        min_value=0.0,
        max_value=float(2.0 * np.pi),
        value=0.0,
        step=0.01,
    )
    photon_count = int(
        st.sidebar.number_input(
            "Photon count",
            min_value=1,
            value=1_000,
            step=100,
        )
    )
    seed = int(
        st.sidebar.number_input(
            "Random seed",
            min_value=0,
            value=20_260_716,
            step=1,
        )
    )
    run_requested = st.sidebar.button("Run experiment", type="primary")

    st.markdown(
        "With the project convention, the balanced interferometer at "
        "**φ = 0** has **D0 as the dark port** and **D1 as the bright port**."
    )
    if not run_requested:
        st.info("Choose parameters and select **Run experiment**.")
        return

    try:
        input_state = upper_path_state()
        result = simulate_mach_zehnder(
            first_reflectivity,
            second_reflectivity,
            phase,
            input_state,
        )
        trials = run_trials(
            photon_count,
            first_reflectivity=first_reflectivity,
            second_reflectivity=second_reflectivity,
            phase=phase,
            input_state=input_state,
            seed=seed,
        )
        scan = scan_phases(
            np.linspace(0.0, 2.0 * np.pi, 361),
            first_reflectivity,
            second_reflectivity,
            input_state,
        )
    except (TypeError, ValueError) as error:
        st.error(str(error))
        return

    st.header("State evolution")
    state_sections = (
        ("Input state", result.input_state),
        ("After first beam splitter", result.after_first_beam_splitter),
        ("After lower-path phase shifter", result.after_phase_shifter),
        ("Final output state", result.output_state),
    )
    columns = st.columns(2)
    for index, (label, state) in enumerate(state_sections):
        with columns[index % 2]:
            st.subheader(label)
            st.dataframe(state_rows(state), hide_index=True, use_container_width=True)

    st.header("Detection results")
    theory_rows = [
        {
            "detector": detector,
            "theoretical probability": result.detector_probabilities[detector],
            "count": trials.counts[detector],
            "observed frequency": trials.observed_frequencies[detector],
            "absolute error": trials.absolute_errors[detector],
            "standard error": trials.standard_errors[detector],
        }
        for detector in ("D0", "D1")
    ]
    st.dataframe(theory_rows, hide_index=True, use_container_width=True)

    comparison = probability_comparison_figure(trials)
    st.pyplot(comparison, clear_figure=True)

    st.header("Interference fringe")
    fringe = phase_scan_figure(scan)
    st.pyplot(fringe, clear_figure=True)


if __name__ == "__main__":
    main()

