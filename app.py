"""Streamlit teaching interface for the ideal single-photon experiments."""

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

from quantum_counterfactuality.analysis.comparison import compare_schemes
from quantum_counterfactuality.analysis.interaction_free import (
    assess_interaction_free_measurement,
    dark_port_reflectivity,
)
from quantum_counterfactuality.analysis.noisy_interaction_free import (
    NoisyAssessment,
    assess_noisy_measurement,
    recalibrated_reflectivity,
)
from quantum_counterfactuality.analysis.zeno import (
    assess_zeno,
    find_best_beam_splitters,
)
from quantum_counterfactuality.core.states import upper_path_state
from quantum_counterfactuality.core.validation import validate_state
from quantum_counterfactuality.experiments.elitzur_vaidman import OUTCOME_LABELS
from quantum_counterfactuality.experiments.mach_zehnder import (
    scan_phases,
    simulate_mach_zehnder,
)
from quantum_counterfactuality.experiments.noisy_interferometer import NoiseModel
from quantum_counterfactuality.experiments.zeno import trace_zeno
from quantum_counterfactuality.simulation.ev_trials import run_ev_trials
from quantum_counterfactuality.simulation.monte_carlo import run_trials
from quantum_counterfactuality.simulation.noisy_trials import (
    NoisyMonteCarloResult,
    run_noisy_trials,
)
from quantum_counterfactuality.simulation.zeno_trials import (
    ZenoMonteCarloResult,
    run_zeno_trials,
)
from quantum_counterfactuality.visualization.comparison_plots import (
    SCHEME_NAMES,
    scheme_cost_figure,
)
from quantum_counterfactuality.visualization.ev_plots import (
    OUTCOME_NAMES,
    ev_outcome_figure,
)
from quantum_counterfactuality.visualization.noise_plots import (
    NOISY_OUTCOME_NAMES,
    noisy_outcome_figure,
)
from quantum_counterfactuality.visualization.probability_plots import (
    phase_scan_figure,
    probability_comparison_figure,
)
from quantum_counterfactuality.visualization.zeno_plots import zeno_history_figure

PAGE_TITLE = "Quantum Counterfactuality Lab"
MACH_ZEHNDER = "Mach–Zehnder interferometer"
ELITZUR_VAIDMAN = "Elitzur–Vaidman interaction-free measurement"
IMPERFECT = "Interaction-free measurement with imperfect equipment"
ZENO = "Quantum Zeno interrogation"
COMPARISON = "Which scheme is gentlest?"
MAX_BEAM_SPLITTERS = 500
DARK_COUNT_CHOICES = (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
DEFAULT_SEED = 20_260_716
MAX_PHOTONS = 100_000_000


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
    """Render the selected experiment using the public package APIs."""
    st.set_page_config(page_title=PAGE_TITLE, layout="wide")
    st.title(PAGE_TITLE)
    experiment = st.sidebar.radio(
        "Experiment", (MACH_ZEHNDER, ELITZUR_VAIDMAN, IMPERFECT, ZENO, COMPARISON)
    )
    st.header(experiment)
    if experiment == MACH_ZEHNDER:
        _mach_zehnder_page()
    elif experiment == ELITZUR_VAIDMAN:
        _elitzur_vaidman_page()
    elif experiment == IMPERFECT:
        _imperfect_page()
    elif experiment == ZENO:
        _zeno_page()
    else:
        _comparison_page()


def _reflectivity_slider(label: str, key: str) -> float:
    return st.sidebar.slider(
        label,
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.01,
        key=key,
    )


def _photons_and_seed(default_photons: int) -> tuple[int, int]:
    photons = st.sidebar.number_input(
        "Photon count",
        min_value=1,
        max_value=MAX_PHOTONS,
        value=default_photons,
        step=100,
    )
    seed = st.sidebar.number_input(
        "Random seed",
        min_value=0,
        value=DEFAULT_SEED,
        step=1,
    )
    return int(photons), int(seed)


def _mach_zehnder_page() -> None:
    st.caption(
        "Ideal single-photon, two-path state model. Phase is applied to the "
        "lower arm; no loss, detector imperfections, or absorbing object is included."
    )
    first_reflectivity = _reflectivity_slider(
        "First beam splitter reflectivity (R₁)", "mz_r1"
    )
    second_reflectivity = _reflectivity_slider(
        "Second beam splitter reflectivity (R₂)", "mz_r2"
    )
    phase = np.pi * st.sidebar.slider(
        "Lower-path phase φ (units of π)",
        min_value=0.0,
        max_value=2.0,
        value=0.0,
        step=0.01,
    )
    photon_count, seed = _photons_and_seed(1_000)
    run_requested = st.sidebar.button("Run experiment", type="primary")

    st.markdown(
        "With the project convention, the balanced interferometer at "
        "**φ = 0** has **D0 as the dark port** and **D1 as the bright port**."
    )
    if not run_requested:
        st.info("Choose parameters and select **Run experiment**.")
        return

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

    st.subheader("State evolution")
    state_sections = (
        ("Input state", result.input_state),
        ("After first beam splitter", result.after_first_beam_splitter),
        ("After lower-path phase shifter", result.after_phase_shifter),
        ("Final output state", result.output_state),
    )
    columns = st.columns(2)
    for index, (label, state) in enumerate(state_sections):
        with columns[index % 2]:
            st.markdown(f"**{label}**")
            st.dataframe(state_rows(state), hide_index=True, width="stretch")

    st.subheader("Detection results")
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
    st.dataframe(theory_rows, hide_index=True, width="stretch")
    st.pyplot(probability_comparison_figure(trials), clear_figure=True)

    st.subheader("Interference fringe")
    st.pyplot(phase_scan_figure(scan), clear_figure=True)


def _elitzur_vaidman_page() -> None:
    st.markdown(
        "A perfect absorber sits in the lower arm. With the arm empty, "
        "interference keeps **D0** dark. The absorber destroys that interference, "
        "so a **D0** click reveals it even though it did not absorb this photon."
    )
    first_reflectivity = _reflectivity_slider(
        "First beam splitter reflectivity (R₁)", "ev_r1"
    )
    keep_dark = st.sidebar.checkbox("Keep D0 dark (R₂ = 1 − R₁)", value=True)
    second_reflectivity = (
        dark_port_reflectivity(first_reflectivity)
        if keep_dark
        else _reflectivity_slider("Second beam splitter reflectivity (R₂)", "ev_r2")
    )
    phase = st.sidebar.slider(
        "Phase error φ (radians)",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.01,
    )
    prior = _prior_slider()
    photon_count, seed = _photons_and_seed(10_000)

    assessment = assess_interaction_free_measurement(
        first_reflectivity,
        second_reflectivity,
        phase,
        prior_object_probability=prior,
    )
    trials = run_ev_trials(
        photon_count,
        first_reflectivity=first_reflectivity,
        second_reflectivity=second_reflectivity,
        phase=phase,
        seed=seed,
    )

    tiles = st.columns(4)
    tiles[0].metric("Found, not absorbed", f"{assessment.success_probability:.2%}")
    tiles[1].metric("Efficiency", _percent(assessment.efficiency))
    tiles[2].metric(
        "D0 false-alarm rate",
        f"{assessment.false_positive_probability:.3%}",
    )
    tiles[3].metric(
        "Confidence after a D0 click",
        _percent(assessment.posterior_object_probability),
    )
    if assessment.efficiency is None:
        st.info("The photon never enters the lower arm, so it learns nothing.")
    elif assessment.dark_port_calibrated:
        st.success("D0 is dark for an empty arm: one D0 click proves an object is there.")
    else:
        st.warning(
            "D0 also clicks when the arm is empty, so a click is evidence, not proof."
        )

    st.pyplot(ev_outcome_figure(trials), clear_figure=True)
    st.dataframe(
        [
            {
                "outcome": OUTCOME_NAMES[label],
                "theoretical probability": trials.theoretical_probabilities[label],
                "count": trials.counts[label],
                "observed frequency": trials.observed_frequencies[label],
                "standard error": trials.standard_errors[label],
            }
            for label in OUTCOME_LABELS
        ],
        hide_index=True,
        width="stretch",
    )
    if assessment.expected_photons is not None:
        st.caption(
            "Sending photons until one is conclusive takes "
            f"{assessment.expected_photons:.2f} photons on average and finds the "
            f"object without absorption in {assessment.efficiency:.2%} of cases."
        )


def _probability_slider(label: str, value: float, maximum: float = 1.0) -> float:
    return st.sidebar.slider(
        label,
        min_value=0.0,
        max_value=maximum,
        value=value,
        step=0.01,
    )


def _imperfect_page() -> None:
    st.markdown(
        "Real optics lose photons and blur the interference, and real detectors "
        "miss photons and click by themselves. An empty arm can then click **D0** "
        "too. *Efficiency* says how gently the object is found; the *odds "
        "multiplier* says whether a click means anything."
    )
    first_reflectivity = _reflectivity_slider(
        "First beam splitter reflectivity (R₁)", "noisy_r1"
    )
    noise = NoiseModel(
        dephasing=_probability_slider("Lost fringe visibility (γ)", 0.01),
        upper_loss=_probability_slider("Loss in the upper arm", 0.05, 0.95),
        lower_loss=_probability_slider("Loss in the lower arm", 0.05, 0.95),
        detector_efficiency=_probability_slider("Detector efficiency", 0.7),
        dark_count_probability=_dark_count_slider(),
    )
    absorption = _probability_slider("How strongly the object absorbs", 1.0)
    prior = _prior_slider()
    recalibrate = st.sidebar.checkbox("Recalibrate R₂ for unequal loss", value=True)
    second_reflectivity = (
        recalibrated_reflectivity(
            first_reflectivity,
            upper_loss=noise.upper_loss,
            lower_loss=noise.lower_loss,
        )
        if recalibrate
        else dark_port_reflectivity(first_reflectivity)
    )
    photon_count, seed = _photons_and_seed(100_000)

    found = assess_noisy_measurement(
        first_reflectivity,
        second_reflectivity,
        object_absorption=absorption,
        noise=noise,
        prior_object_probability=prior,
    )
    _show_assessment(found)

    optics = {
        "first_reflectivity": first_reflectivity,
        "second_reflectivity": second_reflectivity,
        "noise": noise,
        "seed": seed,
    }
    present = run_noisy_trials(photon_count, object_absorption=absorption, **optics)
    empty = run_noisy_trials(photon_count, object_absorption=0.0, **optics)
    _show_records(present, empty)
    st.caption(f"R₂ = {second_reflectivity:.4f}. Phase error is zero.")


def _zeno_page() -> None:
    st.markdown(
        "Instead of one strong look, the photon takes many weak ones. With the "
        "lower arm empty, small turns add up and it ends at **D1**. An object in "
        "that arm interrupts them, so the photon stays put and ends at **D0**."
    )
    count = st.sidebar.slider(
        "Number of beam splitters (N)",
        min_value=2,
        max_value=MAX_BEAM_SPLITTERS,
        value=20,
        key="zeno_n",
    )
    loss = st.sidebar.slider(
        "Loss per pass, both arms",
        min_value=0.0,
        max_value=0.3,
        value=0.01,
        step=0.005,
        format="%.3f",
    )
    noise = NoiseModel(
        dephasing=st.sidebar.slider(
            "Visibility lost per pass (γ)",
            min_value=0.0,
            max_value=0.3,
            value=0.005,
            step=0.005,
            format="%.3f",
        ),
        upper_loss=loss,
        lower_loss=loss,
        detector_efficiency=_probability_slider("Detector efficiency", 0.7),
        dark_count_probability=_dark_count_slider(),
    )
    absorption = _probability_slider("How strongly the object absorbs per pass", 1.0)
    prior = _prior_slider()
    demanded = st.sidebar.select_slider(
        "Least odds multiplier you would trust",
        options=(2, 5, 10, 20, 50, 100),
        value=10,
    )
    photon_count, seed = _photons_and_seed(100_000)

    _show_assessment(
        assess_zeno(
            count,
            object_absorption=absorption,
            noise=noise,
            prior_object_probability=prior,
        )
    )
    best = find_best_beam_splitters(
        object_absorption=absorption,
        noise=noise,
        minimum_likelihood_ratio=demanded,
        maximum=MAX_BEAM_SPLITTERS,
    )
    if best is None:
        st.warning(f"No N makes one click worth ×{demanded} with this equipment.")
    elif best.at_search_limit:
        st.info(f"The best N is {MAX_BEAM_SPLITTERS} or more.")
    else:
        st.info(
            f"If a click must multiply the odds by at least ×{demanded}, the best "
            f"choice is N = {best.beam_splitters}: efficiency "
            f"{_percent(best.assessment.efficiency)}, odds "
            f"{_odds(best.assessment.likelihood_ratio)}."
        )

    st.pyplot(
        zeno_history_figure(
            trace_zeno(count, object_absorption=0.0, noise=noise),
            trace_zeno(count, object_absorption=absorption, noise=noise),
        ),
        clear_figure=True,
    )
    settings = {"noise": noise, "seed": seed}
    _show_records(
        run_zeno_trials(photon_count, count, object_absorption=absorption, **settings),
        run_zeno_trials(photon_count, count, object_absorption=0.0, **settings),
    )


def _comparison_page() -> None:
    st.markdown(
        "Every scheme gets its best settings for this equipment and keeps sending "
        "photons until the verdict is certain enough. The object does not announce "
        "an absorption. The fair question is how many photons it absorbs meanwhile."
    )
    loss = _probability_slider("Loss per pass, both arms", 0.05, 0.95)
    noise = NoiseModel(
        dephasing=_probability_slider("Visibility lost per pass (γ)", 0.01),
        upper_loss=loss,
        lower_loss=loss,
        detector_efficiency=_probability_slider("Detector efficiency", 0.7),
        dark_count_probability=_dark_count_slider(),
    )
    absorption = _probability_slider("How strongly the object absorbs per pass", 1.0)
    error = st.sidebar.select_slider(
        "Allowed chance of a wrong verdict",
        options=(0.1, 0.01, 0.001, 0.0001),
        value=0.01,
        format_func=lambda value: f"{value:.2%}",
    )

    optima = compare_schemes(noise=noise, object_absorption=absorption)
    gentlest = min(optima.values(), key=lambda optimum: optimum.dose_per_decade)
    direct = optima["direct"]
    if not np.isfinite(gentlest.dose_per_decade):
        st.warning("No scheme can tell this object from an empty arm.")
    elif gentlest.dose_per_decade == 0.0:
        st.info("A single click can be conclusive with this equipment.")
    elif gentlest.scheme == "direct":
        st.warning("Direct light is gentlest here. Interference does not help.")
    else:
        gain = direct.dose_per_decade / gentlest.dose_per_decade
        st.success(
            f"{SCHEME_NAMES[gentlest.scheme]} is gentlest: the object absorbs "
            f"{gain:.3g} times fewer photons than with direct light."
        )
    st.pyplot(scheme_cost_figure(optima, error), clear_figure=True)
    st.dataframe(
        [
            {
                "scheme": SCHEME_NAMES[scheme],
                "photons absorbed (at least)": optimum.least_dose(error),
                "photons sent (at least)": optimum.least_photons(error),
                "best settings": ", ".join(
                    f"{name.replace('_', ' ')} {value:g}"
                    for name, value in optimum.settings.items()
                ),
            }
            for scheme, optimum in optima.items()
        ],
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Values are lower limits that no analysis of the clicks can beat. Simulated "
        "experiments come close to them when the demanded certainty is high."
    )


def _dark_count_slider() -> float:
    return st.sidebar.select_slider(
        "Dark counts per photon window",
        options=DARK_COUNT_CHOICES,
        value=1e-4,
        format_func=lambda value: f"{value:g}",
    )


def _prior_slider() -> float:
    return st.sidebar.slider(
        "Prior probability that an object is there",
        min_value=0.01,
        max_value=0.99,
        value=0.5,
        step=0.01,
    )


def _show_assessment(found: NoisyAssessment) -> None:
    tiles = st.columns(4)
    tiles[0].metric("Efficiency", _percent(found.efficiency))
    tiles[1].metric("D0 false-alarm rate", f"{found.false_positive_probability:.3%}")
    tiles[2].metric("Odds multiplier per D0 click", _odds(found.likelihood_ratio))
    tiles[3].metric(
        "Confidence after a D0 click",
        _percent(found.posterior_object_probability),
    )


def _show_records(
    present: NoisyMonteCarloResult | ZenoMonteCarloResult,
    empty: NoisyMonteCarloResult | ZenoMonteCarloResult,
) -> None:
    st.pyplot(noisy_outcome_figure(present, empty), clear_figure=True)
    st.dataframe(
        [
            {
                "record": name,
                "object present, theory": present.theoretical_probabilities[label],
                "object present, observed": present.observed_frequencies[label],
                "arm empty, theory": empty.theoretical_probabilities[label],
                "arm empty, observed": empty.observed_frequencies[label],
            }
            for label, name in NOISY_OUTCOME_NAMES.items()
        ],
        hide_index=True,
        width="stretch",
    )


def _odds(value: float | None) -> str:
    if value is None:
        return "undefined"
    return "certain" if value == float("inf") else f"×{value:,.3g}"


def _percent(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.2%}"


if __name__ == "__main__":
    main()
