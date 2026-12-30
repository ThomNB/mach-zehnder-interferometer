"""Quantum Counterfactuality Lab public package."""

from quantum_counterfactuality.analysis.interaction_free import (
    InteractionFreeAssessment,
    assess_interaction_free_measurement,
    dark_port_reflectivity,
    scan_dark_port_reflectivity,
    scan_phase_error,
)
from quantum_counterfactuality.core.operators import beam_splitter, phase_shifter
from quantum_counterfactuality.core.states import lower_path_state, upper_path_state
from quantum_counterfactuality.core.validation import DEFAULT_ATOL
from quantum_counterfactuality.experiments.elitzur_vaidman import (
    ElitzurVaidmanResult,
    simulate_elitzur_vaidman,
)
from quantum_counterfactuality.experiments.mach_zehnder import (
    MachZehnderResult,
    PhaseScanResult,
    scan_phases,
    simulate_mach_zehnder,
    theoretical_probabilities,
)
from quantum_counterfactuality.simulation.ev_trials import (
    EVMonteCarloResult,
    RepeatedInterrogationResult,
    run_ev_single_trial,
    run_ev_trials,
    run_repeated_interrogation,
)
from quantum_counterfactuality.simulation.monte_carlo import (
    MonteCarloResult,
    run_single_trial,
    run_trials,
)

__all__ = [
    "DEFAULT_ATOL",
    "EVMonteCarloResult",
    "ElitzurVaidmanResult",
    "InteractionFreeAssessment",
    "MachZehnderResult",
    "MonteCarloResult",
    "PhaseScanResult",
    "RepeatedInterrogationResult",
    "assess_interaction_free_measurement",
    "beam_splitter",
    "dark_port_reflectivity",
    "lower_path_state",
    "phase_shifter",
    "run_ev_single_trial",
    "run_ev_trials",
    "run_repeated_interrogation",
    "run_single_trial",
    "run_trials",
    "scan_dark_port_reflectivity",
    "scan_phase_error",
    "scan_phases",
    "simulate_elitzur_vaidman",
    "simulate_mach_zehnder",
    "theoretical_probabilities",
    "upper_path_state",
]
