"""Quantum Counterfactuality Lab public package."""

from quantum_counterfactuality.analysis.comparison import (
    compare_schemes,
    find_gentlest,
)
from quantum_counterfactuality.analysis.interaction_free import (
    InteractionFreeAssessment,
    assess_interaction_free_measurement,
    dark_port_reflectivity,
    scan_dark_port_reflectivity,
    scan_phase_error,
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
from quantum_counterfactuality.experiments.noisy_interferometer import (
    NoiseModel,
    NoisyInterferometerResult,
    simulate_noisy_interferometer,
)
from quantum_counterfactuality.experiments.zeno import simulate_zeno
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
from quantum_counterfactuality.simulation.noisy_trials import (
    NoisyMonteCarloResult,
    run_noisy_trials,
)
from quantum_counterfactuality.simulation.sequential import run_sequential_test
from quantum_counterfactuality.simulation.zeno_trials import run_zeno_trials

__all__ = [
    "DEFAULT_ATOL",
    "EVMonteCarloResult",
    "ElitzurVaidmanResult",
    "InteractionFreeAssessment",
    "MachZehnderResult",
    "MonteCarloResult",
    "NoiseModel",
    "NoisyAssessment",
    "NoisyInterferometerResult",
    "NoisyMonteCarloResult",
    "PhaseScanResult",
    "RepeatedInterrogationResult",
    "assess_interaction_free_measurement",
    "assess_noisy_measurement",
    "assess_zeno",
    "beam_splitter",
    "compare_schemes",
    "dark_port_reflectivity",
    "find_best_beam_splitters",
    "find_gentlest",
    "lower_path_state",
    "phase_shifter",
    "recalibrated_reflectivity",
    "run_ev_single_trial",
    "run_ev_trials",
    "run_noisy_trials",
    "run_repeated_interrogation",
    "run_sequential_test",
    "run_single_trial",
    "run_trials",
    "run_zeno_trials",
    "scan_dark_port_reflectivity",
    "scan_phase_error",
    "scan_phases",
    "simulate_elitzur_vaidman",
    "simulate_mach_zehnder",
    "simulate_noisy_interferometer",
    "simulate_zeno",
    "theoretical_probabilities",
    "upper_path_state",
]
