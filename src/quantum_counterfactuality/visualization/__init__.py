"""Result-only plots and stable interactive presentation entry points."""

from quantum_counterfactuality.visualization.pygame_controller import (
    advance_animation,
    cancel_animation,
    commit_photon_count,
    create_initial_state,
    current_state_label,
    current_state_vector,
    reset_statistics,
    run_batch_experiment,
    start_single_photon,
    toggle_dark_port_lock,
    toggle_object,
    update_parameters,
)
from quantum_counterfactuality.visualization.pygame_models import (
    MAX_PHOTON_COUNT,
    MIN_PHOTON_COUNT,
    AnimationStage,
    PygameAppState,
    VisualizationParameters,
)

from quantum_counterfactuality.visualization.probability_plots import (
    convergence_figure,
    phase_scan_figure,
    probability_comparison_figure,
    save_figure,
)

__all__ = [
    "MAX_PHOTON_COUNT",
    "MIN_PHOTON_COUNT",
    "AnimationStage",
    "PygameAppState",
    "VisualizationParameters",
    "advance_animation",
    "cancel_animation",
    "commit_photon_count",
    "convergence_figure",
    "create_initial_state",
    "current_state_label",
    "current_state_vector",
    "phase_scan_figure",
    "probability_comparison_figure",
    "reset_statistics",
    "run_batch_experiment",
    "save_figure",
    "start_single_photon",
    "toggle_dark_port_lock",
    "toggle_object",
    "update_parameters",
]
