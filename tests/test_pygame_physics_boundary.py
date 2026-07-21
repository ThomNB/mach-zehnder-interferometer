"""Targeted AST checks for the Phase 1.5 visualization/physics boundary."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

VISUALIZATION_DIR = Path("src/quantum_counterfactuality/visualization")
PYGAME_MODULES = tuple(sorted(VISUALIZATION_DIR.glob("pygame_*.py")))
FORBIDDEN_IMPORTS = {
    "quantum_counterfactuality.core.operators",
    "quantum_counterfactuality.core.states",
}
FORBIDDEN_PHYSICS_NAMES = {
    "beam_splitter",
    "phase_shifter",
    "theoretical_probabilities",
}
RENDERER_FORBIDDEN_CALLS = {
    "beam_splitter",
    "default_rng",
    "multinomial",
    "phase_shifter",
    "random",
    "run_single_trial",
    "run_trials",
    "simulate_mach_zehnder",
    "theoretical_probabilities",
}


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _imported_modules(tree: ast.Module) -> set[str]:
    modules = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    modules.update(
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    )
    return modules


def _called_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            names.add(node.func.id)
        elif isinstance(node.func, ast.Attribute):
            names.add(node.func.attr)
    return names


@pytest.mark.parametrize("path", PYGAME_MODULES, ids=lambda path: path.name)
def test_pygame_modules_do_not_import_quantum_operators(path: Path) -> None:
    imports = _imported_modules(_parse(path))

    assert imports.isdisjoint(FORBIDDEN_IMPORTS)


@pytest.mark.parametrize("path", PYGAME_MODULES, ids=lambda path: path.name)
def test_pygame_modules_do_not_define_or_call_quantum_operators(path: Path) -> None:
    tree = _parse(path)
    definitions = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }

    assert definitions.isdisjoint(FORBIDDEN_PHYSICS_NAMES)
    assert _called_names(tree).isdisjoint(FORBIDDEN_PHYSICS_NAMES)
    assert not any(isinstance(node, ast.MatMult) for node in ast.walk(tree))


def test_renderer_has_no_engine_evolution_or_rng_calls() -> None:
    tree = _parse(VISUALIZATION_DIR / "pygame_renderer.py")

    assert _called_names(tree).isdisjoint(RENDERER_FORBIDDEN_CALLS)


def test_renderer_reads_detector_probabilities_from_engine_result() -> None:
    source = (VISUALIZATION_DIR / "pygame_renderer.py").read_text(encoding="utf-8")

    assert 'state.experiment.detector_probabilities["D0"]' in source
    assert 'state.experiment.detector_probabilities["D1"]' in source
    assert "current_state_vector(state)" in source


def test_controller_uses_only_approved_public_physics_entry_points() -> None:
    tree = _parse(VISUALIZATION_DIR / "pygame_controller.py")
    imports = _imported_modules(tree)
    calls = _called_names(tree)

    assert "quantum_counterfactuality.experiments.mach_zehnder" in imports
    assert "quantum_counterfactuality.simulation.monte_carlo" in imports
    assert {"simulate_mach_zehnder", "run_single_trial", "run_trials"} <= calls
    assert calls.isdisjoint(FORBIDDEN_PHYSICS_NAMES)


def test_readme_documents_phase_1_5_launch_and_boundaries() -> None:
    readme = Path("README.md").read_text(encoding="utf-8")

    required = (
        "## Phase 1.5",
        "quantum-mzi-pygame",
        "python -m quantum_counterfactuality.visualization.pygame_app",
        "1 <= N <= 1_000_000",
        "SDL_VIDEODRIVER=dummy",
        "Single-photon",
    )
    for text in required:
        assert text in readme
