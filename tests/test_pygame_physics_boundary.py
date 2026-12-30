"""Targeted AST checks for the visualization/physics boundary."""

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
EXPERIMENT_MODULE = "quantum_counterfactuality.experiments.mach_zehnder"
SIMULATION_MODULE = "quantum_counterfactuality.simulation.monte_carlo"
EV_EXPERIMENT_MODULE = "quantum_counterfactuality.experiments.elitzur_vaidman"
EV_SIMULATION_MODULE = "quantum_counterfactuality.simulation.ev_trials"
ANALYSIS_MODULE = "quantum_counterfactuality.analysis.interaction_free"
ENGINE_MODULE_ROOTS = (
    "quantum_counterfactuality.analysis",
    "quantum_counterfactuality.core",
    "quantum_counterfactuality.experiments",
    "quantum_counterfactuality.simulation",
)
ALLOWED_ENGINE_IMPORTS = {
    "pygame_app.py": set(),
    "pygame_controller.py": {
        (EXPERIMENT_MODULE, "simulate_mach_zehnder"),
        (SIMULATION_MODULE, "run_single_trial"),
        (SIMULATION_MODULE, "run_trials"),
        (EV_EXPERIMENT_MODULE, "simulate_elitzur_vaidman"),
        (EV_SIMULATION_MODULE, "run_ev_single_trial"),
        (EV_SIMULATION_MODULE, "run_ev_trials"),
        (ANALYSIS_MODULE, "assess_interaction_free_measurement"),
        (ANALYSIS_MODULE, "dark_port_reflectivity"),
    },
    "pygame_models.py": {
        (EXPERIMENT_MODULE, "MachZehnderResult"),
        (SIMULATION_MODULE, "MonteCarloResult"),
        (EV_EXPERIMENT_MODULE, "ElitzurVaidmanResult"),
        (EV_SIMULATION_MODULE, "EVMonteCarloResult"),
        (EV_SIMULATION_MODULE, "OutcomeLabel"),
        (ANALYSIS_MODULE, "InteractionFreeAssessment"),
    },
    "pygame_renderer.py": set(),
}
FORBIDDEN_PHYSICS_NAMES = {
    "absorption_operator",
    "beam_splitter",
    "measure_lower_path_absorption",
    "phase_shifter",
    "survival_operator",
    "theoretical_probabilities",
}
RENDERER_FORBIDDEN_CALLS = {
    "beam_splitter",
    "choice",
    "default_rng",
    "multinomial",
    "phase_shifter",
    "random",
    "run_ev_single_trial",
    "run_ev_trials",
    "run_single_trial",
    "run_trials",
    "simulate_elitzur_vaidman",
    "simulate_mach_zehnder",
    "theoretical_probabilities",
}
RNG_MODULE_ROOTS = ("numpy.random", "random")
STATE_VECTOR_FIELDS = {
    "input_state",
    "after_first_beam_splitter",
    "after_phase_shifter",
    "output_state",
    "surviving_branch",
    "output_branch",
    "conditional_state",
    "conditional_output_state",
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


def _is_engine_module(module: str) -> bool:
    return any(
        module == root or module.startswith(f"{root}.")
        for root in ENGINE_MODULE_ROOTS
    )


def _engine_imports(tree: ast.Module) -> set[tuple[str, str]]:
    imported: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            if _is_engine_module(node.module):
                imported.update((node.module, alias.name) for alias in node.names)
        elif isinstance(node, ast.Import):
            imported.update(
                (alias.name, "*")
                for alias in node.names
                if _is_engine_module(alias.name)
            )
    return imported


def _rng_imports(tree: ast.Module) -> set[tuple[str, str]]:
    imported: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            if any(
                node.module == root or node.module.startswith(f"{root}.")
                for root in RNG_MODULE_ROOTS
            ):
                imported.update((node.module, alias.name) for alias in node.names)
        elif isinstance(node, ast.Import):
            imported.update(
                (alias.name, "*")
                for alias in node.names
                if any(
                    alias.name == root or alias.name.startswith(f"{root}.")
                    for root in RNG_MODULE_ROOTS
                )
            )
    return imported


def _assigned_names(target: ast.expr) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        return {
            name
            for element in target.elts
            for name in _assigned_names(element)
        }
    return set()


def _contains_state_reference(node: ast.AST, derived_names: set[str]) -> bool:
    for descendant in ast.walk(node):
        if isinstance(descendant, ast.Name) and descendant.id in derived_names:
            return True
        if isinstance(descendant, ast.Attribute) and descendant.attr in STATE_VECTOR_FIELDS:
            return True
        if (
            isinstance(descendant, ast.Call)
            and isinstance(descendant.func, ast.Name)
            and descendant.func.id == "current_state_vector"
        ):
            return True
    return False


def _state_derived_names(tree: ast.Module) -> set[str]:
    derived: set[str] = set()
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            value = node.value
            if value is None or not _contains_state_reference(value, derived):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            discovered = {
                name
                for target in targets
                for name in _assigned_names(target)
            }
            if not discovered <= derived:
                derived.update(discovered)
                changed = True
    return derived


def _recomputes_probability_from_state(tree: ast.Module) -> bool:
    derived = _state_derived_names(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(
            node.op,
            (ast.Pow, ast.Mult, ast.Div),
        ):
            if _contains_state_reference(node, derived):
                return True
        if isinstance(node, ast.Call):
            function_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else node.func.attr
                if isinstance(node.func, ast.Attribute)
                else ""
            )
            if function_name in {"vdot", "norm"} and _contains_state_reference(
                node,
                derived,
            ):
                return True
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            target_names = {
                name
                for target in targets
                for name in _assigned_names(target)
            }
            value = node.value
            probability_target = any(
                name.lower() in {"d0", "d1"} or "probab" in name.lower()
                for name in target_names
            )
            if (
                probability_target
                and value is not None
                and _contains_state_reference(value, derived)
            ):
                return True
    return False


@pytest.mark.parametrize("path", PYGAME_MODULES, ids=lambda path: path.name)
def test_pygame_modules_do_not_import_quantum_operators(path: Path) -> None:
    imports = _imported_modules(_parse(path))

    assert imports.isdisjoint(FORBIDDEN_IMPORTS)


@pytest.mark.parametrize("path", PYGAME_MODULES, ids=lambda path: path.name)
def test_engine_imports_are_explicitly_allowlisted_per_module(path: Path) -> None:
    assert _engine_imports(_parse(path)) <= ALLOWED_ENGINE_IMPORTS[path.name]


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
    assert not _rng_imports(tree)
    assert not _recomputes_probability_from_state(tree)


def test_engine_import_alias_cannot_bypass_renderer_allowlist() -> None:
    mutation = ast.parse(
        "from quantum_counterfactuality.experiments.mach_zehnder "
        "import simulate_mach_zehnder as simulate\n"
        "simulate()\n"
    )

    assert not _engine_imports(mutation) <= ALLOWED_ENGINE_IMPORTS["pygame_renderer.py"]


def test_renderer_rng_mutations_are_detected() -> None:
    direct_choice = ast.parse("import numpy as np\nnp.random.choice([0, 1])\n")
    aliased_generator = ast.parse(
        "from numpy.random import default_rng as make_rng\nmake_rng()\n"
    )

    assert not _called_names(direct_choice).isdisjoint(RENDERER_FORBIDDEN_CALLS)
    assert _rng_imports(aliased_generator)


def test_state_probability_recomputation_mutation_is_detected() -> None:
    mutation = ast.parse(
        "vector = current_state_vector(state)\n"
        "d0 = abs(vector[0]) ** 2\n"
    )
    approved = ast.parse(
        'd0 = state.experiment.detector_probabilities["D0"]\n'
    )

    assert _recomputes_probability_from_state(mutation)
    assert not _recomputes_probability_from_state(approved)


def test_renderer_reads_detector_probabilities_from_engine_result() -> None:
    source = (VISUALIZATION_DIR / "pygame_renderer.py").read_text(encoding="utf-8")

    assert 'state.experiment.detector_probabilities["D0"]' in source
    assert 'state.experiment.detector_probabilities["D1"]' in source
    assert "current_state_vector(state)" in source


def test_controller_uses_only_approved_public_physics_entry_points() -> None:
    tree = _parse(VISUALIZATION_DIR / "pygame_controller.py")
    imports = _imported_modules(tree)
    calls = _called_names(tree)

    assert EXPERIMENT_MODULE in imports
    assert SIMULATION_MODULE in imports
    assert {"simulate_mach_zehnder", "simulate_elitzur_vaidman"} <= calls
    assert calls.isdisjoint(FORBIDDEN_PHYSICS_NAMES)
