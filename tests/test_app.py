"""Smoke tests for the minimal Streamlit Phase 1 adapter."""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

import numpy as np
import pytest

from app import PAGE_TITLE, main, state_rows


def test_state_rows_expose_complex_amplitudes_and_probabilities() -> None:
    """The teaching table displays both complex data and Born weights."""
    state = np.array([1.0, 1j], dtype=np.complex128) / np.sqrt(2.0)

    rows = state_rows(state)

    assert [row["path"] for row in rows] == ["upper", "lower"]
    assert rows[0]["amplitude"] == "0.707107+0.000000j"
    assert rows[1]["amplitude"] == "0.000000+0.707107j"
    assert rows[0]["probability"] == pytest.approx(0.5)
    assert rows[1]["probability"] == pytest.approx(0.5)


def test_app_import_is_side_effect_free() -> None:
    """Importing the app defines its entry point without running the page."""
    module = importlib.import_module("app")

    assert module.main is main
    assert callable(module.main)


def test_page_title_matches_phase_requirement() -> None:
    """The required scientific page title is kept verbatim."""
    assert PAGE_TITLE == (
        "Quantum Counterfactuality Lab — Phase 1: Mach–Zehnder Interferometer"
    )


def test_app_uses_current_streamlit_dataframe_width_api() -> None:
    """The page avoids Streamlit's removed use_container_width argument."""
    source = inspect.getsource(importlib.import_module("app"))

    assert "use_container_width" not in source
    assert source.count('width="stretch"') == 2


def test_readme_documents_required_physics_and_commands() -> None:
    """The handoff documentation records conventions, usage, and scope."""
    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")

    for required_text in (
        "B(R)",
        "P(\\phi)",
        "B(R_2)P(\\phi)B(R_1)",
        "D0",
        "dark port",
        "D1",
        "bright port",
        "python3 -m pytest -q",
        "python3 scripts/run_phase_1_analysis.py",
        "streamlit run app.py",
        "Elitzur–Vaidman",
        "AI",
    ):
        assert required_text in readme
