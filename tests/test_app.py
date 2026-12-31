"""Tests for the Streamlit adapter, run headlessly through AppTest."""

from __future__ import annotations

import importlib
import inspect

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import app as app_module
from app import COMPARISON, ELITZUR_VAIDMAN, IMPERFECT, ZENO, main, state_rows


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


def _open_app() -> AppTest:
    return AppTest.from_file(app_module.__file__, default_timeout=30).run()


def _open_elitzur_vaidman() -> AppTest:
    app = _open_app()
    return app.sidebar.radio[0].set_value(ELITZUR_VAIDMAN).run()


def _metrics(app: AppTest) -> dict[str, str]:
    return {metric.label: metric.value for metric in app.metric}


def test_mach_zehnder_page_runs_an_experiment() -> None:
    app = _open_app()
    app.sidebar.button[0].click().run()

    assert not app.exception
    assert "Interference fringe" in [item.value for item in app.subheader]


def test_elitzur_vaidman_page_shows_the_balanced_benchmark() -> None:
    app = _open_elitzur_vaidman()

    assert not app.exception
    assert _metrics(app) == {
        "Found, not absorbed": "25.00%",
        "Efficiency": "33.33%",
        "D0 false-alarm rate": "0.000%",
        "Confidence after a D0 click": "100.00%",
    }
    assert "proves" in app.success[0].value


def test_phase_error_withdraws_the_claim_of_proof() -> None:
    app = _open_elitzur_vaidman()
    next(s for s in app.sidebar.slider if "Phase error" in s.label).set_value(0.1).run()

    assert not app.exception
    assert not app.success
    assert "not proof" in app.warning[0].value
    assert _metrics(app)["D0 false-alarm rate"] == "0.250%"


def test_imperfect_page_reports_evidence_next_to_efficiency() -> None:
    app = _open_app().sidebar.radio[0].set_value(IMPERFECT).run()

    assert not app.exception
    assert _metrics(app) == {
        "Efficiency": "24.95%",
        "D0 false-alarm rate": "0.336%",
        "Odds multiplier per D0 click": "×49.5",
        "Confidence after a D0 click": "98.02%",
    }


def test_zeno_page_reports_the_optimum_with_its_evidence() -> None:
    app = _open_app().sidebar.radio[0].set_value(ZENO).run()

    assert not app.exception
    assert _metrics(app)["Efficiency"] == "83.44%"
    assert "best choice is N =" in app.info[0].value


def test_zeno_page_admits_when_no_setting_is_trustworthy() -> None:
    app = _open_app().sidebar.radio[0].set_value(ZENO).run()
    next(s for s in app.sidebar.slider if "Visibility" in s.label).set_value(0.3).run()

    assert not app.exception
    assert "No N makes" in app.warning[0].value


@pytest.mark.parametrize("count", [2, 500])
def test_zeno_page_handles_its_range(count: int) -> None:
    app = _open_app().sidebar.radio[0].set_value(ZENO).run()
    app.sidebar.slider(key="zeno_n").set_value(count).run()

    assert not app.exception


def test_comparison_page_names_the_gentlest_scheme() -> None:
    app = _open_app().sidebar.radio[0].set_value(COMPARISON).run()

    assert not app.exception
    assert "Quantum Zeno is gentlest" in app.success[0].value


@pytest.mark.parametrize(
    ("label", "value", "message"),
    [("Visibility", 1.0, "Direct light is gentlest"), ("How strongly", 0.0, "No scheme")],
)
def test_comparison_page_admits_defeat(label: str, value: float, message: str) -> None:
    app = _open_app().sidebar.radio[0].set_value(COMPARISON).run()
    next(s for s in app.sidebar.slider if label in s.label).set_value(value).run()

    assert not app.exception
    assert message in app.warning[0].value


@pytest.mark.parametrize(
    ("page", "key"), [(ELITZUR_VAIDMAN, "ev_r1"), (IMPERFECT, "noisy_r1")]
)
@pytest.mark.parametrize("r1", [0.0, 1.0])
def test_extreme_reflectivities_render(page: str, key: str, r1: float) -> None:
    app = _open_app().sidebar.radio[0].set_value(page).run()
    app.sidebar.slider(key=key).set_value(r1).run()

    assert not app.exception


def test_app_uses_current_streamlit_dataframe_width_api() -> None:
    """The page avoids Streamlit's removed use_container_width argument."""
    source = inspect.getsource(importlib.import_module("app"))

    assert "use_container_width" not in source
    assert source.count('width="stretch"') == source.count("st.dataframe(")
