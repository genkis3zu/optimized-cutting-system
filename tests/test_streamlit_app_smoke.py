"""
Smoke tests for the Streamlit app: every page renders and the main buttons
run without raising. These guard against the class of breakage where a
Streamlit/Plotly API the pages call no longer exists.
"""

import pytest
from streamlit.testing.v1 import AppTest

from tests.conftest import APP_DIR, PROJECT_ROOT
from models.core_models import Panel
from processing.phase1_individual import IndividualMaterialProcessor

PAGES = sorted(str(p) for p in (APP_DIR / "pages").glob("*.py"))
PANEL_INPUT = next(p for p in PAGES if "Panel_Input" in p)
OPTIMIZATION = next(p for p in PAGES if "Optimization" in p)
RESULTS = next(p for p in PAGES if "Results" in p)


@pytest.fixture(autouse=True)
def run_from_project_root(monkeypatch):
    """The app opens data/materials.db relative to the working directory."""
    monkeypatch.chdir(PROJECT_ROOT)


def run(script: str, **session_state) -> AppTest:
    at = AppTest.from_file(script, default_timeout=30)
    for key, value in session_state.items():
        at.session_state[key] = value
    return at.run()


def click(at: AppTest, label: str) -> AppTest:
    button = next(b for b in at.button if label in b.label)
    return button.click().run()


def errors(at: AppTest) -> list:
    return [str(e.value) for e in at.exception]


@pytest.mark.parametrize("script", [str(APP_DIR / "app.py"), *PAGES])
def test_page_renders(script):
    assert errors(run(script)) == []


def test_home_demo_button():
    at = click(run(str(APP_DIR / "app.py")), "Demo")
    assert errors(at) == []
    assert any("Demo completed" in s.value for s in at.success)


@pytest.mark.parametrize("label", ["Add Row", "Add All Panels", "Export Session", "Clear All Panels"])
def test_panel_input_buttons(label):
    assert errors(click(run(PANEL_INPUT), label)) == []


def test_add_all_panels_fills_workspace():
    at = click(run(PANEL_INPUT), "Add All Panels")
    assert len(at.session_state.panels) > 0


def test_optimization_runs_and_stores_results():
    at = run(OPTIMIZATION, panels=[Panel("a", 968, 712, 12, "SGCC", 6.0)])
    assert errors(at) == []
    at = click(at, "Start Optimization")
    assert errors(at) == []
    assert at.session_state.optimization_results is not None


def test_optimization_page_with_material_without_template():
    """A material that has no sheet template (e.g. KW90) must not crash pre-analysis."""
    at = run(OPTIMIZATION, panels=[Panel("k", 892, 571, 2, "KW90", 0.5)])
    assert errors(at) == []


def test_results_page_draws_cutting_plan():
    panels = [Panel("a", 968, 712, 12, "SGCC", 6.0)]
    result = IndividualMaterialProcessor().process_all_materials(panels)
    at = run(RESULTS, panels=panels, optimization_results=result)
    assert errors(at) == []
