"""
Smoke tests for the Streamlit app: every page renders and the main buttons
run without raising. These guard against the class of breakage where a
Streamlit/Plotly API the pages call no longer exists.
"""

import pytest
from streamlit.testing.v1 import AppTest

from tests.conftest import APP_DIR, PROJECT_ROOT
from models.core_models import OptimizationConstraints, Panel, SteelSheet
from processing.phase1_individual import IndividualMaterialProcessor

PAGES = sorted(str(p) for p in (APP_DIR / "views").glob("*.py"))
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
    at = click(run(str(APP_DIR / "app.py")), "デモを実行")
    assert errors(at) == []
    assert any("デモが完了" in s.value for s in at.success)


@pytest.mark.parametrize("label", ["行を追加", "全パネルを追加", "セッションをエクスポート", "全パネルを削除"])
def test_panel_input_buttons(label):
    assert errors(click(run(PANEL_INPUT), label)) == []


def test_add_all_panels_fills_workspace():
    at = click(run(PANEL_INPUT), "全パネルを追加")
    assert len(at.session_state.panels) > 0


def test_optimization_runs_and_stores_results():
    at = run(OPTIMIZATION, panels=[Panel("a", 968, 712, 12, "SGCC", 6.0)])
    assert errors(at) == []
    at = click(at, "最適化を開始")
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


def sheets_used(at: AppTest) -> list:
    return [len(sheet.panels)
            for batch in at.session_state.optimization_results.processing_results
            for sheet in batch.placement_results]


@pytest.mark.parametrize("kerf, expected", [(0.0, [8]), (3.0, [3, 3, 2])])
def test_optimization_uses_the_sidebar_kerf(kerf, expected):
    """2 x 4 panels of 750x775 fill a 1500x3100 sheet only when no kerf is left."""
    at = run(OPTIMIZATION,
             panels=[Panel("k", 750, 775, 8, "SGCC", 6.0)],
             optimization_constraints=OptimizationConstraints(kerf_width=kerf))
    at = click(at, "最適化を開始")
    assert errors(at) == []
    assert sheets_used(at) == expected


def test_optimization_uses_the_sidebar_sheet_template():
    at = run(OPTIMIZATION,
             panels=[Panel("a", 968, 712, 6, "SGCC", 6.0)],
             optimization_constraints=OptimizationConstraints(kerf_width=0.0),
             sheet_templates={"SGCC": SteelSheet(width=968, height=2200, thickness=6.0, material="SGCC")})
    at = click(at, "最適化を開始")
    assert errors(at) == []
    assert sheets_used(at) == [3, 3]


def test_added_panels_get_their_pi_code_expansion():
    """Panels registered from the grid are optimized on their expanded dimensions."""
    grid = [{"id": "lux", "width": 1192, "height": 571, "quantity": 2, "material": "KW90",
             "thickness": 0.5, "priority": 5, "rotation": True, "pi_code": "77131000"},
            {"id": "plain", "width": 500, "height": 400, "quantity": 1, "material": "KW90",
             "thickness": 0.5, "priority": 5, "rotation": True, "pi_code": ""}]
    at = click(run(PANEL_INPUT, panel_grid=grid), "全パネルを追加")
    assert errors(at) == []
    sizes = {p.id: (p.cutting_width, p.cutting_height) for p in at.session_state.panels}
    assert sizes == {"lux": (1268.0, 612.0), "plain": (500, 400)}


def test_grid_keeps_values_that_are_not_in_any_preset_list():
    """Material, thickness and half-millimetre sizes from a file must reach the panel unchanged."""
    grid = [{"id": "553471-88698", "width": 767.5, "height": 571, "quantity": 2, "material": "KW90",
             "thickness": 0.5, "priority": 5, "rotation": True, "pi_code": "77131000"},
            {"id": "long", "width": 1932, "height": 171, "quantity": 4, "material": "未指定",
             "thickness": 0.4, "priority": 5, "rotation": True, "pi_code": ""}]
    at = click(run(PANEL_INPUT, panel_grid=grid), "全パネルを追加")
    assert errors(at) == []
    registered = {p.id: (p.width, p.height, p.material, p.thickness) for p in at.session_state.panels}
    assert registered == {"553471-88698": (767.5, 571, "KW90", 0.5), "long": (1932, 171, "未指定", 0.4)}
