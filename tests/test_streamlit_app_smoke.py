"""
Smoke tests for the Streamlit app: every page renders and the main buttons
run without raising. These guard against the class of breakage where a
Streamlit/Plotly API the pages call no longer exists.
"""

import shutil

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from tests.conftest import APP_DIR, PROJECT_ROOT
import models.database_models as database_models
from models.core_models import OptimizationConstraints, Panel, SteelSheet
from models.database_models import MaterialDatabase
from processing.phase1_individual import IndividualMaterialProcessor

PAGES = sorted(str(p) for p in (APP_DIR / "views").glob("*.py"))
PANEL_INPUT = next(p for p in PAGES if "Panel_Input" in p)
OPTIMIZATION = next(p for p in PAGES if "Optimization" in p)
RESULTS = next(p for p in PAGES if "Results" in p)
MATERIALS = next(p for p in PAGES if "Materials" in p)


@pytest.fixture(autouse=True)
def app_database(tmp_path, monkeypatch):
    """Run the app against a throwaway copy of the database, so tests never write to data/."""
    copy = tmp_path / "materials.db"
    shutil.copy(database_models.DEFAULT_DB_PATH, copy)
    monkeypatch.setattr(database_models, "DEFAULT_DB_PATH", copy)
    st.cache_resource.clear()
    monkeypatch.chdir(PROJECT_ROOT)
    yield MaterialDatabase()
    st.cache_resource.clear()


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


@pytest.mark.parametrize("kerf, expected", [(0.0, [8]), (3.0, [4, 4])])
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


class TestRegisteredMaterials:
    """Cutting from the material table (登録材料)."""

    PANELS = [Panel("lux", 892, 571, 18, "KW90", 0.5, expanded_width=968, expanded_height=612)]

    def optimize(self, **session_state) -> AppTest:
        at = run(OPTIMIZATION, panels=self.PANELS,
                 optimization_constraints=OptimizationConstraints(kerf_width=0.0), **session_state)
        assert errors(at) == []
        at = click(at, "最適化を開始")
        assert errors(at) == []
        return at

    @staticmethod
    def sheet_names(at: AppTest) -> set:
        return {sheet.sheet.display_name
                for batch in at.session_state.optimization_results.processing_results
                for sheet in batch.placement_results}

    def test_panels_are_cut_from_matching_registered_materials(self):
        assert self.sheet_names(self.optimize()) == {"KW90 0.5X968X612"}

    def test_materials_left_out_on_the_page_are_not_used(self, app_database):
        short_sheet = next(m for m in app_database.get_all_materials() if m.spec_name == "KW90 0.5X968X612")
        settings = {"algorithm": "auto", "sheet_selection": "yield", "use_registered_stock": True,
                    "excluded_stock_codes": [short_sheet.material_code]}
        names = self.sheet_names(self.optimize(optimization_settings=settings))
        assert names and "KW90 0.5X968X612" not in names
        assert all(name.startswith("KW90 0.5X") for name in names)

    def test_materials_unchecked_in_the_material_table_are_not_used(self, app_database):
        short_sheet = next(m for m in app_database.get_all_materials() if m.spec_name == "KW90 0.5X968X612")
        short_sheet.enabled = False
        app_database.save_materials([short_sheet])
        assert "KW90 0.5X968X612" not in self.sheet_names(self.optimize())

    def test_registered_materials_can_be_switched_off(self):
        settings = {"algorithm": "auto", "sheet_selection": "yield", "use_registered_stock": False,
                    "excluded_stock_codes": []}
        at = self.optimize(optimization_settings=settings)
        sizes = {(sheet.sheet.width, sheet.sheet.height)
                 for batch in at.session_state.optimization_results.processing_results
                 for sheet in batch.placement_results}
        assert sizes == {(1500.0, 3100.0)}

    @pytest.mark.parametrize("algorithm, expected", [("grid", "SimpleMath"), ("shelf", "ComplexAlgorithm_FirstFit")])
    def test_chosen_algorithm_is_used(self, algorithm, expected):
        settings = {"algorithm": algorithm, "sheet_selection": "fewest", "use_registered_stock": True,
                    "excluded_stock_codes": []}
        at = self.optimize(optimization_settings=settings)
        assert [b.algorithm_used for b in at.session_state.optimization_results.processing_results] == [expected]

    def test_results_page_shows_the_tables(self):
        result = IndividualMaterialProcessor(
            stock_sheets=[SteelSheet(width=968, height=612, thickness=0.5, material="KW90",
                                     material_code="064766", name="KW90 0.5X968X612")]
        ).process_all_materials(self.PANELS, kerf_width=0.0)
        at = run(RESULTS, panels=self.PANELS, optimization_results=result)
        assert errors(at) == []
        usage, per_panel, per_sheet, offcuts = [frame.value for frame in at.dataframe[:4]]
        assert len(offcuts) == 0   # 968x612 panels on 968x612 sheets leave nothing
        assert usage.iloc[0].to_dict() == {
            "材質": "KW90", "板厚(mm)": 0.5, "鋼板サイズ": "KW90 0.5X968X612", "資材コード": "064766",
            "使用枚数": 18, "パネル数": 18, "素材総面積(m²)": 10.663, "製品総面積(m²)": 10.663, "歩留まり率": "100%",
        }
        assert per_panel.iloc[0]["鋼板サイズ"] == "KW90 0.5X968X612 ×18"
        assert (per_panel.iloc[0]["配置数"], per_panel.iloc[0]["未配置数"]) == (18, 0)
        assert len(per_sheet) == 18


class TestMaterialTablePage:
    def test_saving_without_edits_changes_nothing(self, app_database):
        before = app_database.get_all_materials()
        at = click(run(MATERIALS), "変更を保存")
        assert errors(at) == []
        assert [m.material_code for m in app_database.get_all_materials()] == [m.material_code for m in before]
        assert any("変更はありません" in info.value for info in at.info)

    def test_unchecking_all_shown_materials(self, app_database):
        at = click(run(MATERIALS), "表示中をすべて外す")
        assert errors(at) == []
        assert app_database.get_enabled_materials() == []
        at = click(at, "表示中をすべて使用")
        assert len(app_database.get_enabled_materials()) == len(app_database.get_all_materials())


def test_material_database_edits(app_database):
    from models.database_models import MaterialData

    count = len(app_database.get_all_materials())
    new = MaterialData("TEST001", "KW90", 0.5, 968.0, 1500.0, "KW90 0.5X968X1500", 2, 968.0 * 1500.0)
    app_database.save_materials([new])
    assert len(app_database.get_all_materials()) == count + 1

    new.height, new.enabled = 1600.0, False
    app_database.save_materials([new])
    stored = app_database.get_material_by_code("TEST001")
    assert (stored.height, stored.area, stored.enabled) == (1600.0, 968.0 * 1600.0, False)
    assert len(app_database.get_all_materials()) == count + 1

    assert app_database.delete_materials(["TEST001"]) == 1
    assert app_database.get_material_by_code("TEST001") is None


class TestColorToMaterialTable:
    """色と材質の対応 on the material page and its effect on panels."""

    GRID = [{"id": "556940-86893", "width": 892, "height": 471, "quantity": 2, "material": "KWN-20",
             "thickness": 0.5, "priority": 5, "rotation": True, "pi_code": "77134100"}]

    def test_colour_typed_as_material_is_replaced_when_the_panel_is_registered(self):
        at = click(run(PANEL_INPUT, panel_grid=self.GRID), "全パネルを追加")
        assert errors(at) == []
        panel = at.session_state.panels[0]
        assert (panel.material, panel.color) == ("SE/E8", "KWN-20")

    def test_panels_follow_a_mapping_added_later(self, app_database):
        app_database.save_material_aliases({})
        at = click(run(PANEL_INPUT, panel_grid=self.GRID), "全パネルを追加")
        panel = at.session_state.panels[0]
        assert (panel.material, panel.color) == ("KWN-20", "")

        app_database.save_material_aliases({"KWN-20": "SE/E8"})
        at = run(OPTIMIZATION, panels=[panel],
                 optimization_constraints=OptimizationConstraints(kerf_width=0.0))
        assert errors(at) == []
        assert (at.session_state.panels[0].material, at.session_state.panels[0].color) == ("SE/E8", "KWN-20")
        at = click(at, "最適化を開始")
        sheets = [sheet.sheet for batch in at.session_state.optimization_results.processing_results
                  for sheet in batch.placement_results]
        assert sheets and all(sheet.material == "SE/E8" for sheet in sheets)

    def test_saving_the_table_without_edits_changes_nothing(self, app_database):
        at = click(run(MATERIALS), "対応表を保存")
        assert errors(at) == []
        assert app_database.get_material_aliases() == {"KWN-20": "SE/E8"}

    def test_results_table_shows_the_colour(self):
        panels = [Panel("lux", 892, 471, 2, "SE/E8", 0.5, color="KWN-20")]
        result = IndividualMaterialProcessor().process_all_materials(panels, kerf_width=0.0)
        at = run(RESULTS, panels=panels, optimization_results=result)
        assert errors(at) == []
        per_panel = at.dataframe[1].value
        assert (per_panel.iloc[0]["色"], per_panel.iloc[0]["材質"]) == ("KWN-20", "SE/E8")


def test_material_alias_table_is_replaced_as_a_whole(app_database):
    app_database.save_material_aliases({"A-1": "KW90", "B-2": "SE/E8"})
    assert app_database.get_material_aliases() == {"A-1": "KW90", "B-2": "SE/E8"}
    app_database.save_material_aliases({"B-2": "KW90"})
    assert app_database.get_material_aliases() == {"B-2": "KW90"}


class TestOffcutReuseOnThePages:
    """残材の再利用: the setting on the Optimization page and what the Results page shows."""

    PANELS = [Panel("large", 1192, 571, 2, "KW90", 0.5, expanded_width=1268, expanded_height=612),
              Panel("small", 513, 571, 2, "KW90", 0.5, expanded_width=589, expanded_height=612)]
    LONG_SHEET_ONLY = {"algorithm": "grid", "sheet_selection": "fewest", "use_registered_stock": True,
                       "excluded_stock_codes": []}

    def optimize(self, reuse_offcuts: bool) -> AppTest:
        settings = dict(self.LONG_SHEET_ONLY, reuse_offcuts=reuse_offcuts)
        at = run(OPTIMIZATION, panels=self.PANELS, optimization_settings=settings,
                 optimization_constraints=OptimizationConstraints(kerf_width=0.0))
        assert errors(at) == []
        at = click(at, "最適化を開始")
        assert errors(at) == []
        return at

    @staticmethod
    def offcut_pieces(at: AppTest) -> int:
        return sum(pp.from_offcut
                   for batch in at.session_state.optimization_results.processing_results
                   for sheet in batch.placement_results for pp in sheet.panels)

    def test_setting_switches_offcut_reuse(self):
        assert self.offcut_pieces(self.optimize(reuse_offcuts=True)) > 0
        assert self.offcut_pieces(self.optimize(reuse_offcuts=False)) == 0

    def test_settings_saved_before_the_option_existed_still_work(self):
        at = run(OPTIMIZATION, panels=self.PANELS, optimization_settings=dict(self.LONG_SHEET_ONLY))
        assert errors(at) == []
        assert at.session_state.optimization_settings["reuse_offcuts"] is True

    def test_results_show_offcut_pieces_and_unused_offcuts(self):
        stock_sheet = SteelSheet(width=1268, height=2062, thickness=0.5, material="KW90",
                                 material_code="064741", name="KW90 0.5X1268X2062")
        result = IndividualMaterialProcessor(stock_sheets=[stock_sheet], algorithm="grid").process_all_materials(
            self.PANELS, kerf_width=0.0)
        at = run(RESULTS, panels=self.PANELS, optimization_results=result)
        assert errors(at) == []
        usage, per_panel, per_sheet, offcuts = [frame.value for frame in at.dataframe[:4]]
        assert usage.iloc[0]["使用枚数"] == 1
        assert dict(zip(per_panel["パネルID"], per_panel["うち残材取り"])) == {"large": 0, "small": 2}
        assert per_sheet.iloc[0]["うち残材取り"] == 2
        assert [(row["残材W"], row["残材H"]) for _, row in offcuts.iterrows()] == [(1268.0, 226.0), (90.0, 612.0)]
