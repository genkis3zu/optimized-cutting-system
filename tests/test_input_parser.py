"""Panel input file parsing, including the production export in sample_data/input.txt."""

from collections import Counter

import pytest

from models.core_models import SteelSheet
from models.database_models import MaterialDatabase
from processing.dimension_processor import DimensionInput
from processing.input_parser import (
    UNSPECIFIED_MATERIAL, canonical_material, map_header, parse_panel_text, resolve_material,
)
from processing.integrated_processor import IntegratedProcessor
from tests.conftest import PROJECT_ROOT


def read(relative_path):
    return (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def known_materials():
    return MaterialDatabase().get_material_types()


@pytest.fixture(scope="module")
def production(known_materials):
    return parse_panel_text(read("sample_data/input.txt"), known_materials=known_materials)


class TestProductionFormat:
    def test_every_row_is_read(self, production):
        assert production.has_header
        assert production.delimiter == "\t"
        assert len(production.rows) == 66
        assert production.skipped == []

    def test_columns_are_matched_by_name(self, production):
        assert production.columns == {
            "id": "製造番号", "pi_code": "PI", "width": "W", "height": "H",
            "quantity": "数量", "color": "色", "thickness": "板厚", "row_key": "NCNO",
        }

    def test_first_row_values(self, production):
        assert production.rows[0] == {
            "id": "562210-88049", "width": 892, "height": 576, "quantity": 16,
            "material": "KW300", "color": "KW-300", "thickness": 0.5, "priority": 5, "rotation": True,
            "pi_code": "77131000",
        }

    def test_half_millimetre_sizes_are_kept(self, production):
        assert production.rows[1]["width"] == 767.5

    def test_total_quantity(self, production):
        assert sum(row["quantity"] for row in production.rows) == 477

    def test_ids_are_unique(self, production):
        assert len({row["id"] for row in production.rows}) == 66

    def test_materials_follow_the_material_table_spelling(self, production):
        counts = Counter((row["material"], row["thickness"]) for row in production.rows)
        assert counts[("KW90", 0.5)] == 34      # written KW-90 in the file
        assert counts[("KW300", 0.5)] == 2
        assert counts[("NT-43", 0.5)] == 1      # not in the material table: kept as written
        assert counts[(UNSPECIFIED_MATERIAL, 0.4)] == 22  # empty 色 column

    def test_whole_file_runs_through_the_workflow(self, production):
        """Every row becomes a panel, including the 1932x171 one that only fits when turned."""
        inputs = [
            DimensionInput(row["id"], row["pi_code"], float(row["width"]), float(row["height"]),
                           row["quantity"], row["material"], row["thickness"])
            for row in production.rows
        ]
        processor = IntegratedProcessor()
        result = processor.process_complete_workflow(inputs)
        assert processor.dimension_processor.rejected_inputs == []
        batches = result.individual_optimization_result.processing_results
        placed = sum(len(sheet.panels) for batch in batches for sheet in batch.placement_results)
        unplaced = sum(len(batch.unplaced_panels) for batch in batches)
        assert placed + unplaced == 477
        assert unplaced == 0


class TestHeaderFiles:
    def test_bundled_csv_sample(self):
        result = parse_panel_text(read("sample_panel_data.csv"))
        assert result.has_header
        assert len(result.rows) == 6
        assert result.rows[0] == {
            "id": "Panel_968x712", "width": 968, "height": 712, "quantity": 12,
            "material": "SGCC", "color": "", "thickness": 6.0, "priority": 5, "rotation": True,
            "pi_code": "18131000",
        }
        assert result.rows[3]["pi_code"] == ""

    def test_column_order_and_extra_columns_do_not_matter(self):
        text = "備考,高さ,幅,数量,材質,板厚\nメモ,712,968,3,SGCC,1.6\n"
        row = parse_panel_text(text).rows[0]
        assert (row["width"], row["height"], row["quantity"], row["thickness"]) == (968, 712, 3, 1.6)

    def test_full_width_headers_and_digits(self):
        text = "製番\tＰＩコード\tＷ寸法\tＨ寸法\t数量\n559683\t77131000\t１１９２\t571\t2\n"
        row = parse_panel_text(text).rows[0]
        assert (row["id"], row["pi_code"], row["width"], row["height"]) == ("559683", "77131000", 1192, 571)

    def test_bad_rows_are_reported_not_dropped_silently(self):
        text = "id,width,height,quantity\na,968,712,2\nb,abc,712,2\nc,968,712,0\n"
        result = parse_panel_text(text)
        assert [row["id"] for row in result.rows] == ["a"]
        assert [(s.line_number, s.reason) for s in result.skipped] == [
            (3, "幅・高さが数値ではありません"), (4, "数量が正しくありません（0）"),
        ]

    def test_repeated_ids_get_a_suffix(self):
        text = "id,width,height\nA,500,500\nA,600,600\nA,700,700\n"
        assert [row["id"] for row in parse_panel_text(text).rows] == ["A", "A-2", "A-3"]

    def test_a_number_row_is_not_taken_for_a_header(self):
        assert map_header(["562210", "77131000", "892", "576"]) == {}


class TestFilesWithoutHeader:
    def test_bundled_text_sample(self):
        result = parse_panel_text(read("sample_panel_data.txt"))
        assert not result.has_header
        assert len(result.rows) == 6
        assert result.skipped == []
        assert result.rows[0]["id"] == "Panel_968x712"
        assert (result.rows[5]["material"], result.rows[5]["thickness"]) == ("KW90", 0.5)

    def test_values_are_taken_by_position(self):
        row = parse_panel_text("P1,968,712,4,SGCC,1.6\n").rows[0]
        assert (row["id"], row["width"], row["height"], row["quantity"], row["material"], row["thickness"]) == \
            ("P1", 968, 712, 4, "SGCC", 1.6)

    def test_empty_text(self):
        assert parse_panel_text("").rows == []


def test_canonical_material():
    known = ["KW90", "SE/E24"]
    assert canonical_material("KW-90", known) == "KW90"
    assert canonical_material("ｋｗ-90", known) == "KW90"
    assert canonical_material("se/e24", known) == "SE/E24"
    assert canonical_material("NT-43", known) == "NT-43"


class TestColorToMaterial:
    """The colour -> material table (色と材質の対応)."""

    KNOWN = ["KW90", "SE/E8"]
    ALIASES = {"KWN-20": "SE/E8"}

    def test_mapped_colour_gives_the_material_and_keeps_the_colour(self):
        assert resolve_material("KWN-20", self.KNOWN, self.ALIASES) == ("SE/E8", "KWN-20")

    def test_colour_is_compared_loosely(self):
        assert resolve_material("ｋｗｎ20", self.KNOWN, self.ALIASES) == ("SE/E8", "kwn20")

    def test_unmapped_names_are_only_spelled_like_the_material_table(self):
        assert resolve_material("KW-90", self.KNOWN, self.ALIASES) == ("KW90", "")
        assert resolve_material("NT-43", self.KNOWN, self.ALIASES) == ("NT-43", "")

    def test_material_names_are_not_treated_as_colours(self):
        assert resolve_material("SE/E8", self.KNOWN, self.ALIASES) == ("SE/E8", "")

    def test_colour_column_of_a_file(self):
        text = "製造番号\tPI\tW\tH\t数量\t色\t板厚\n556940\t77134100\t892\t471\t2\tKWN-20\t0.5\n"
        row = parse_panel_text(text, known_materials=self.KNOWN, material_aliases=self.ALIASES).rows[0]
        assert (row["material"], row["color"]) == ("SE/E8", "KWN-20")

    def test_material_column_wins_over_the_colour_column(self):
        text = "id,幅,高さ,材質,色\na,500,500,KW90,KWN-20\nb,500,500,,KWN-20\nc,500,500,,\n"
        rows = parse_panel_text(text, known_materials=self.KNOWN, material_aliases=self.ALIASES).rows
        assert [(r["material"], r["color"]) for r in rows] == [
            ("KW90", "KWN-20"), ("SE/E8", "KWN-20"), (UNSPECIFIED_MATERIAL, ""),
        ]

    def test_colour_typed_into_the_material_column(self):
        text = "id,幅,高さ,材質\na,500,500,KWN-20\n"
        row = parse_panel_text(text, known_materials=self.KNOWN, material_aliases=self.ALIASES).rows[0]
        assert (row["material"], row["color"]) == ("SE/E8", "KWN-20")

    def test_bundled_table_matches_the_production_sample(self):
        """sample_data/output.txt cuts colour KWN-20 from SE/E8 sheets."""
        assert MaterialDatabase().get_material_aliases().get("KWN-20") == "SE/E8"

    def test_painted_panels_are_cut_from_the_mapped_stock(self):
        """Colour KWN-20, 892x471 x2 with PI 77134100: the sample output cuts it from SE/E8 0.5mm stock."""
        database = MaterialDatabase()
        stock = [
            SteelSheet(width=m.width, height=m.height, thickness=m.thickness, material=m.material_type,
                       material_code=m.material_code, name=m.spec_name)
            for m in database.get_enabled_materials()
        ]
        text = "製造番号\tPI\tW\tH\t数量\t色\t板厚\n556940\t77134100\t892\t471\t2\tKWN-20\t0.5\n"
        row = parse_panel_text(text, known_materials=database.get_material_types(),
                               material_aliases=database.get_material_aliases()).rows[0]
        result = IntegratedProcessor(stock_sheets=stock).process_complete_workflow([
            DimensionInput(row["id"], row["pi_code"], row["width"], row["height"], row["quantity"],
                           row["material"], row["thickness"], color=row["color"])
        ])
        batch = result.individual_optimization_result.processing_results[0]
        placed = [pp for sheet in batch.placement_results for pp in sheet.panels]
        assert len(placed) == 2
        assert {pp.panel.color for pp in placed} == {"KWN-20"}
        assert {(pp.panel.cutting_width, pp.panel.cutting_height) for pp in placed} == {(963.0, 512.0)}
        for sheet in batch.placement_results:
            assert sheet.sheet.material == "SE/E8" and sheet.sheet.thickness == 0.5
            assert sheet.sheet.material_code  # a registered sheet, not the fallback template
