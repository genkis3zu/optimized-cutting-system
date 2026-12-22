"""Panel input file parsing, including the production export in sample_data/input.txt."""

from collections import Counter

import pytest

from models.database_models import MaterialDatabase
from processing.dimension_processor import DimensionInput
from processing.input_parser import (
    UNSPECIFIED_MATERIAL, canonical_material, map_header, parse_panel_text,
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
            "quantity": "数量", "material": "色", "thickness": "板厚", "row_key": "NCNO",
        }

    def test_first_row_values(self, production):
        assert production.rows[0] == {
            "id": "562210-88049", "width": 892, "height": 576, "quantity": 16,
            "material": "KW300", "thickness": 0.5, "priority": 5, "rotation": True,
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
            "material": "SGCC", "thickness": 6.0, "priority": 5, "rotation": True,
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
