"""
PI code expansion checked against the production sample in sample_data/.

sample_data/output.txt lists, for real orders, the finished size (Ｗ寸法/Ｈ寸法)
and the expanded cutting size (展開Ｗ/展開Ｈ) the shop floor actually used.
"""

import csv

import pytest

from models.database_models import MaterialDatabase, PiCodeData
from tests.conftest import PROJECT_ROOT


def expected_expansions():
    with open(PROJECT_ROOT / "sample_data" / "output.txt", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f, delimiter="\t"))
    header, cases = rows[0], []
    col = {name: header.index(name) for name in ["ＰＩコード", "Ｗ寸法", "Ｈ寸法", "展開Ｈ", "展開Ｗ"]}
    for line_number, row in enumerate(rows[1:], start=2):
        try:
            values = [float(row[col[name]]) for name in ["Ｗ寸法", "Ｈ寸法", "展開Ｗ", "展開Ｈ"]]
        except (ValueError, IndexError):
            continue
        cases.append(pytest.param(row[col["ＰＩコード"]], *values, id=f"line{line_number}"))
    return cases


CASES = expected_expansions()


def test_sample_output_has_expansion_rows():
    assert len(CASES) >= 20


@pytest.mark.parametrize("pi_code, width, height, expanded_width, expanded_height", CASES)
def test_expansion_matches_production_output(pi_code, width, height, expanded_width, expanded_height):
    pi = MaterialDatabase().get_pi_code(pi_code)
    assert pi is not None, f"PI code {pi_code} missing from data/materials.db"
    assert pi.expand_dimensions(width, height) == (expanded_width, expanded_height)


def test_plaster_offsets_are_not_added_to_the_panel():
    pi = PiCodeData("X", height_expansion=41, width_expansion=76, back_plate=0,
                    plaster=1, plaster_h=-20, plaster_w=-52)
    assert pi.expand_dimensions(1192, 571) == (1268, 612)


def test_default_database_does_not_depend_on_working_directory(tmp_path, monkeypatch):
    """Starting from another directory used to create and read an empty database there."""
    monkeypatch.chdir(tmp_path)
    db = MaterialDatabase()
    assert db.get_pi_code("77131000") is not None
    assert list(tmp_path.iterdir()) == []
