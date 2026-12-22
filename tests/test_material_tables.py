"""Validation rules of the material page's tables."""

import pandas as pd

from models.database_models import MaterialData
from utils.material_tables import (
    aliases_from_table, default_spec_name, is_changed, materials_from_table, materials_table,
)


def material(code, name=None, height=2062.0, enabled=True):
    return MaterialData(code, "KW90", 0.5, 968.0, height, name or f"KW90 0.5X968X{height:g}", 2,
                        968.0 * height, enabled=enabled)


class TestMaterialTable:
    def test_unchanged_table_round_trips(self):
        stored = [material("A"), material("B", enabled=False)]
        materials, errors = materials_from_table(materials_table(stored), {m.material_code: m for m in stored})
        assert errors == []
        assert [is_changed(m, s) for m, s in zip(materials, stored)] == [False, False]

    def test_generated_name_follows_edited_sizes_but_a_custom_name_is_kept(self):
        stored = [material("A"), material("B", name="特注品")]
        table = materials_table(stored)
        table.loc[:, "height"] = 2100.0
        materials, errors = materials_from_table(table, {m.material_code: m for m in stored})
        assert errors == []
        assert [(m.spec_name, m.area) for m in materials] == [
            ("KW90 0.5X968X2100", 968.0 * 2100.0), ("特注品", 968.0 * 2100.0),
        ]

    def test_new_row_gets_a_name_and_is_used_by_default(self):
        table = materials_table([])
        table.loc[0] = [None, "NEW1", "SGCC", 1.6, 1219.0, 2438.0, None]
        materials, errors = materials_from_table(table, {})
        assert errors == []
        assert (materials[0].spec_name, materials[0].enabled, materials[0].unit) == ("SGCC 1.6X1219X2438", True, 2)

    def test_blank_rows_are_ignored_and_bad_rows_are_reported(self):
        table = materials_table([material("A")])
        table.loc[1] = [True, None, None, None, None, None, None]        # blank new row
        table.loc[2] = [True, "A", "KW90", 0.5, 968.0, 612.0, None]      # duplicate code
        table.loc[3] = [True, "C", "KW90", 0.0, 968.0, 612.0, None]      # thickness 0
        table.loc[4] = [True, None, "KW90", 0.5, 968.0, 612.0, None]     # no code
        table.loc[5] = [True, "D", None, 0.5, 968.0, 612.0, None]        # no material
        materials, errors = materials_from_table(table, {"A": material("A")})
        assert [m.material_code for m in materials] == ["A"]
        assert errors == [
            "A: 資材コードが重複しています",
            "C: 板厚・幅・高さは正の数値で入力してください",
            "5行目: 資材コードを入力してください",
            "D: 材質を入力してください",
        ]

    def test_default_spec_name(self):
        assert default_spec_name("KW90", 0.5, 968.0, 2062.0) == "KW90 0.5X968X2062"


class TestColorTable:
    TYPES = ["KW90", "SE/E8"]

    @staticmethod
    def table(rows):
        return pd.DataFrame(rows, columns=["color", "material_type"])

    def test_valid_rows(self):
        aliases, errors = aliases_from_table(self.table([["KWN-20", "SE/E8"], [" NT-43 ", "KW90"]]), self.TYPES)
        assert (aliases, errors) == ({"KWN-20": "SE/E8", "NT-43": "KW90"}, [])

    def test_blank_rows_are_ignored(self):
        aliases, errors = aliases_from_table(self.table([[None, None], ["KWN-20", "SE/E8"]]), self.TYPES)
        assert (aliases, errors) == ({"KWN-20": "SE/E8"}, [])

    def test_bad_rows_are_reported(self):
        rows = [["KWN-20", "SE/E8"], ["kwn20", "KW90"], [None, "KW90"], ["X-1", None], ["X-2", "SGCC"]]
        aliases, errors = aliases_from_table(self.table(rows), self.TYPES)
        assert aliases == {"KWN-20": "SE/E8"}
        assert errors == [
            "kwn20: 同じ色が重複しています",
            "3行目: 色を入力してください",
            "X-1: 材質を選択してください",
            "X-2: 材質を選択してください",
        ]
