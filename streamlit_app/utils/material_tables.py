#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Conversions between the material page's tables and the stored data
材料管理ページの表と保存データの相互変換

Kept free of Streamlit calls so the validation rules can be tested directly.
"""

from typing import Dict, List, Tuple

import pandas as pd

from models.database_models import MaterialData
from processing.input_parser import normalize_key

# Table column -> display label
COLUMN_LABELS = {
    'enabled': '使用',
    'material_code': '資材コード',
    'material_type': '材質',
    'thickness': '板厚(mm)',
    'width': '幅(mm)',
    'height': '高さ(mm)',
    'spec_name': '仕様名',
}


def materials_table(materials: List[MaterialData]) -> pd.DataFrame:
    """Materials as the table shown in the editor"""
    return pd.DataFrame(
        [{column: getattr(material, column) for column in COLUMN_LABELS} for material in materials],
        columns=list(COLUMN_LABELS)
    ).astype({
        'enabled': 'boolean', 'material_code': 'string', 'material_type': 'string',
        'thickness': 'float', 'width': 'float', 'height': 'float', 'spec_name': 'string'
    })


def default_spec_name(material_type: str, thickness: float, width: float, height: float) -> str:
    """Name in the form the material list uses, e.g. KW90 0.5X968X2062"""
    return f"{material_type} {thickness:g}X{width:g}X{height:g}"


def materials_from_table(table: pd.DataFrame, existing: dict) -> Tuple[List[MaterialData], List[str]]:
    """
    Turn the edited table into materials, collecting what is wrong with it
    編集後の表を材料データに変換し、入力の誤りを集める

    Returns:
        (materials, errors): errors is empty when every row is valid
    """
    materials, errors, seen = [], [], set()

    for number, record in enumerate(table.to_dict('records'), start=1):
        def text(key: str) -> str:
            value = record.get(key)
            return '' if value is None or pd.isna(value) else str(value).strip()

        def number_of(key: str):
            value = record.get(key)
            return None if value is None or pd.isna(value) else float(value)

        code, material_type = text('material_code'), text('material_type')
        thickness, width, height = number_of('thickness'), number_of('width'), number_of('height')

        if not any([code, material_type, thickness, width, height]):
            continue  # blank new row

        label = code or f"{number}行目"
        if not code:
            errors.append(f"{label}: 資材コードを入力してください")
            continue
        if code in seen:
            errors.append(f"{label}: 資材コードが重複しています")
            continue
        seen.add(code)
        if not material_type:
            errors.append(f"{label}: 材質を入力してください")
            continue
        if not all(value is not None and value > 0 for value in (thickness, width, height)):
            errors.append(f"{label}: 板厚・幅・高さは正の数値で入力してください")
            continue

        previous = existing.get(code)
        enabled = record.get('enabled')

        # A name that was generated from the sizes follows them when they are edited
        spec_name = text('spec_name')
        if previous and spec_name == previous.spec_name == default_spec_name(
                previous.material_type, previous.thickness, previous.width, previous.height):
            spec_name = ''
        materials.append(MaterialData(
            material_code=code,
            material_type=material_type,
            thickness=thickness,
            width=width,
            height=height,
            spec_name=spec_name or default_spec_name(material_type, thickness, width, height),
            unit=previous.unit if previous else 2,
            area=width * height,
            enabled=True if enabled is None or pd.isna(enabled) else bool(enabled)
        ))

    return materials, errors


def is_changed(material: MaterialData, previous: MaterialData) -> bool:
    """True when the edited row differs from what is stored"""
    fields = ['material_type', 'thickness', 'width', 'height', 'spec_name', 'enabled']
    return any(getattr(material, name) != getattr(previous, name) for name in fields)


def aliases_from_table(table: pd.DataFrame, material_types: List[str]) -> Tuple[Dict[str, str], List[str]]:
    """
    Turn the edited colour -> material table into a dict, collecting what is wrong with it
    編集後の「色と材質の対応」表を辞書に変換し、入力の誤りを集める

    Returns:
        (aliases, errors): errors is empty when every row is valid
    """
    aliases, errors, seen = {}, [], set()

    for number, record in enumerate(table.to_dict('records'), start=1):
        def text(key: str) -> str:
            value = record.get(key)
            return '' if value is None or pd.isna(value) else str(value).strip()

        color, material_type = text('color'), text('material_type')

        if not color and not material_type:
            continue  # blank new row
        if not color:
            errors.append(f"{number}行目: 色を入力してください")
        elif normalize_key(color) in seen:
            errors.append(f"{color}: 同じ色が重複しています")
        elif material_type not in material_types:
            errors.append(f"{color}: 材質を選択してください")
        else:
            seen.add(normalize_key(color))
            aliases[color] = material_type

    return aliases, errors
