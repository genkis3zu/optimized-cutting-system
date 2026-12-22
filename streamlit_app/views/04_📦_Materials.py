#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Material Manager - 材料管理ページ

Registered stock sheets (登録材料) as an editable table. Panels are cut from
the materials marked 使用 whose 材質 and 板厚 match.
"""

import streamlit as st
import pandas as pd
import sys
from pathlib import Path
from typing import List, Tuple

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from models.database_models import MaterialData
from utils.session_manager import initialize_session_state, get_material_database
from components.sidebar import render_sidebar

# Page configuration
st.set_page_config(
    page_title="材料管理 - 鋼板切断最適化システム",
    page_icon="📦",
    layout="wide"
)

# Initialize session
initialize_session_state()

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


def save_changes(db, edited: pd.DataFrame, shown: List[MaterialData], all_materials: List[MaterialData]) -> None:
    """Write the edited rows to the material table"""
    existing = {material.material_code: material for material in all_materials}
    shown_codes = {material.material_code for material in shown}

    materials, errors = materials_from_table(edited, existing)

    # A new code must not overwrite a material that the current filter hides
    for material in materials:
        if material.material_code in existing and material.material_code not in shown_codes:
            errors.append(f"{material.material_code}: 同じ資材コードの材料が既に登録されています（絞り込みで非表示）")

    if errors:
        st.error("保存できませんでした。次の行を修正してください。")
        for error in errors[:15]:
            st.text(f"  • {error}")
        return

    to_save = [
        material for material in materials
        if material.material_code not in existing or is_changed(material, existing[material.material_code])
    ]
    to_delete = sorted(shown_codes - {material.material_code for material in materials})

    if not to_save and not to_delete:
        st.info("変更はありません")
        return

    db.save_materials(to_save)
    db.delete_materials(to_delete)

    added = sum(1 for material in to_save if material.material_code not in existing)
    st.session_state.materials_notice = (
        f"✅ 保存しました（追加 {added} 件・更新 {len(to_save) - added} 件・削除 {len(to_delete)} 件）"
    )
    st.session_state.materials_version = st.session_state.get('materials_version', 0) + 1
    st.rerun()


def set_enabled(db, materials: List[MaterialData], enabled: bool) -> None:
    """Mark the shown materials as used / not used"""
    changed = [material for material in materials if material.enabled != enabled]
    for material in changed:
        material.enabled = enabled
    if changed:
        db.save_materials(changed)
    st.session_state.materials_notice = f"✅ {len(changed)} 件を「{'使用する' if enabled else '使用しない'}」に変更しました"
    st.session_state.materials_version = st.session_state.get('materials_version', 0) + 1
    st.rerun()


def main():
    """Main page function"""
    render_sidebar()

    st.markdown("""
    <div style="background: linear-gradient(135deg, #607D8B, #455A64); color: white; padding: 2rem; border-radius: 12px; margin-bottom: 2rem;">
        <h1 style="margin: 0; font-size: 2.5rem;">📦 材料管理</h1>
        <p style="margin: 0.5rem 0 0 0; font-size: 1.1rem; opacity: 0.9;">
            登録材料（母材）の一覧です。「使用」にチェックした材料から、材質・板厚の合うパネルを板取りします
        </p>
    </div>
    """, unsafe_allow_html=True)

    notice = st.session_state.pop('materials_notice', None)
    if notice:
        st.success(notice)

    db = get_material_database()
    all_materials = db.get_all_materials()

    # Overview
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("登録材料数", len(all_materials))
    with col2:
        st.metric("使用中", sum(1 for material in all_materials if material.enabled))
    with col3:
        st.metric("材質数", len({material.material_type for material in all_materials}))

    # Filters
    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        material_filter = st.multiselect(
            "材質で絞り込み",
            options=sorted({material.material_type for material in all_materials}),
            placeholder="すべての材質"
        )
    with col2:
        thickness_filter = st.multiselect(
            "板厚で絞り込み",
            options=sorted({material.thickness for material in all_materials}),
            format_func=lambda thickness: f"{thickness:g} mm",
            placeholder="すべての板厚"
        )
    with col3:
        st.markdown("<div style='height: 1.8rem'></div>", unsafe_allow_html=True)
        only_enabled = st.checkbox("使用中のみ表示")

    shown = [
        material for material in all_materials
        if (not material_filter or material.material_type in material_filter)
        and (not thickness_filter or material.thickness in thickness_filter)
        and (not only_enabled or material.enabled)
    ]

    st.caption(
        f"{len(shown)} 件を表示中。Excelのように表を直接編集できます。行の追加は表の最下行、削除は行を選んで Delete キーです。"
        "編集後は「変更を保存」を押してください（絞り込みを変えると未保存の編集は破棄されます）。"
    )

    # The editor remembers edits by key, so the key changes with the rows it was given
    filter_signature = hash((tuple(material_filter), tuple(thickness_filter), only_enabled))
    edited = st.data_editor(
        materials_table(shown),
        key=f"materials_editor_{st.session_state.get('materials_version', 0)}_{filter_signature}",
        num_rows="dynamic",
        hide_index=True,
        use_container_width=True,
        height=520,
        column_config={
            'enabled': st.column_config.CheckboxColumn(
                COLUMN_LABELS['enabled'], default=True, help="チェックした材料を板取りの母材候補にします"),
            'material_code': st.column_config.TextColumn(COLUMN_LABELS['material_code'], required=True),
            'material_type': st.column_config.TextColumn(
                COLUMN_LABELS['material_type'], required=True, help="パネルの材質と照合します（例: KW90、SE/E24）"),
            'thickness': st.column_config.NumberColumn(COLUMN_LABELS['thickness'], min_value=0.1, required=True),
            'width': st.column_config.NumberColumn(COLUMN_LABELS['width'], min_value=1, required=True),
            'height': st.column_config.NumberColumn(COLUMN_LABELS['height'], min_value=1, required=True),
            'spec_name': st.column_config.TextColumn(
                COLUMN_LABELS['spec_name'], help="空欄の場合は「材質 板厚X幅X高さ」で自動作成します"),
        }
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if st.button("💾 変更を保存", type="primary", use_container_width=True):
            save_changes(db, edited, shown, all_materials)
    with col2:
        if st.button("✅ 表示中をすべて使用", use_container_width=True, help="表示中の材料をすべて母材候補にします"):
            set_enabled(db, shown, True)
    with col3:
        if st.button("⬜ 表示中をすべて外す", use_container_width=True, help="表示中の材料をすべて母材候補から外します"):
            set_enabled(db, shown, False)
    with col4:
        st.download_button(
            "📁 表示中をCSVで保存",
            data=materials_table(shown).rename(columns=COLUMN_LABELS).to_csv(index=False).encode('utf-8-sig'),
            file_name="materials.csv",
            mime="text/csv",
            use_container_width=True
        )


if __name__ == "__main__":
    main()
