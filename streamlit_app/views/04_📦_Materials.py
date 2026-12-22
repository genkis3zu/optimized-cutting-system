#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Material Manager - 材料管理ページ

Registered stock sheets (登録材料) as an editable table. Panels are cut from
the materials marked 使用 whose 材質 and 板厚 match. A second table maps order
colours (色) to the material they are cut from.
"""

import streamlit as st
import pandas as pd
import sys
from pathlib import Path
from typing import List

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from models.database_models import MaterialData
from processing.input_parser import normalize_key
from utils.material_tables import (
    COLUMN_LABELS, aliases_from_table, is_changed, materials_from_table, materials_table
)
from utils.session_manager import (
    apply_material_aliases_to_panels,
    get_material_database,
    initialize_session_state
)
from components.sidebar import render_sidebar

# Page configuration
st.set_page_config(
    page_title="材料管理 - 鋼板切断最適化システム",
    page_icon="📦",
    layout="wide"
)

# Initialize session
initialize_session_state()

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


def render_materials_tab(db, all_materials: List[MaterialData]) -> None:
    """Registered stock sheets as an editable table"""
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


def render_alias_tab(db, all_materials: List[MaterialData]) -> None:
    """Colour -> material table (色と材質の対応)"""
    st.markdown("#### 🎨 色と材質の対応")
    st.caption(
        "注文の「色」と、板取りする材料の「材質」が違う名前のときに登録します"
        "（例: 色 KWN-20 のパネルは、材質 SE/E8 の材料から取る）。"
        "色の名前が材質と同じ場合（KW-90 と KW90 など）は登録不要です。"
    )

    material_types = sorted({material.material_type for material in all_materials})
    aliases = db.get_material_aliases()

    edited = st.data_editor(
        pd.DataFrame(
            [{'color': color, 'material_type': material_type} for color, material_type in aliases.items()],
            columns=['color', 'material_type']
        ).astype({'color': 'string', 'material_type': 'string'}),
        key=f"aliases_editor_{st.session_state.get('materials_version', 0)}",
        num_rows="dynamic",
        hide_index=True,
        use_container_width=True,
        column_config={
            'color': st.column_config.TextColumn('色', required=True, help="入力ファイルの「色」に書かれる名前（例: KWN-20）"),
            'material_type': st.column_config.SelectboxColumn(
                '材質', options=material_types, required=True, help="この色のパネルを取る材料の材質（登録材料の材質から選択）"),
        }
    )

    if st.button("💾 対応表を保存", type="primary"):
        save_aliases(db, edited, aliases, material_types)

    # Colours of the registered panels that still have no stock to be cut from
    stock_keys = {normalize_key(material.material_type) for material in all_materials if material.enabled}
    unmatched = sorted({
        panel.material for panel in st.session_state.panels
        if normalize_key(panel.material) not in stock_keys
    })
    if unmatched:
        st.info(
            "登録済みパネルのうち、使用中の登録材料に一致しない材質: " + "、".join(unmatched)
            + "。色の名前であれば、上の表に対応を追加してください。"
        )


def save_aliases(db, edited: pd.DataFrame, current: dict, material_types: List[str]) -> None:
    """Validate and store the colour -> material table"""
    aliases, errors = aliases_from_table(edited, material_types)

    if errors:
        st.error("保存できませんでした。次の行を修正してください。")
        for error in errors[:15]:
            st.text(f"  • {error}")
        return

    if aliases == current:
        st.info("変更はありません")
        return

    db.save_material_aliases(aliases)
    # Registered panels that name one of these colours now take the mapped material
    apply_material_aliases_to_panels()
    st.session_state.materials_notice = f"✅ 対応表を保存しました（{len(aliases)} 件）"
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

    tab1, tab2 = st.tabs(["📦 登録材料", "🎨 色と材質の対応"])

    with tab1:
        render_materials_tab(db, all_materials)

    with tab2:
        render_alias_tab(db, all_materials)


if __name__ == "__main__":
    main()
