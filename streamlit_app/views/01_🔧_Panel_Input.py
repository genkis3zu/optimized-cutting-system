#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Panel Input Page - Steel Cutting Optimizer
パネル入力ページ - 鋼板切断最適化システム
"""

import streamlit as st
import pandas as pd
import sys
from pathlib import Path
from typing import List, Dict, Any
import io

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from models.core_models import Panel
from models.database_models import MaterialDatabase
from processing.integrated_processor import IntegratedProcessor, DimensionInput
from processing.input_parser import ParseResult, normalize_key, parse_panel_text
from utils.session_manager import (
    initialize_session_state,
    add_panel,
    remove_panel,
    get_material_summary,
    get_cached_material_options,
    get_cached_thickness_options,
    get_optimization_constraints,
    get_stock_sheets,
    save_optimization_results
)
from components.sidebar import render_sidebar

# Display labels for the delimiter options (the option values are compared in parse_text_file)
FILE_FORMAT_LABELS = {
    'Auto-detect': '自動判別',
    'CSV': 'CSV',
    'TSV (Tab)': 'TSV（タブ区切り）',
    'Custom Delimiter': 'その他の区切り文字'
}

# Display labels for the panel_grid row keys
GRID_COLUMN_LABELS = {
    'id': 'パネルID',
    'width': '幅(mm)',
    'height': '高さ(mm)',
    'quantity': '数量',
    'material': '材質',
    'color': '色',
    'thickness': '板厚(mm)',
    'priority': '優先度',
    'rotation': '回転',
    'pi_code': 'PIコード'
}

# Page configuration
st.set_page_config(
    page_title="パネル入力 - 鋼板切断最適化システム",
    page_icon="🔧",
    layout="wide"
)

# Initialize session
initialize_session_state()

@st.cache_resource
def get_database():
    """Get database instance with caching"""
    try:
        return MaterialDatabase()
    except Exception as e:
        st.error(f"データベース初期化エラー: {e}")
        return None

def get_pi_codes_list():
    """Get PI codes list for selection"""
    db = get_database()
    if db:
        try:
            pi_codes = db.get_pi_codes_list()
            return [""] + pi_codes  # Add empty option first
        except Exception:
            return [""]
    return [""]

def render_pi_code_selector(key_prefix: str, current_value: str = ""):
    """Render PI code selector with search"""
    pi_codes = get_pi_codes_list()

    # Find current index
    try:
        current_index = pi_codes.index(current_value) if current_value in pi_codes else 0
    except ValueError:
        current_index = 0

    selected_pi = st.selectbox(
        "PIコード",
        options=pi_codes,
        index=current_index,
        key=f"{key_prefix}_pi_code",
        placeholder="未選択",
        help="PIコードを選択してください（空白で寸法展開なし）"
    )

    # Show expansion info if PI code is selected
    if selected_pi and selected_pi != "":
        db = get_database()
        if db:
            pi_data = db.get_pi_code(selected_pi)
            if pi_data:
                st.caption(f"展開: W+{pi_data.width_expansion:.0f}mm, H+{pi_data.height_expansion:.0f}mm")

    return selected_pi

def main():
    """Main panel input page"""
    
    # Render sidebar
    render_sidebar()
    
    # Custom CSS for Material Design styling
    st.markdown("""
    <style>
    .panel-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        border-left: 4px solid #2196F3;
    }
    
    .input-section {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    
    .success-panel { border-left-color: #4CAF50; }
    .warning-panel { border-left-color: #FF9800; }
    .error-panel { border-left-color: #F44336; }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown("""
    <div style="background: linear-gradient(135deg, #2196F3, #1976D2); color: white; padding: 2rem; border-radius: 12px; margin-bottom: 2rem;">
        <h1 style="margin: 0; font-size: 2.5rem;">🔧 パネル入力</h1>
        <p style="margin: 0.5rem 0 0 0; font-size: 1.1rem; opacity: 0.9;">
            パネルを手入力、またはCSV/Excelファイルから取り込みます
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Input method selection
    tab1, tab2, tab3 = st.tabs(["➕ 手入力", "📁 ファイル取り込み", "📋 登録済みパネル"])
    
    with tab1:
        render_manual_input()
    
    with tab2:
        render_file_import()
    
    with tab3:
        render_current_panels()

DEFAULT_GRID = [
    {'id': 'Panel_968x712', 'width': 968, 'height': 712, 'quantity': 12, 'material': 'SGCC',
     'thickness': 6.0, 'priority': 5, 'rotation': True, 'pi_code': ''},
    {'id': 'Panel_750x800', 'width': 750, 'height': 800, 'quantity': 6, 'material': 'SGCC',
     'thickness': 6.0, 'priority': 5, 'rotation': True, 'pi_code': ''},
    {'id': 'Panel_500x600', 'width': 500, 'height': 600, 'quantity': 8, 'material': 'SPCC',
     'thickness': 4.5, 'priority': 3, 'rotation': True, 'pi_code': ''},
]

GRID_TEMPLATES = {
    "968×712 サンプルケース": [
        {'id': 'Panel_968x712', 'width': 968, 'height': 712, 'quantity': 12, 'material': 'SGCC', 'thickness': 6.0, 'priority': 5, 'rotation': True, 'pi_code': ''}
    ],
    "サイズ混在バッチ": [
        {'id': 'Large_Panel', 'width': 1200, 'height': 800, 'quantity': 4, 'material': 'SGCC', 'thickness': 6.0, 'priority': 8, 'rotation': True, 'pi_code': ''},
        {'id': 'Medium_Panel', 'width': 800, 'height': 600, 'quantity': 8, 'material': 'SGCC', 'thickness': 6.0, 'priority': 5, 'rotation': True, 'pi_code': ''},
        {'id': 'Small_Panel', 'width': 400, 'height': 300, 'quantity': 16, 'material': 'SGCC', 'thickness': 6.0, 'priority': 3, 'rotation': True, 'pi_code': ''}
    ],
    "複数材質": [
        {'id': 'SGCC_Panel', 'width': 750, 'height': 750, 'quantity': 6, 'material': 'SGCC', 'thickness': 6.0, 'priority': 5, 'rotation': True, 'pi_code': ''},
        {'id': 'SPCC_Panel', 'width': 600, 'height': 900, 'quantity': 4, 'material': 'SPCC', 'thickness': 4.5, 'priority': 7, 'rotation': True, 'pi_code': ''},
        {'id': 'SS400_Panel', 'width': 500, 'height': 1000, 'quantity': 8, 'material': 'SS400', 'thickness': 8.0, 'priority': 6, 'rotation': True, 'pi_code': ''}
    ]
}

GRID_KEYS = list(GRID_COLUMN_LABELS.keys())

def set_panel_grid(rows: List[Dict[str, Any]]):
    """
    Replace the rows shown in the grid.

    The table widget keeps its own record of the user's edits, keyed by the
    version number, so a new version is needed whenever the rows are replaced.
    """
    st.session_state.panel_grid = [dict(row) for row in rows]
    st.session_state.panel_grid_version = st.session_state.get('panel_grid_version', 0) + 1

def grid_rows_from_table(table: pd.DataFrame) -> List[Dict[str, Any]]:
    """Rows of the edited table as grid dicts; rows without a size (e.g. a blank new row) are dropped"""
    rows = []
    for index, record in enumerate(table.to_dict('records')):
        if pd.isna(record.get('width')) or pd.isna(record.get('height')):
            continue

        def text(key: str) -> str:
            value = record.get(key)
            return '' if value is None or pd.isna(value) else str(value).strip()

        def number(key: str, default):
            value = record.get(key)
            return default if value is None or pd.isna(value) else value

        width, height = float(record['width']), float(record['height'])
        rows.append({
            'id': text('id') or f'Panel_{index + 1}',
            'width': int(width) if width.is_integer() else width,
            'height': int(height) if height.is_integer() else height,
            'quantity': int(number('quantity', 1)),
            'material': text('material') or 'SGCC',
            'color': text('color'),
            'thickness': float(number('thickness', 6.0)),
            'priority': int(number('priority', 5)),
            'rotation': bool(number('rotation', True)),
            'pi_code': text('pi_code'),
        })
    return rows

def render_panel_grid() -> List[Dict[str, Any]]:
    """Render the spreadsheet-style panel table and return its current rows"""
    table = pd.DataFrame(st.session_state.panel_grid, columns=GRID_KEYS).astype({
        'id': 'string', 'width': 'float', 'height': 'float', 'quantity': 'Int64',
        'material': 'string', 'color': 'string', 'thickness': 'float', 'priority': 'Int64',
        'rotation': 'boolean', 'pi_code': 'string'
    })

    edited = st.data_editor(
        table,
        key=f"panel_grid_editor_{st.session_state.panel_grid_version}",
        num_rows="dynamic",
        hide_index=True,
        use_container_width=True,
        column_config={
            'id': st.column_config.TextColumn(GRID_COLUMN_LABELS['id'], required=True),
            'width': st.column_config.NumberColumn(GRID_COLUMN_LABELS['width'], min_value=50, max_value=3100, required=True),
            'height': st.column_config.NumberColumn(GRID_COLUMN_LABELS['height'], min_value=50, max_value=3100, required=True),
            'quantity': st.column_config.NumberColumn(GRID_COLUMN_LABELS['quantity'], min_value=1, step=1, default=1),
            'material': st.column_config.TextColumn(
                GRID_COLUMN_LABELS['material'], default='SGCC',
                help="材料表の材質名（例: SGCC、KW90、SE/E24）。色を入れると、色と材質の対応表で材質に置き換えます"),
            'color': st.column_config.TextColumn(
                GRID_COLUMN_LABELS['color'], default='',
                help="注文の色（例: KWN-20）。記録用で、板取りは材質で行います"),
            'thickness': st.column_config.NumberColumn(GRID_COLUMN_LABELS['thickness'], min_value=0.1, default=6.0),
            'priority': st.column_config.NumberColumn(GRID_COLUMN_LABELS['priority'], min_value=1, max_value=10, step=1, default=5),
            'rotation': st.column_config.CheckboxColumn(GRID_COLUMN_LABELS['rotation'], default=True),
            'pi_code': st.column_config.TextColumn(
                GRID_COLUMN_LABELS['pi_code'], default='',
                help="寸法展開用のPIコード（空欄は展開なし）"),
        }
    )
    return grid_rows_from_table(edited)

def render_manual_input():
    """Render grid-based manual panel input"""
    st.markdown("### グリッド入力 - 複数パネルをまとめて追加")

    # Initialize grid data in session state
    if 'panel_grid' not in st.session_state:
        st.session_state.panel_grid = [dict(row) for row in DEFAULT_GRID]
    if 'panel_grid_version' not in st.session_state:
        st.session_state.panel_grid_version = 0

    # Result of the previous action (shown after the rerun that refreshed the grid)
    notice = st.session_state.pop('grid_notice', None)
    if notice:
        st.success(notice)

    # File input section
    st.markdown("#### 📁 ファイル入力")
    render_file_input()

    # Grid input interface
    st.markdown("---")
    st.markdown("#### 📊 パネル入力グリッド")
    st.markdown("Excelのように表を直接編集できます。行の追加は表の最下行、削除は行を選んで Delete キーです。")

    rows = render_panel_grid()

    # Control buttons
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("➕ 行を追加", help="パネルの行を1行追加します"):
            set_panel_grid(rows + [{
                'id': f'Panel_{len(rows) + 1}', 'width': 968, 'height': 712, 'quantity': 4,
                'material': 'SGCC', 'thickness': 6.0, 'priority': 5, 'rotation': True, 'pi_code': ''
            }])
            st.rerun()

    with col2:
        if st.button("🗑️ 最終行を削除", help="最後の行を削除します"):
            if rows:
                set_panel_grid(rows[:-1])
                st.rerun()

    with col3:
        if st.button("🔄 グリッドをリセット", help="初期のサンプルに戻します"):
            set_panel_grid(DEFAULT_GRID)
            st.rerun()

    render_template_selector()

    # Summary and action buttons
    st.markdown("---")

    # Summary statistics
    if rows:
        total_quantity = sum(row['quantity'] for row in rows)
        total_area = sum(row['width'] * row['height'] * row['quantity'] for row in rows) / 1_000_000

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("パネル種類数", len(rows))
        with col2:
            st.metric("総枚数", total_quantity)
        with col3:
            st.metric("総面積", f"{total_area:.1f} m²")
        with col4:
            st.metric("材質数", len(set(row['material'] for row in rows)))

        unknown_pi_codes = sorted({row['pi_code'] for row in rows if row['pi_code']} - set(get_pi_codes_list()))
        if unknown_pi_codes:
            st.warning(
                f"⚠️ 未登録のPIコードが {len(unknown_pi_codes)} 種類あります（{', '.join(unknown_pi_codes[:8])}"
                f"{' …' if len(unknown_pi_codes) > 8 else ''}）。該当パネルは完成寸法のまま計算します"
            )

    # Action buttons
    col1, col2 = st.columns(2)

    with col1:
        if st.button("🚀 全パネルを追加", type="primary", help="グリッドのパネルをすべて登録します"):
            add_panels_from_grid(rows)

    with col2:
        if st.button("💾 テンプレートを保存", help="現在のグリッドをテンプレートとして保存します"):
            save_grid_as_template(rows)

def render_template_selector():
    """Render template selection"""
    with st.expander("📋 パネルテンプレート", expanded=False):
        selected_template = st.selectbox(
            "テンプレートを選択",
            options=list(GRID_TEMPLATES.keys()),
            help="定義済みのパネルテンプレートを選択します"
        )

        if st.button("📥 テンプレートを読み込み", key="load_template_btn"):
            set_panel_grid(GRID_TEMPLATES[selected_template])
            st.rerun()

def add_panels_from_grid(rows: List[Dict[str, Any]]):
    """Add all panels from grid to main panel list"""
    if not rows:
        st.warning("追加するパネルがグリッドにありません")
        return

    added_count = 0
    failed_rows = []

    for panel_data in rows:
        try:
            new_panel = Panel(
                id=panel_data['id'],
                width=panel_data['width'],
                height=panel_data['height'],
                quantity=panel_data['quantity'],
                material=panel_data['material'],
                thickness=panel_data['thickness'],
                priority=panel_data['priority'],
                allow_rotation=panel_data['rotation'],
                pi_code=panel_data['pi_code'] if panel_data['pi_code'] else "",
                color=panel_data.get('color', '')
            )

            if add_panel(new_panel):
                added_count += 1
            else:
                failed_rows.append(panel_data)

        except Exception as e:
            failed_rows.append(panel_data)
            st.error(f"パネル {panel_data['id']}: {str(e)}")

    if failed_rows:
        # Keep the rows that could not be registered in the grid so they can be corrected
        st.warning(f"⚠️ {len(failed_rows)} 件のパネルを登録できませんでした（グリッドに残しています）")
        st.session_state.grid_notice = f"✅ {added_count} 件のパネルを登録しました" if added_count else None
        set_panel_grid(failed_rows)
        return

    st.session_state.grid_notice = f"✅ {added_count} 件のパネルを登録しました"
    set_panel_grid([])
    st.rerun()

def render_file_input():
    """Render file input interface for text/CSV files"""
    col1, col2 = st.columns([2, 1])

    with col1:
        uploaded_file = st.file_uploader(
            "テキストファイル/CSVファイルをアップロード",
            type=['txt', 'csv', 'tsv'],
            help="見出し行のあるファイルは列名で読み取ります（製造番号・PI・W・H・数量・色・板厚 など）"
        )

    with col2:
        file_format = st.selectbox(
            "ファイル形式",
            options=['Auto-detect', 'CSV', 'TSV (Tab)', 'Custom Delimiter'],
            format_func=lambda option: FILE_FORMAT_LABELS.get(option, option),
            help="ファイルの区切り文字形式を選択"
        )

    if uploaded_file is not None:
        try:
            # Read file content
            content = uploaded_file.read()

            # Try to decode with different encodings
            text_content = None
            for encoding in ['utf-8', 'shift-jis', 'cp932', 'utf-8-sig']:
                try:
                    text_content = content.decode(encoding)
                    break
                except UnicodeDecodeError:
                    continue

            if text_content is None:
                st.error("ファイルの文字エンコードを認識できませんでした")
                return

            # Show file preview
            with st.expander("📋 ファイルプレビュー", expanded=False):
                lines = text_content.split('\n')[:10]  # Show first 10 lines
                st.text('\n'.join(lines))
                if len(text_content.split('\n')) > 10:
                    st.caption(f"... 他 {len(text_content.split('\n')) - 10} 行")

            # Parse based on format
            parsed = parse_text_file(text_content, file_format)
            parsed_data = parsed.rows

            if parsed.skipped:
                with st.expander(f"⚠️ 読み取れなかった行: {len(parsed.skipped)} 行", expanded=False):
                    for skipped in parsed.skipped[:20]:
                        st.text(f"{skipped.line_number}行目: {skipped.reason} — {skipped.text[:60]}")
                    if len(parsed.skipped) > 20:
                        st.caption(f"... 他 {len(parsed.skipped) - 20} 行")

            if parsed_data:
                st.success(f"✅ {len(parsed_data)}行のデータを解析しました")
                if parsed.has_header:
                    used_columns = "、".join(
                        f"{GRID_COLUMN_LABELS.get(name, 'NC番号')} ← {header}"
                        for name, header in parsed.columns.items()
                    )
                    st.caption(f"列の対応: {used_columns}")
                else:
                    st.caption("見出し行がないため、数値の並び順（幅・高さ・数量・板厚）で読み取りました")

                mapped_colors = sorted({row['color'] for row in parsed_data if row['color'] and row['color'] != row['material']
                                        and normalize_key(row['color']) != normalize_key(row['material'])})
                if mapped_colors:
                    st.caption(f"色と材質の対応表で材質を設定した色: {'、'.join(mapped_colors)}")

                # Show parsed data preview
                df_preview = pd.DataFrame(parsed_data[:5]).rename(columns=GRID_COLUMN_LABELS)  # Show first 5 rows
                st.dataframe(df_preview, use_container_width=True, hide_index=True)

                if len(parsed_data) > 5:
                    st.caption(f"... 他 {len(parsed_data) - 5} 行")

                # Load into grid button
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("📥 グリッドに読み込み", key="load_file_to_grid"):
                        set_panel_grid(parsed_data)
                        st.session_state.grid_notice = f"✅ {len(parsed_data)} 行をグリッドに読み込みました"
                        st.rerun()

                with col2:
                    if st.button("🚀 直接最適化実行", key="direct_optimize_file"):
                        execute_direct_optimization(parsed_data)
            else:
                st.error("ファイルからパネルを読み取れませんでした")

        except Exception as e:
            st.error(f"ファイル読み込みエラー: {e}")

def parse_text_file(content: str, format_type: str) -> ParseResult:
    """Parse text file content into panel rows, spelling materials as the material table does"""
    db = get_database()
    known_materials = db.get_material_types() if db else []
    material_aliases = db.get_material_aliases() if db else {}
    return parse_panel_text(content, format_type, known_materials, material_aliases)

def execute_direct_optimization(parsed_data: List[Dict[str, Any]]):
    """Execute optimization directly from file data"""
    try:
        # Same settings as the Optimization page: kerf, sheet templates, registered materials, algorithm
        settings = st.session_state.optimization_settings
        processor = IntegratedProcessor(
            kerf_width=get_optimization_constraints().kerf_width,
            sheet_templates=st.session_state.sheet_templates,
            stock_sheets=get_stock_sheets(),
            algorithm=settings['algorithm'],
            sheet_selection=settings['sheet_selection'],
            reuse_offcuts=settings['reuse_offcuts']
        )

        # Convert to DimensionInput format
        input_data = []
        for i, panel_data in enumerate(parsed_data):
            input_item = DimensionInput(
                panel_id=panel_data.get('id', f'panel_{i+1}'),
                pi_code=panel_data.get('pi_code', ''),
                finished_width=float(panel_data['width']),
                finished_height=float(panel_data['height']),
                quantity=int(panel_data.get('quantity', 1)),
                material_type=panel_data.get('material', 'SGCC'),
                thickness=float(panel_data.get('thickness', 6.0)),
                priority=int(panel_data.get('priority', 5)),
                block_order=1,
                color=panel_data.get('color', '')
            )
            input_data.append(input_item)

        # Execute processing
        with st.spinner("最適化処理を実行中..."):
            result = processor.process_complete_workflow(input_data)

        # Rows that could not be turned into panels
        rejected = processor.dimension_processor.rejected_inputs
        if rejected:
            st.warning(f"⚠️ {len(rejected)}行を取り込めませんでした")
            for item in rejected[:10]:
                st.text(f"  • {item.input_data.panel_id}: {item.reason}")
            if len(rejected) > 10:
                st.caption(f"... ほか {len(rejected) - 10} 行")

        if not result.individual_optimization_result.processing_results:
            st.error("有効なパネルがないため、最適化を実行できませんでした")
            return

        # Show results
        report = processor.get_processing_report(result)

        st.success("✅ 最適化処理が完了しました")

        # Display summary
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("総合効率", report['summary']['overall_efficiency'])
        with col2:
            st.metric("使用シート数", report['summary']['total_sheets_used'])
        with col3:
            st.metric("処理時間", report['summary']['processing_time'])
        with col4:
            if report['summary']['waste_reduction'] != "N/A":
                st.metric("歩留まり向上", report['summary']['waste_reduction'])

        # Store results where the Results page reads them
        save_optimization_results(result.individual_optimization_result)
        st.session_state['optimization_report'] = report

        st.info("📊 詳細な結果は「結果」ページでご確認いただけます")

    except Exception as e:
        st.error(f"最適化処理エラー: {e}")

def save_grid_as_template(rows: List[Dict[str, Any]]):
    """Save current grid as a custom template"""
    if not rows:
        st.warning("保存するパネルがグリッドにありません")
        return

    # This could be enhanced to save to a file or database
    # For now, just show the JSON that could be saved
    import json

    template_data = {
        'name': f'Custom_Template_{len(rows)}_panels',
        'created': str(pd.Timestamp.now()),
        'panels': rows
    }

    st.download_button(
        label="💾 テンプレートJSONをダウンロード",
        data=json.dumps(template_data, indent=2, ensure_ascii=False),
        file_name=f"panel_template_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.json",
        mime="application/json"
    )

def render_file_import():
    """Render file import interface"""
    st.markdown("### ファイルから取り込み")
    
    # File upload
    uploaded_file = st.file_uploader(
        "CSVまたはExcelファイルを選択",
        type=['csv', 'xlsx', 'xls'],
        help="CSVまたはExcel形式のパネルデータをアップロードします"
    )
    
    if uploaded_file:
        try:
            # Read file
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
            
            st.success(f"✅ {uploaded_file.name} から {len(df)} 行を読み込みました")
            
            # Show preview
            st.markdown("#### データプレビュー")
            st.dataframe(df.head(), use_container_width=True)
            
            # Column mapping
            st.markdown("#### 列の対応付け")
            col1, col2, col3 = st.columns(3)
            
            available_columns = df.columns.tolist()
            
            with col1:
                id_col = st.selectbox("パネルIDの列", options=available_columns, index=0)
                width_col = st.selectbox("幅の列", options=available_columns, index=1 if len(available_columns) > 1 else 0)
                height_col = st.selectbox("高さの列", options=available_columns, index=2 if len(available_columns) > 2 else 0)
            
            with col2:
                quantity_col = st.selectbox("数量の列", options=available_columns, index=3 if len(available_columns) > 3 else 0)
                material_col = st.selectbox("材質の列", options=available_columns, index=4 if len(available_columns) > 4 else 0)
                thickness_col = st.selectbox("板厚の列", options=available_columns, index=5 if len(available_columns) > 5 else 0)
            
            with col3:
                default_material = st.selectbox("既定の材質", options=get_cached_material_options(), index=0)
                default_thickness = st.selectbox("既定の板厚", options=get_cached_thickness_options(), index=5)
                allow_rotation_default = st.checkbox("既定で回転を許可", value=True)
            
            # Import button
            if st.button("📥 パネルを取り込み", type="primary"):
                imported_count = 0
                error_count = 0
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for index, row in df.iterrows():
                    try:
                        # Extract values with defaults
                        panel_data = {
                            'id': str(row[id_col]) if id_col in row and pd.notna(row[id_col]) else f"Imported_{index+1}",
                            'width': float(row[width_col]) if width_col in row and pd.notna(row[width_col]) else 0,
                            'height': float(row[height_col]) if height_col in row and pd.notna(row[height_col]) else 0,
                            'quantity': int(row[quantity_col]) if quantity_col in row and pd.notna(row[quantity_col]) else 1,
                            'material': str(row[material_col]) if material_col in row and pd.notna(row[material_col]) else default_material,
                            'thickness': float(row[thickness_col]) if thickness_col in row and pd.notna(row[thickness_col]) else default_thickness,
                            'allow_rotation': allow_rotation_default
                        }
                        
                        # Create and add panel
                        new_panel = Panel(**panel_data)
                        if add_panel(new_panel):
                            imported_count += 1
                        else:
                            error_count += 1
                    
                    except Exception as e:
                        error_count += 1
                        st.error(f"{index+1} 行目: {str(e)}")
                    
                    # Update progress
                    progress_bar.progress((index + 1) / len(df))
                    status_text.text(f"行を処理中: {index + 1} / {len(df)}")
                
                # Results
                if imported_count > 0:
                    st.success(f"✅ {imported_count} 件のパネルを取り込みました")
                
                if error_count > 0:
                    st.warning(f"⚠️ {error_count} 件のパネルを取り込めませんでした")
                
                st.rerun()
                
        except Exception as e:
            st.error(f"ファイルの読み込みに失敗しました: {str(e)}")
    
    # Template download
    st.markdown("#### テンプレートファイル")
    col1, col2 = st.columns(2)
    
    with col1:
        # CSV template
        csv_template = pd.DataFrame({
            'id': ['Panel_1', 'Panel_2', 'Panel_3'],
            'width': [968, 750, 500],
            'height': [712, 800, 600],
            'quantity': [4, 6, 8],
            'material': ['SGCC', 'SGCC', 'SPCC'],
            'thickness': [6.0, 6.0, 4.5]
        })
        
        csv_buffer = io.StringIO()
        csv_template.to_csv(csv_buffer, index=False)
        
        st.download_button(
            "📁 CSVテンプレートをダウンロード",
            data=csv_buffer.getvalue(),
            file_name="panel_template.csv",
            mime="text/csv"
        )
    
    with col2:
        # Excel template
        excel_buffer = io.BytesIO()
        csv_template.to_excel(excel_buffer, index=False)
        
        st.download_button(
            "📊 Excelテンプレートをダウンロード", 
            data=excel_buffer.getvalue(),
            file_name="panel_template.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

def render_current_panels():
    """Render current panels management"""
    st.markdown("### 登録済みパネル")
    
    if not st.session_state.panels:
        st.info("パネルはまだ登録されていません。「手入力」または「ファイル取り込み」タブから追加してください。")
        return
    
    # Summary statistics
    summary = get_material_summary()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("パネル種類数", len(st.session_state.panels))
    
    with col2:
        total_quantity = sum(p.quantity for p in st.session_state.panels)
        st.metric("総枚数", total_quantity)
    
    with col3:
        st.metric("材質数", len(summary))
    
    with col4:
        total_area = sum(p.cutting_area * p.quantity for p in st.session_state.panels) / 1_000_000
        st.metric("総面積", f"{total_area:.1f} m²")
    
    # Material breakdown
    st.markdown("#### 材質別")
    
    for material, data in summary.items():
        with st.expander(f"📐 {material} - {data['panel_count']}種類、{data['total_quantity']}枚"):
            material_panels = [p for p in st.session_state.panels if p.material == material]
            
            # Create DataFrame for display
            panel_data = []
            for panel in material_panels:
                panel_data.append({
                    'パネルID': panel.id,
                    'サイズ (mm)': f"{panel.width}×{panel.height}",
                    '数量': panel.quantity,
                    '面積 (m²)': f"{panel.cutting_area * panel.quantity / 1_000_000:.2f}",
                    '板厚': f"{panel.thickness}mm",
                    '優先度': panel.priority,
                    '回転': "可" if panel.allow_rotation else "不可"
                })
            
            df = pd.DataFrame(panel_data)
            st.dataframe(df, use_container_width=True)
            
            # Actions
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button(f"🗑️ {material} のパネルを削除", key=f"clear_{material}"):
                    # Remove all panels of this material
                    st.session_state.panels = [p for p in st.session_state.panels if p.material != material]
                    st.success(f"{material} のパネルをすべて削除しました")
                    st.rerun()
            
            with col2:
                # Export material panels
                csv_data = df.to_csv(index=False).encode('utf-8-sig')  # BOM so Excel reads the Japanese headers
                st.download_button(
                    f"📁 {material} をエクスポート",
                    data=csv_data,
                    file_name=f"{material}_panels.csv",
                    mime="text/csv",
                    key=f"export_{material}"
                )

if __name__ == "__main__":
    main()