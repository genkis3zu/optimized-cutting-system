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
from utils.session_manager import (
    initialize_session_state,
    add_panel,
    remove_panel,
    get_material_summary,
    get_cached_material_options,
    get_cached_thickness_options,
    get_optimization_constraints,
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

def render_manual_input():
    """Render grid-based manual panel input"""
    st.markdown("### グリッド入力 - 複数パネルをまとめて追加")

    # Initialize grid data in session state
    if 'panel_grid' not in st.session_state:
        # Pre-fill with user's example and some common cases
        st.session_state.panel_grid = [
            {
                'id': 'Panel_968x712',
                'width': 968,
                'height': 712,
                'quantity': 12,
                'material': 'SGCC',
                'thickness': 6.0,
                'priority': 5,
                'rotation': True,
                'pi_code': ''
            },
            {
                'id': 'Panel_750x800',
                'width': 750,
                'height': 800,
                'quantity': 6,
                'material': 'SGCC',
                'thickness': 6.0,
                'priority': 5,
                'rotation': True,
                'pi_code': ''
            },
            {
                'id': 'Panel_500x600',
                'width': 500,
                'height': 600,
                'quantity': 8,
                'material': 'SPCC',
                'thickness': 4.5,
                'priority': 3,
                'rotation': True,
                'pi_code': ''
            }
        ]

    # Control buttons
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        if st.button("➕ 行を追加", help="パネルの行を1行追加します"):
            st.session_state.panel_grid.append({
                'id': f'Panel_{len(st.session_state.panel_grid) + 1}',
                'width': 968,
                'height': 712,
                'quantity': 4,
                'material': 'SGCC',
                'thickness': 6.0,
                'priority': 5,
                'rotation': True,
                'pi_code': ''
            })
            st.rerun()

    with col2:
        if st.button("🗑️ 最終行を削除", help="最後の行を削除します"):
            if len(st.session_state.panel_grid) > 0:
                st.session_state.panel_grid.pop()
                st.rerun()

    with col3:
        if st.button("🔄 グリッドをリセット", help="初期のサンプルに戻します"):
            st.session_state.panel_grid = [
                {
                    'id': 'Panel_968x712',
                    'width': 968,
                    'height': 712,
                    'quantity': 12,
                    'material': 'SGCC',
                    'thickness': 6.0,
                    'priority': 5,
                    'rotation': True,
                    'pi_code': ''
                }
            ]
            st.rerun()

    with col4:
        if st.button("📋 テンプレートを読み込み", help="よく使うパネルのテンプレートを読み込みます"):
            render_template_selector()

    # File input section
    st.markdown("---")
    st.markdown("#### 📁 ファイル入力")
    render_file_input()

    # Grid input interface
    st.markdown("#### 📊 パネル入力グリッド")
    st.markdown("下の表を編集して、複数のパネルをまとめて定義します。")

    # Create editable grid using columns
    if st.session_state.panel_grid:
        # Headers
        header_cols = st.columns([2, 1.2, 1.2, 1, 1.5, 1, 1, 1, 1.5])
        headers = ['パネルID', '幅(mm)', '高さ(mm)', '数量', '材質', '板厚(mm)', '優先度', '回転', 'PIコード']

        for i, header in enumerate(headers):
            header_cols[i].markdown(f"**{header}**")

        # Editable rows
        for idx, panel_data in enumerate(st.session_state.panel_grid):
            cols = st.columns([2, 1.2, 1.2, 1, 1.5, 1, 1, 1, 1.5])

            with cols[0]:
                panel_data['id'] = st.text_input(
                    "パネルID",
                    value=panel_data['id'],
                    key=f"id_{idx}",
                    label_visibility="collapsed"
                )

            with cols[1]:
                panel_data['width'] = st.number_input(
                    "幅",
                    min_value=50,
                    max_value=1500,
                    value=panel_data['width'],
                    key=f"width_{idx}",
                    label_visibility="collapsed"
                )

            with cols[2]:
                panel_data['height'] = st.number_input(
                    "高さ",
                    min_value=50,
                    max_value=3100,
                    value=panel_data['height'],
                    key=f"height_{idx}",
                    label_visibility="collapsed"
                )

            with cols[3]:
                panel_data['quantity'] = st.number_input(
                    "数量",
                    min_value=1,
                    max_value=1000,
                    value=panel_data['quantity'],
                    key=f"qty_{idx}",
                    label_visibility="collapsed"
                )

            with cols[4]:
                material_options = get_cached_material_options()
                try:
                    current_idx = material_options.index(panel_data['material'])
                except ValueError:
                    current_idx = 0

                panel_data['material'] = st.selectbox(
                    "材質",
                    options=material_options,
                    index=current_idx,
                    key=f"material_{idx}",
                    label_visibility="collapsed"
                )

            with cols[5]:
                thickness_options = get_cached_thickness_options()
                try:
                    current_idx = thickness_options.index(panel_data['thickness'])
                except ValueError:
                    current_idx = 5  # Default to 6.0mm

                panel_data['thickness'] = st.selectbox(
                    "板厚",
                    options=thickness_options,
                    index=current_idx,
                    key=f"thickness_{idx}",
                    label_visibility="collapsed"
                )

            with cols[6]:
                panel_data['priority'] = st.slider(
                    "優先度",
                    min_value=1,
                    max_value=10,
                    value=panel_data['priority'],
                    key=f"priority_{idx}",
                    label_visibility="collapsed"
                )

            with cols[7]:
                panel_data['rotation'] = st.checkbox(
                    "回転",
                    value=panel_data['rotation'],
                    key=f"rotation_{idx}",
                    label_visibility="collapsed"
                )

            with cols[8]:
                # Get PI codes list
                pi_codes_options = get_pi_codes_list()
                current_pi_index = 0
                if panel_data['pi_code'] in pi_codes_options:
                    current_pi_index = pi_codes_options.index(panel_data['pi_code'])

                panel_data['pi_code'] = st.selectbox(
                    "PIコード",
                    options=pi_codes_options,
                    index=current_pi_index,
                    key=f"pi_code_{idx}",
                    label_visibility="collapsed",
                    placeholder="未選択",
                    help="寸法展開用PIコード"
                )

    # Summary and action buttons
    st.markdown("---")

    # Summary statistics
    if st.session_state.panel_grid:
        total_panels = len(st.session_state.panel_grid)
        total_quantity = sum(row['quantity'] for row in st.session_state.panel_grid)
        total_area = sum(row['width'] * row['height'] * row['quantity'] for row in st.session_state.panel_grid) / 1_000_000

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("パネル種類数", total_panels)
        with col2:
            st.metric("総枚数", total_quantity)
        with col3:
            st.metric("総面積", f"{total_area:.1f} m²")
        with col4:
            materials = set(row['material'] for row in st.session_state.panel_grid)
            st.metric("材質数", len(materials))

    # Action buttons
    col1, col2, col3 = st.columns([2, 1, 1])

    with col1:
        if st.session_state.panel_grid:
            # Show preview of first few panels
            preview_text = "プレビュー: "
            for i, row in enumerate(st.session_state.panel_grid[:3]):
                preview_text += f"{row['id']}({row['width']}×{row['height']}×{row['quantity']})"
                if i < min(2, len(st.session_state.panel_grid) - 1):
                    preview_text += ", "

            if len(st.session_state.panel_grid) > 3:
                preview_text += f" ... 他 {len(st.session_state.panel_grid) - 3} 件"

            st.info(preview_text)

    with col2:
        if st.button("🚀 全パネルを追加", type="primary", help="グリッドのパネルをすべて登録します"):
            add_panels_from_grid()

    with col3:
        if st.button("💾 テンプレートを保存", help="現在のグリッドをテンプレートとして保存します"):
            save_grid_as_template()

def render_template_selector():
    """Render template selection popup"""
    with st.expander("📋 パネルテンプレート", expanded=True):

        templates = {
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

        selected_template = st.selectbox(
            "テンプレートを選択",
            options=list(templates.keys()),
            help="定義済みのパネルテンプレートを選択します"
        )

        if st.button("📥 テンプレートを読み込み", key="load_template_btn"):
            st.session_state.panel_grid = templates[selected_template].copy()
            st.success(f"✅ テンプレートを読み込みました: {selected_template}")
            st.rerun()

def add_panels_from_grid():
    """Add all panels from grid to main panel list"""
    if not st.session_state.panel_grid:
        st.warning("追加するパネルがグリッドにありません")
        return

    added_count = 0
    error_count = 0

    progress_bar = st.progress(0)
    status_text = st.empty()

    for i, panel_data in enumerate(st.session_state.panel_grid):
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
                pi_code=panel_data['pi_code'] if panel_data['pi_code'] else ""
            )

            if add_panel(new_panel):
                added_count += 1
            else:
                error_count += 1

        except Exception as e:
            error_count += 1
            st.error(f"パネル {panel_data['id']}: {str(e)}")

        # Update progress
        progress_bar.progress((i + 1) / len(st.session_state.panel_grid))
        status_text.text(f"パネルを処理中: {i + 1} / {len(st.session_state.panel_grid)}")

    # Results
    if added_count > 0:
        st.success(f"✅ {added_count} 件のパネルを追加しました")

        # Clear the grid after successful addition
        st.session_state.panel_grid = []

    if error_count > 0:
        st.warning(f"⚠️ {error_count} 件のパネルを追加できませんでした")

    st.rerun()

def render_file_input():
    """Render file input interface for text/CSV files"""
    col1, col2 = st.columns([2, 1])

    with col1:
        uploaded_file = st.file_uploader(
            "テキストファイル/CSVファイルをアップロード",
            type=['txt', 'csv', 'tsv'],
            help="パネルデータを含むテキストファイルまたはCSVファイルを選択してください"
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
            parsed_data = parse_text_file(text_content, file_format)

            if parsed_data:
                st.success(f"✅ {len(parsed_data)}行のデータを解析しました")

                # Show parsed data preview
                if len(parsed_data) > 0:
                    df_preview = pd.DataFrame(parsed_data[:5]).rename(columns=GRID_COLUMN_LABELS)  # Show first 5 rows
                    st.dataframe(df_preview, use_container_width=True)

                    if len(parsed_data) > 5:
                        st.caption(f"... 他 {len(parsed_data) - 5} 行")

                # Load into grid button
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("📥 グリッドに読み込み", key="load_file_to_grid"):
                        load_file_data_to_grid(parsed_data)
                        st.success("✅ データをグリッドに読み込みました")
                        st.rerun()

                with col2:
                    if st.button("🚀 直接最適化実行", key="direct_optimize_file"):
                        execute_direct_optimization(parsed_data)
            else:
                st.error("ファイルの解析に失敗しました")

        except Exception as e:
            st.error(f"ファイル読み込みエラー: {e}")

def parse_text_file(content: str, format_type: str) -> List[Dict[str, Any]]:
    """Parse text file content into panel data"""
    lines = [line.strip() for line in content.split('\n') if line.strip()]

    if not lines:
        return []

    # Determine delimiter
    delimiter = ','
    if format_type == 'TSV (Tab)':
        delimiter = '\t'
    elif format_type == 'Custom Delimiter':
        # Try to auto-detect common delimiters
        sample_line = lines[0] if lines else ""
        if '\t' in sample_line and sample_line.count('\t') >= 3:
            delimiter = '\t'
        elif ';' in sample_line and sample_line.count(';') >= 3:
            delimiter = ';'
        elif '|' in sample_line and sample_line.count('|') >= 3:
            delimiter = '|'
    elif format_type == 'Auto-detect':
        # Auto-detect delimiter
        sample_line = lines[0] if lines else ""
        if '\t' in sample_line and sample_line.count('\t') >= 3:
            delimiter = '\t'
        elif ';' in sample_line and sample_line.count(';') >= 3:
            delimiter = ';'
        elif '|' in sample_line and sample_line.count('|') >= 3:
            delimiter = '|'
        # Default to comma

    parsed_data = []
    header_processed = False

    for line_num, line in enumerate(lines):
        if not line:
            continue

        parts = [part.strip() for part in line.split(delimiter)]

        # Skip header line if it contains text headers
        if not header_processed:
            if any(part.lower() in ['id', 'width', 'height', 'panel', 'quantity', 'material'] for part in parts):
                header_processed = True
                continue
            header_processed = True

        # Need at least 3 parts: width, height, quantity (minimum)
        if len(parts) < 3:
            continue

        try:
            # Parse panel data - flexible column mapping
            panel_data = {
                'id': parts[0] if len(parts) > 0 and not parts[0].replace('.', '').isdigit() else f"Panel_{line_num}",
                'width': 0,
                'height': 0,
                'quantity': 1,
                'material': 'SGCC',
                'thickness': 6.0,
                'priority': 5,
                'rotation': True,
                'pi_code': ''
            }

            # Try to identify numeric columns
            numeric_parts = []
            for part in parts:
                try:
                    numeric_parts.append(float(part))
                except ValueError:
                    numeric_parts.append(None)

            # Map based on number of numeric columns
            valid_numbers = [n for n in numeric_parts if n is not None]

            if len(valid_numbers) >= 2:
                # First two numbers are width and height
                panel_data['width'] = int(valid_numbers[0])
                panel_data['height'] = int(valid_numbers[1])

                if len(valid_numbers) >= 3:
                    panel_data['quantity'] = int(valid_numbers[2])

                if len(valid_numbers) >= 4:
                    panel_data['thickness'] = valid_numbers[3]

            # Try to find material in text parts
            for part in parts:
                if isinstance(part, str) and len(part) > 1 and not part.isdigit():
                    if any(mat in part.upper() for mat in ['SGCC', 'SPCC', 'SS400', 'SUS', 'SECC', 'SE/E']):
                        panel_data['material'] = part
                        break
                    elif part not in [panel_data['id']] and len(part) < 20:  # Likely material
                        panel_data['material'] = part
                        break

            # Try to find PI code (usually numeric code > 8 digits)
            for part in parts:
                if isinstance(part, str) and part.isdigit() and len(part) >= 8:
                    panel_data['pi_code'] = part
                    break

            # Validate minimum requirements
            if panel_data['width'] >= 50 and panel_data['height'] >= 50:
                parsed_data.append(panel_data)

        except (ValueError, IndexError) as e:
            # Skip lines that can't be parsed
            continue

    return parsed_data

def load_file_data_to_grid(parsed_data: List[Dict[str, Any]]):
    """Load parsed file data into the panel grid"""
    st.session_state.panel_grid = parsed_data.copy()

def execute_direct_optimization(parsed_data: List[Dict[str, Any]]):
    """Execute optimization directly from file data"""
    try:
        # Same settings as the Optimization page: the sidebar's kerf and sheet templates
        processor = IntegratedProcessor(
            kerf_width=get_optimization_constraints().kerf_width,
            sheet_templates=st.session_state.sheet_templates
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
                block_order=1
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

def save_grid_as_template():
    """Save current grid as a custom template"""
    if not st.session_state.panel_grid:
        st.warning("保存するパネルがグリッドにありません")
        return

    # This could be enhanced to save to a file or database
    # For now, just show the JSON that could be saved
    import json

    template_data = {
        'name': f'Custom_Template_{len(st.session_state.panel_grid)}_panels',
        'created': str(pd.Timestamp.now()),
        'panels': st.session_state.panel_grid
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