#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Optimization Execution Page - Steel Cutting Optimizer
最適化実行ページ - 鋼板切断最適化システム
"""

import streamlit as st
import time
import sys
from pathlib import Path
from typing import Dict, List, Any, Tuple
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from models.core_models import Panel, SteelSheet
from models.batch_models import BatchOptimizationResult, ProcessingResult
from processing.phase1_individual import IndividualMaterialProcessor, matching_stock_sheets
from core.batch_optimizer import (
    ALGORITHM_AUTO, ALGORITHM_GRID, ALGORITHM_SHELF,
    SHEET_SELECTION_YIELD, SHEET_SELECTION_FEWEST,
)
from utils.session_manager import (
    initialize_session_state,
    apply_material_aliases_to_panels,
    get_material_database,
    get_optimization_constraints,
    get_stock_sheets,
    save_optimization_results,
    stock_sheet_from_material
)
from components.sidebar import render_sidebar

# Display text for the optimizer's options
ALGORITHM_LABELS = {
    ALGORITHM_AUTO: '自動（両方を計算して良い方を採用）',
    ALGORITHM_GRID: 'サイズ別グリッド',
    ALGORITHM_SHELF: '棚方式（サイズ混在）',
}
ALGORITHM_DESCRIPTIONS = {
    ALGORITHM_AUTO: 'サイズ別グリッドと棚方式の両方を計算し、未配置が少ない → 歩留まりが高い → 枚数が少ない方を採用します。',
    ALGORITHM_GRID: '同じサイズのパネルをまとめ、シートにグリッド状に並べます。「残材を使う」がオンなら、余りに他のサイズを入れます。切断が単純で、同一サイズが多いときに向きます。',
    ALGORITHM_SHELF: '大きいパネルから順に行（棚）へ詰めます。1シートにサイズを混在させるので、端数や小物が多いときに向きます。',
}
SHEET_SELECTION_LABELS = {
    SHEET_SELECTION_YIELD: '歩留まり優先',
    SHEET_SELECTION_FEWEST: '枚数優先',
}
SHEET_SELECTION_DESCRIPTIONS = {
    SHEET_SELECTION_YIELD: 'シートごとに、端材が最も少なくなる母材を選びます。短い母材を多く使うことがあります。',
    SHEET_SELECTION_FEWEST: 'シートごとに、最も多くのパネルが取れる母材を選びます。使用枚数（切断回数）を抑えます。',
}

# Page configuration
st.set_page_config(
    page_title="最適化 - 鋼板切断最適化システム",
    page_icon="🎯",
    layout="wide"
)

# Initialize session
initialize_session_state()

def main():
    """Main optimization page"""
    
    # Render sidebar
    render_sidebar()
    
    # Custom CSS
    st.markdown("""
    <style>
    .optimization-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        border-left: 4px solid #FF9800;
    }
    
    .batch-preview {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
        border: 1px solid #e0e0e0;
    }
    
    .status-running { border-left-color: #FF9800; }
    .status-success { border-left-color: #4CAF50; }
    .status-error { border-left-color: #F44336; }
    
    .metric-large {
        font-size: 2rem;
        font-weight: bold;
        color: #2196F3;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown("""
    <div style="background: linear-gradient(135deg, #FF9800, #F57C00); color: white; padding: 2rem; border-radius: 12px; margin-bottom: 2rem;">
        <h1 style="margin: 0; font-size: 2.5rem;">🎯 最適化</h1>
        <p style="margin: 0.5rem 0 0 0; font-size: 1.1rem; opacity: 0.9;">
            材質ごとに方式を自動選択して最適化を実行します
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Check if we have panels
    if not st.session_state.panels:
        st.warning("⚠️ パネルがありません。先に「パネル入力」ページでパネルを追加してください。")
        if st.button("➡️ パネル入力へ"):
            st.switch_page("views/01_🔧_Panel_Input.py")
        return
    
    # The colour -> material table may have been edited since the panels were registered
    apply_material_aliases_to_panels()

    # Main content tabs
    tab1, tab2, tab3 = st.tabs(["📦 材料の選定", "🚀 最適化実行", "📈 リアルタイムモニター"])
    
    with tab1:
        render_material_selection()
    
    with tab2:
        render_optimization_execution()
    
    with tab3:
        render_monitoring()

def panel_groups() -> Dict[Tuple[str, float], List[Panel]]:
    """Registered panels grouped the way the optimizer batches them (材質 × 板厚)"""
    groups: Dict[Tuple[str, float], List[Panel]] = {}
    for panel in st.session_state.panels:
        groups.setdefault((panel.material, panel.thickness), []).append(panel)
    return groups

def render_material_selection():
    """Choose which registered materials each material batch is cut from"""
    st.markdown("### 📦 材料の選定")

    settings = st.session_state.optimization_settings

    settings['use_registered_stock'] = st.toggle(
        "登録材料（材料管理の表）から板取りする",
        value=settings['use_registered_stock'],
        help="オフにすると、すべての材質をサイドバーのシートテンプレート（固定サイズ）で計算します"
    )

    if not settings['use_registered_stock']:
        st.info("登録材料は使わず、サイドバーのシートテンプレート（既定 1500×3100mm）で計算します。")
        return

    st.caption(
        "材質・板厚が一致する登録材料が母材の候補になります。使わない材料は「使用」のチェックを外してください。"
        "候補の追加・変更は「材料管理」ページで行います。"
    )

    enabled_materials = get_material_database().get_enabled_materials()
    by_code = {material.material_code: material for material in enabled_materials}
    enabled_sheets = [stock_sheet_from_material(material) for material in enabled_materials]
    excluded = set(settings['excluded_stock_codes'])

    for (material, thickness), panels in panel_groups().items():
        candidates = [
            by_code[sheet.material_code]
            for sheet in matching_stock_sheets(enabled_sheets, material, thickness)
        ]
        total_quantity = sum(panel.quantity for panel in panels)
        title = f"{material} {thickness:g}mm — パネル {len(panels)} 種類・{total_quantity} 枚 / 候補 {len(candidates)} 件"

        with st.expander(title, expanded=True):
            if not candidates:
                template = get_sheet_template(material, thickness)
                st.warning(
                    f"⚠️ {material} {thickness:g}mm に一致する登録材料がありません。"
                    f"シートテンプレート（{template.width:g}×{template.height:g}mm）で計算します。"
                    "登録材料を使う場合は、材料管理の「色と材質の対応」に登録するか、材料を追加してください。"
                )
                continue

            codes = [candidate.material_code for candidate in candidates]
            edited = st.data_editor(
                pd.DataFrame([{
                    '使用': candidate.material_code not in excluded,
                    '資材コード': candidate.material_code,
                    '仕様名': candidate.spec_name,
                    '幅(mm)': candidate.width,
                    '高さ(mm)': candidate.height,
                } for candidate in candidates]),
                key=f"stock_select_{material}_{thickness}",
                disabled=['資材コード', '仕様名', '幅(mm)', '高さ(mm)'],
                column_config={'使用': st.column_config.CheckboxColumn('使用', help="チェックを外すと、この材料は今回の板取りに使いません")},
                hide_index=True,
                use_container_width=True
            )
            selected = set(edited.loc[edited['使用'].astype(bool), '資材コード'])
            # Remember what was left out, also after leaving this page
            excluded = (excluded - set(codes)) | (set(codes) - selected)

            if not selected:
                template = get_sheet_template(material, thickness)
                st.warning(
                    f"⚠️ 材料が選択されていません。シートテンプレート"
                    f"（{template.width:g}×{template.height:g}mm）で計算します。"
                )

    if sorted(excluded) != settings['excluded_stock_codes']:
        # Redraw the tables from the stored choice, so the next edit starts from it
        settings['excluded_stock_codes'] = sorted(excluded)
        st.rerun()

def get_sheet_template(material: str, thickness: float) -> SteelSheet:
    """Sheet template for a material, falling back to the standard sheet the optimizer uses"""
    template = st.session_state.sheet_templates.get(material)
    if template is None:
        template = SteelSheet(material=material, thickness=thickness)
    return template

def render_optimization_execution():
    """Render optimization execution interface"""
    st.markdown("### 🚀 最適化の実行")

    settings = st.session_state.optimization_settings
    constraints = get_optimization_constraints()

    st.markdown("#### ⚙️ 最適化設定")

    col1, col2 = st.columns(2)

    with col1:
        algorithms = list(ALGORITHM_LABELS)
        settings['algorithm'] = st.selectbox(
            "アルゴリズム",
            options=algorithms,
            index=algorithms.index(settings['algorithm']),
            format_func=lambda algorithm: ALGORITHM_LABELS[algorithm],
            help="パネルをシートに並べる方法です"
        )
        st.caption(ALGORITHM_DESCRIPTIONS[settings['algorithm']])

        settings['reuse_offcuts'] = st.toggle(
            "残材（端材）を他のパネルに使う",
            value=settings['reuse_offcuts'],
            help="サイズ別グリッドで並べたあとの余り（横の帯・先の残り・最終行の空き）に、他のサイズのパネルを入れます。"
                 "棚方式は、もともと1シートにサイズを混在させます",
            disabled=settings['algorithm'] == ALGORITHM_SHELF
        )

    with col2:
        selections = list(SHEET_SELECTION_LABELS)
        settings['sheet_selection'] = st.selectbox(
            "母材の選び方",
            options=selections,
            index=selections.index(settings['sheet_selection']),
            format_func=lambda selection: SHEET_SELECTION_LABELS[selection],
            help="母材の候補が複数あるとき、次に使うシートをどう選ぶかです",
            disabled=not settings['use_registered_stock']
        )
        st.caption(SHEET_SELECTION_DESCRIPTIONS[settings['sheet_selection']])

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("切断代 (Kerf)", f"{constraints.kerf_width} mm", help="サイドバーで変更できます")
    with col2:
        st.metric("母材", "登録材料" if settings['use_registered_stock'] else "シートテンプレート")
    with col3:
        st.metric("材質の混在", "🚫 なし（材質別に処理）")

    # Material batch preview
    st.markdown("#### 📦 処理対象の材質バッチ")

    stock_sheets = get_stock_sheets()
    st.dataframe(
        pd.DataFrame([{
            '材質': material,
            '板厚(mm)': thickness,
            'パネル種類数': len(panels),
            '総枚数': sum(panel.quantity for panel in panels),
            '総面積(m²)': round(sum(panel.cutting_area * panel.quantity for panel in panels) / 1_000_000, 2),
            '母材候補': (
                f"登録材料 {len(matching_stock_sheets(stock_sheets, material, thickness))} 件"
                if matching_stock_sheets(stock_sheets, material, thickness)
                else f"テンプレート {get_sheet_template(material, thickness).width:g}×{get_sheet_template(material, thickness).height:g}"
            ),
        } for (material, thickness), panels in panel_groups().items()]),
        hide_index=True,
        use_container_width=True
    )

    # Execute button
    st.markdown("---")

    col1, col2, col3 = st.columns([2, 1, 2])

    with col2:
        if st.button("🚀 最適化を開始",
                    type="primary",
                    use_container_width=True,
                    help="材質ごとの個別処理を開始します"):

            # Store execution flag in session state
            st.session_state.optimization_running = True
            st.session_state.optimization_start_time = time.time()
            st.rerun()

def render_monitoring():
    """Render real-time monitoring during optimization"""
    st.markdown("### 📈 リアルタイムモニター")
    
    # Check if optimization is running
    if hasattr(st.session_state, 'optimization_running') and st.session_state.optimization_running:
        execute_optimization_with_monitoring()
    
    elif st.session_state.optimization_results:
        display_completed_results()
    
    else:
        st.info("🔄 最適化は実行されていません。「最適化実行」タブで開始すると、ここに処理状況が表示されます。")

def execute_optimization_with_monitoring():
    """Execute optimization with real-time monitoring"""
    
    # Progress tracking
    progress_bar = st.progress(0)
    status_placeholder = st.empty()
    results_placeholder = st.empty()
    
    try:
        constraints = get_optimization_constraints()
        settings = st.session_state.optimization_settings
        processor = IndividualMaterialProcessor(
            sheet_templates=st.session_state.sheet_templates,
            stock_sheets=get_stock_sheets(),
            algorithm=settings['algorithm'],
            sheet_selection=settings['sheet_selection'],
            reuse_offcuts=settings['reuse_offcuts']
        )
        
        # Update status
        status_placeholder.info("🔄 最適化を開始しています...")
        progress_bar.progress(0.1)
        
        # Execute optimization
        with st.spinner("材質ごとに処理中..."):
            start_time = time.time()
            result = processor.process_all_materials(st.session_state.panels, kerf_width=constraints.kerf_width)
            processing_time = time.time() - start_time
        
        # Update progress
        progress_bar.progress(0.8)
        status_placeholder.success("✅ 最適化が完了しました")
        
        # Save results
        save_optimization_results(result)
        
        # Complete
        progress_bar.progress(1.0)
        
        # Display immediate results
        with results_placeholder.container():
            display_optimization_summary(result)
        
        # Reset running flag
        st.session_state.optimization_running = False
        
        # Auto-navigate to results after a delay
        time.sleep(2)
        st.success("🎯 最適化が完了しました。「結果」ページへ移動します...")
        time.sleep(1)
        st.switch_page("views/03_📊_Results.py")
        
    except Exception as e:
        progress_bar.progress(0.0)
        status_placeholder.error(f"❌ 最適化に失敗しました: {str(e)}")
        st.session_state.optimization_running = False
        st.error(f"エラー詳細: {str(e)}")

def display_optimization_summary(result: BatchOptimizationResult):
    """Display quick optimization summary"""
    st.markdown("#### 📊 結果サマリー")
    
    col1, col2, col3, col4 = st.columns(4)
    
    high_eff_count = len(result.high_efficiency_results)
    low_eff_count = len(result.low_efficiency_results)
    total_sheets = sum(len(r.placement_results) for r in result.processing_results)
    
    with col1:
        st.metric("総合効率", f"{result.overall_efficiency:.1%}")
    
    with col2:
        st.metric("高効率バッチ数", high_eff_count)
    
    with col3:
        st.metric("使用シート総数", total_sheets)
    
    with col4:
        st.metric("処理時間", f"{result.total_processing_time:.2f}s")
    
    # Individual batch results
    if result.high_efficiency_results:
        st.success(f"✅ {high_eff_count} 件の材質バッチが高効率を達成しました")
    
    if result.low_efficiency_results:
        st.warning(f"⚠️ {low_eff_count} 件の材質バッチは残材処理が必要です")

def display_completed_results():
    """Display monitoring for completed optimization"""
    result = st.session_state.optimization_results
    
    if not result:
        st.info("最適化結果がありません。")
        return
    
    st.markdown("#### 📈 完了した最適化のモニター")
    
    # Create monitoring dashboard
    col1, col2 = st.columns(2)
    
    with col1:
        # Efficiency chart
        fig_efficiency = create_efficiency_chart(result)
        st.plotly_chart(fig_efficiency, use_container_width=True)
    
    with col2:
        # Material breakdown
        fig_material = create_material_breakdown_chart(result)
        st.plotly_chart(fig_material, use_container_width=True)
    
    # Processing details
    st.markdown("#### 🔍 処理の詳細")
    
    for i, batch_result in enumerate(result.processing_results):
        with st.expander(f"{batch_result.batch.material_type} - 効率 {batch_result.efficiency:.1%}"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("使用シート数", batch_result.total_sheets_used)
                st.metric("アルゴリズム", batch_result.algorithm_used)
            
            with col2:
                st.metric("処理時間", f"{batch_result.processing_time:.2f}s")
                st.metric("未配置パネル", len(batch_result.unplaced_panels))
            
            with col3:
                if batch_result.placement_results:
                    first_sheet = batch_result.placement_results[0]
                    st.metric("パネル数/シート", len(first_sheet.panels))
                    st.metric("シート効率", f"{first_sheet.efficiency:.1%}")

def create_efficiency_chart(result: BatchOptimizationResult):
    """Create efficiency comparison chart"""
    materials = []
    efficiencies = []
    colors = []
    
    for batch_result in result.processing_results:
        materials.append(batch_result.batch.material_type)
        efficiencies.append(batch_result.efficiency * 100)
        
        # Color based on efficiency
        if batch_result.efficiency >= 0.7:
            colors.append('#4CAF50')  # Green
        elif batch_result.efficiency >= 0.5:
            colors.append('#FF9800')  # Orange
        else:
            colors.append('#F44336')  # Red
    
    fig = go.Figure(data=[
        go.Bar(x=materials, y=efficiencies, marker_color=colors)
    ])
    
    fig.update_layout(
        title="材質別効率の比較",
        xaxis_title="材質",
        yaxis_title="効率 (%)",
        height=300
    )
    
    # Add threshold line
    fig.add_hline(y=70, line_dash="dash", line_color="red", 
                  annotation_text="70% しきい値")
    
    return fig

def create_material_breakdown_chart(result: BatchOptimizationResult):
    """Create material processing breakdown pie chart"""
    high_eff = len(result.high_efficiency_results)
    low_eff = len(result.low_efficiency_results)
    
    fig = go.Figure(data=[
        go.Pie(labels=['高効率', '低効率'],
               values=[high_eff, low_eff],
               marker_colors=['#4CAF50', '#FF9800'])
    ])
    
    fig.update_layout(
        title="バッチ効率の分布",
        height=300
    )
    
    return fig

if __name__ == "__main__":
    main()