#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Results Display Page - Steel Cutting Optimizer
結果表示ページ - 鋼板切断最適化システム
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import sys
from pathlib import Path
from typing import List, Dict, Any
import json
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from models.core_models import PlacementResult, PlacedPanel
from models.batch_models import BatchOptimizationResult, ProcessingResult
from utils.session_manager import initialize_session_state
from components.sidebar import render_sidebar

# Page configuration
st.set_page_config(
    page_title="結果 - 鋼板切断最適化システム",
    page_icon="📊",
    layout="wide"
)

# Initialize session
initialize_session_state()

def main():
    """Main results page"""
    
    # Render sidebar
    render_sidebar()
    
    # Custom CSS for results styling
    st.markdown("""
    <style>
    .results-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        border-left: 4px solid #4CAF50;
    }
    
    .sheet-visualization {
        border: 2px solid #2196F3;
        border-radius: 8px;
        background: #f8f9fa;
        padding: 1rem;
        margin: 1rem 0;
    }
    
    .panel-item {
        background: #e3f2fd;
        border: 1px solid #2196F3;
        border-radius: 4px;
        padding: 0.5rem;
        margin: 0.25rem;
        font-size: 0.8rem;
    }
    
    .high-efficiency { border-left-color: #4CAF50; }
    .low-efficiency { border-left-color: #FF9800; }
    .failed { border-left-color: #F44336; }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown("""
    <div style="background: linear-gradient(135deg, #4CAF50, #388E3C); color: white; padding: 2rem; border-radius: 12px; margin-bottom: 2rem;">
        <h1 style="margin: 0; font-size: 2.5rem;">📊 最適化結果</h1>
        <p style="margin: 0.5rem 0 0 0; font-size: 1.1rem; opacity: 0.9;">
            切断レイアウトの表示と詳細分析
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Check if we have results
    if not st.session_state.optimization_results:
        st.warning("⚠️ 最適化結果がありません。先に最適化を実行してください。")
        if st.button("➡️ 最適化へ"):
            st.switch_page("views/02_🎯_Optimization.py")
        return
    
    result = st.session_state.optimization_results
    
    # Main content tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📈 概要", "📋 板取り表", "📐 切断レイアウト", "📊 分析", "📄 エクスポート"])
    
    with tab1:
        render_results_overview(result)
    
    with tab2:
        render_cutting_tables(result)
    
    with tab3:
        render_cutting_plans(result)
    
    with tab4:
        render_analytics(result)
    
    with tab5:
        render_export_options(result)

def build_material_usage_table(result: BatchOptimizationResult) -> pd.DataFrame:
    """Sheets used, one row per kind of sheet (使用材料の集計)"""
    usage = {}
    for batch_result in result.processing_results:
        for placement in batch_result.placement_results:
            sheet = placement.sheet
            key = (batch_result.batch.material_type, batch_result.batch.thickness,
                   sheet.display_name, sheet.material_code, sheet.width, sheet.height)
            entry = usage.setdefault(key, {'sheets': 0, 'panels': 0, 'used_area': 0.0})
            entry['sheets'] += 1
            entry['panels'] += len(placement.panels)
            entry['used_area'] += sum(p.actual_width * p.actual_height for p in placement.panels)

    return pd.DataFrame([{
        '材質': material,
        '板厚(mm)': thickness,
        '鋼板サイズ': name,
        '資材コード': code or '（テンプレート）',
        '使用枚数': entry['sheets'],
        'パネル数': entry['panels'],
        '素材総面積(m²)': round(entry['sheets'] * width * height / 1_000_000, 3),
        '製品総面積(m²)': round(entry['used_area'] / 1_000_000, 3),
        '歩留まり率': f"{entry['used_area'] / (entry['sheets'] * width * height):.0%}",
    } for (material, thickness, name, code, width, height), entry in usage.items()])

def build_panel_table(result: BatchOptimizationResult) -> pd.DataFrame:
    """Where each registered panel row is cut from (パネル別の板取り)"""
    rows = []
    for batch_result in result.processing_results:
        # Placed pieces are named after their panel row: "ID" or "ID_1", "ID_2", ...
        placed_on = {}
        for placement in batch_result.placement_results:
            for placed in placement.panels:
                placed_on.setdefault(placed.panel.id, []).append(placement)

        for panel in batch_result.batch.panels:
            piece_ids = [panel.id] if panel.quantity == 1 else [f"{panel.id}_{i+1}" for i in range(panel.quantity)]
            sheets = {}
            placed_count = 0
            offcut_count = 0
            for piece_id in piece_ids:
                for placement in placed_on.get(piece_id, [])[:1]:
                    placed_count += 1
                    name = placement.sheet.display_name
                    sheets.setdefault(name, set()).add(placement.sheet_id)
                    offcut_count += sum(
                        1 for placed in placement.panels if placed.panel.id == piece_id and placed.from_offcut
                    )

            rows.append({
                'パネルID': panel.id,
                'PIコード': panel.pi_code,
                'W寸法': panel.width,
                'H寸法': panel.height,
                '数量': panel.quantity,
                '色': panel.color,
                '材質': panel.material,
                '板厚(mm)': panel.thickness,
                '展開W': panel.cutting_width,
                '展開H': panel.cutting_height,
                '鋼板サイズ': '、'.join(f"{name} ×{len(ids)}" for name, ids in sheets.items()),
                '配置数': placed_count,
                'うち残材取り': offcut_count,
                '未配置数': panel.quantity - placed_count,
            })
    return pd.DataFrame(rows)

def build_sheet_table(result: BatchOptimizationResult) -> pd.DataFrame:
    """One row per sheet to cut (シート別の明細)"""
    rows = []
    for batch_result in result.processing_results:
        for placement in batch_result.placement_results:
            counts = {}
            for placed in placement.panels:
                size = f"{placed.panel.cutting_width:g}×{placed.panel.cutting_height:g}"
                counts[size] = counts.get(size, 0) + 1
            rows.append({
                '材質': batch_result.batch.material_type,
                '板厚(mm)': batch_result.batch.thickness,
                'シート': placement.sheet_id,
                '鋼板サイズ': placement.sheet.display_name,
                '資材コード': placement.sheet.material_code or '（テンプレート）',
                'パネル数': len(placement.panels),
                '取り内訳（展開寸法×枚数）': '、'.join(f"{size} ×{count}" for size, count in counts.items()),
                'うち残材取り': sum(1 for placed in placement.panels if placed.from_offcut),
                '未使用の残材': '、'.join(f"{width:g}×{height:g}" for _, _, width, height in placement.offcuts),
                '歩留まり率': f"{placement.efficiency:.0%}",
            })
    return pd.DataFrame(rows)

def build_offcut_table(result: BatchOptimizationResult) -> pd.DataFrame:
    """Unused pieces left on the sheets, largest first (未使用の残材)"""
    rows = []
    for batch_result in result.processing_results:
        for placement in batch_result.placement_results:
            for _, _, width, height in placement.offcuts:
                rows.append({
                    '材質': batch_result.batch.material_type,
                    '板厚(mm)': batch_result.batch.thickness,
                    'シート': placement.sheet_id,
                    '鋼板サイズ': placement.sheet.display_name,
                    '残材W': width,
                    '残材H': height,
                    '面積(m²)': round(width * height / 1_000_000, 3),
                })
    columns = ['材質', '板厚(mm)', 'シート', '鋼板サイズ', '残材W', '残材H', '面積(m²)']
    return pd.DataFrame(rows, columns=columns).sort_values('面積(m²)', ascending=False, kind='stable')

def render_cutting_tables(result: BatchOptimizationResult):
    """Render the results as tables (使用材料・パネル別・シート別)"""
    st.markdown("### 📋 板取り表")

    tables = [
        ("使用材料の集計", "どの材料を何枚使うか", build_material_usage_table(result), "material_usage"),
        ("パネル別の板取り", "各パネルをどの材料から取るか", build_panel_table(result), "panel_cutting"),
        ("シート別の明細", "切断するシート1枚ごとの内容", build_sheet_table(result), "sheet_detail"),
        ("未使用の残材", "どのパネルにも使われずに残った部分（各辺 50mm 以上）", build_offcut_table(result), "offcuts"),
    ]

    for title, description, table, file_stem in tables:
        st.markdown(f"#### {title}")
        st.caption(description)
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.download_button(
            f"📁 「{title}」をCSVで保存",
            data=table.to_csv(index=False).encode('utf-8-sig'),  # BOM so Excel reads the Japanese headers
            file_name=f"{file_stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            key=f"download_{file_stem}"
        )

def render_results_overview(result: BatchOptimizationResult):
    """Render results overview"""
    st.markdown("### 📈 最適化の概要")
    
    # Key metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    
    total_sheets = sum(len(r.placement_results) for r in result.processing_results)
    total_panels = sum(sum(p.quantity for p in r.batch.panels) for r in result.processing_results)
    high_eff_count = len(result.high_efficiency_results)
    low_eff_count = len(result.low_efficiency_results)
    
    with col1:
        st.metric("総合効率", f"{result.overall_efficiency:.1%}")
    
    with col2:
        st.metric("シート総数", total_sheets)
    
    with col3:
        st.metric("処理パネル数", total_panels)
    
    with col4:
        st.metric("高効率バッチ数", high_eff_count, help="効率70%以上のバッチ数")
    
    with col5:
        st.metric("処理時間", f"{result.total_processing_time:.2f}s")
    
    # Performance summary
    st.markdown("#### 🎯 結果サマリー")
    
    if high_eff_count > 0:
        st.success(f"✅ **{high_eff_count}** 件の材質バッチが高効率（70%以上）を達成しました")
    
    if low_eff_count > 0:
        st.warning(f"⚠️ **{low_eff_count}** 件の材質バッチは効率が低く、残材処理で改善できる可能性があります")
    
    # Individual batch results
    st.markdown("#### 📦 材質別バッチ結果")
    
    for batch_result in result.processing_results:
        efficiency_class = "high-efficiency" if batch_result.efficiency >= 0.7 else "low-efficiency"
        
        with st.container():
            st.markdown(f'<div class="results-card {efficiency_class}">', unsafe_allow_html=True)
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown(f"### {batch_result.batch.material_type}")
                st.text(f"板厚 {batch_result.batch.thickness}mm")
            
            with col2:
                st.metric("効率", f"{batch_result.efficiency:.1%}")
                st.metric("アルゴリズム", batch_result.algorithm_used)
            
            with col3:
                st.metric("使用シート数", batch_result.total_sheets_used)
                st.metric("パネル種類数", len(batch_result.batch.panels))
            
            with col4:
                total_cost = sum(r.cost for r in batch_result.placement_results)
                st.metric("総コスト", f"¥{total_cost:,.0f}")
                st.metric("未配置", len(batch_result.unplaced_panels))
            
            # Show algorithm details for user's case
            if (batch_result.batch.material_type == "SGCC" and 
                batch_result.algorithm_used == "SimpleMath" and 
                len(batch_result.batch.panels) == 1):
                
                panel = batch_result.batch.panels[0]
                if panel.cutting_width == 968 and panel.cutting_height == 712:
                    st.info("🎯 **968×712 のケースを検出しました。** SimpleMath で最適化しています。")
            
            st.markdown('</div>', unsafe_allow_html=True)

def render_cutting_plans(result: BatchOptimizationResult):
    """Render interactive cutting plan visualizations"""
    st.markdown("### 📐 切断レイアウト")
    
    # Material selector (one entry per 材質 × 板厚 batch)
    batches = result.processing_results
    batch_labels = [f"{r.batch.material_type} {r.batch.thickness:g}mm" for r in batches]
    selected_batch_idx = st.selectbox(
        "表示する材質",
        options=range(len(batches)),
        format_func=lambda x: batch_labels[x],
        help="切断レイアウトを表示する材質を選択します"
    )
    
    # Get selected batch result
    batch_result = batches[selected_batch_idx]
    
    if not batch_result.placement_results:
        st.info(f"{batch_labels[selected_batch_idx]} の切断レイアウトはありません")
        return
    
    # Sheet selector
    sheet_options = [
        f"シート {i+1}: {placement.sheet.display_name}（{len(placement.panels)} 枚・{placement.efficiency:.0%}）"
        for i, placement in enumerate(batch_result.placement_results)
    ]
    selected_sheet_idx = st.selectbox(
        "表示するシート",
        options=range(len(sheet_options)),
        format_func=lambda x: sheet_options[x],
        help="表示するシートを選択します"
    )
    
    placement = batch_result.placement_results[selected_sheet_idx]
    
    # Sheet information
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("シートサイズ", f"{placement.sheet.width}×{placement.sheet.height}mm")
    
    with col2:
        st.metric("配置パネル数", len(placement.panels))
    
    with col3:
        st.metric("効率", f"{placement.efficiency:.1%}")
    
    with col4:
        st.metric("端材面積", f"{placement.waste_area:,.0f}mm²")
    
    # Visualization
    st.markdown("#### 📊 切断レイアウト図")
    
    fig = create_cutting_plan_visualization(placement)
    st.plotly_chart(fig, use_container_width=True, height=600)
    
    # Panel details table
    st.markdown("#### 📋 パネル詳細")
    
    panel_data = []
    for i, placed_panel in enumerate(placement.panels):
        panel_data.append({
            'No.': i + 1,
            'パネルID': placed_panel.panel.id,
            '位置': f"({placed_panel.x:.0f}, {placed_panel.y:.0f})",
            'サイズ': f"{placed_panel.actual_width:.0f}×{placed_panel.actual_height:.0f}mm",
            '回転': "あり" if placed_panel.rotated else "なし",
            '残材取り': "○" if placed_panel.from_offcut else "",
            '面積': f"{placed_panel.actual_width * placed_panel.actual_height:,.0f}mm²"
        })
    
    df = pd.DataFrame(panel_data)
    st.dataframe(df, use_container_width=True)

def create_cutting_plan_visualization(placement: PlacementResult):
    """Create interactive 2D cutting plan visualization"""
    
    fig = go.Figure()
    
    # Add sheet outline
    fig.add_shape(
        type="rect",
        x0=0, y0=0,
        x1=placement.sheet.width, y1=placement.sheet.height,
        line=dict(color="black", width=3),
        fillcolor="rgba(211, 211, 211, 0.1)"
    )
    
    # Unused offcuts: dashed outline with their size
    for x, y, width, height in placement.offcuts:
        fig.add_shape(
            type="rect",
            x0=x, y0=y, x1=x + width, y1=y + height,
            line=dict(color="gray", width=1, dash="dash"),
            fillcolor="rgba(160, 160, 160, 0.12)"
        )
        fig.add_annotation(
            x=x + width / 2, y=y + height / 2,
            text=f"残材 {width:g}×{height:g}",
            showarrow=False,
            font=dict(color="gray", size=10),
            textangle=-90 if height > width else 0  # write along a tall, narrow strip
        )

    # Color palette for panels
    colors = px.colors.qualitative.Set3
    
    # Add panels
    for i, placed_panel in enumerate(placement.panels):
        color = colors[i % len(colors)]
        
        # Panel rectangle
        fig.add_shape(
            type="rect",
            x0=placed_panel.x,
            y0=placed_panel.y,
            x1=placed_panel.x + placed_panel.actual_width,
            y1=placed_panel.y + placed_panel.actual_height,
            line=dict(color=color, width=2),
            fillcolor=color.replace("rgb(", "rgba(").replace(")", ",0.6)")
        )
        
        # Panel label
        center_x = placed_panel.x + placed_panel.actual_width / 2
        center_y = placed_panel.y + placed_panel.actual_height / 2
        
        # Notes go on their own line so that labels of neighbouring panels do not run into each other
        notes = [note for note, applies in (("回転", placed_panel.rotated), ("残材取り", placed_panel.from_offcut)) if applies]
        label = f"{placed_panel.panel.id}"
        if notes:
            label += f"<br>({'・'.join(notes)})"
        
        fig.add_annotation(
            x=center_x,
            y=center_y,
            text=label,
            showarrow=False,
            font=dict(color="black", size=10),
            bgcolor="white",
            bordercolor="black",
            borderwidth=1
        )
    
    # Update layout
    fig.update_layout(
        title=(
            f"シート {placement.sheet_id} - {placement.sheet.display_name} "
            f"({placement.sheet.width:g}×{placement.sheet.height:g}mm)"
            f"<br><sup>効率: {placement.efficiency:.1%} | アルゴリズム: {placement.algorithm}</sup>"
        ),
        xaxis_title="幅 (mm)",
        yaxis_title="高さ (mm)",
        xaxis=dict(range=[0, placement.sheet.width], constrain="domain"),
        yaxis=dict(range=[0, placement.sheet.height], scaleanchor="x", scaleratio=1),
        showlegend=False,
        height=600
    )
    
    return fig

def render_analytics(result: BatchOptimizationResult):
    """Render detailed analytics"""
    st.markdown("### 📊 詳細分析")
    
    # Efficiency comparison chart
    fig_efficiency = create_efficiency_comparison(result)
    st.plotly_chart(fig_efficiency, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Material cost breakdown
        fig_cost = create_cost_breakdown(result)
        st.plotly_chart(fig_cost, use_container_width=True)
    
    with col2:
        # Algorithm usage pie chart
        fig_algo = create_algorithm_usage_chart(result)
        st.plotly_chart(fig_algo, use_container_width=True)
    
    # Detailed statistics
    st.markdown("#### 📈 材質別の統計")
    
    stats_data = []
    for batch_result in result.processing_results:
        total_area = sum(p.cutting_area * p.quantity for p in batch_result.batch.panels)
        used_sheets = len(batch_result.placement_results)
        cost_per_m2 = batch_result.total_cost / (total_area / 1_000_000) if total_area > 0 else 0
        
        stats_data.append({
            '材質': batch_result.batch.material_type,
            '効率 (%)': f"{batch_result.efficiency:.1%}",
            '使用シート数': used_sheets,
            '総コスト (¥)': f"¥{batch_result.total_cost:,.0f}",
            'm²あたりコスト (¥)': f"¥{cost_per_m2:,.0f}",
            'アルゴリズム': batch_result.algorithm_used,
            '処理時間 (秒)': f"{batch_result.processing_time:.2f}"
        })
    
    stats_df = pd.DataFrame(stats_data)
    st.dataframe(stats_df, use_container_width=True)

def create_efficiency_comparison(result: BatchOptimizationResult):
    """Create efficiency comparison bar chart"""
    materials = []
    efficiencies = []
    colors = []
    
    for batch_result in result.processing_results:
        materials.append(batch_result.batch.material_type)
        efficiencies.append(batch_result.efficiency * 100)
        colors.append('#4CAF50' if batch_result.efficiency >= 0.7 else '#FF9800')
    
    fig = go.Figure(data=[
        go.Bar(x=materials, y=efficiencies, marker_color=colors, text=[f"{e:.1f}%" for e in efficiencies], textposition='auto')
    ])
    
    fig.update_layout(
        title="材質別効率の比較",
        xaxis_title="材質",
        yaxis_title="効率 (%)",
        height=400
    )
    
    fig.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="70% 目標")
    
    return fig

def create_cost_breakdown(result: BatchOptimizationResult):
    """Create cost breakdown pie chart"""
    materials = []
    costs = []
    
    for batch_result in result.processing_results:
        materials.append(batch_result.batch.material_type)
        costs.append(batch_result.total_cost)
    
    fig = go.Figure(data=[
        go.Pie(labels=materials, values=costs, hole=0.4)
    ])
    
    fig.update_layout(
        title="材質別コストの内訳",
        height=400
    )
    
    return fig

def create_algorithm_usage_chart(result: BatchOptimizationResult):
    """Create algorithm usage chart"""
    algorithms = {}
    
    for batch_result in result.processing_results:
        algo = batch_result.algorithm_used
        if algo not in algorithms:
            algorithms[algo] = 0
        algorithms[algo] += 1
    
    fig = go.Figure(data=[
        go.Pie(labels=list(algorithms.keys()), values=list(algorithms.values()), hole=0.4)
    ])
    
    fig.update_layout(
        title="アルゴリズムの使用割合",
        height=400
    )
    
    return fig

def render_export_options(result: BatchOptimizationResult):
    """Render export options"""
    st.markdown("### 📄 エクスポート")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 📊 データのエクスポート")
        
        # JSON export
        if st.button("📁 全結果をエクスポート (JSON)"):
            export_data = create_json_export(result)
            st.download_button(
                label="💾 JSONをダウンロード",
                data=json.dumps(export_data, indent=2, ensure_ascii=False),
                file_name=f"cutting_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )
        
        # CSV summary export
        if st.button("📈 サマリーをエクスポート (CSV)"):
            csv_data = create_csv_summary(result)
            st.download_button(
                label="📁 CSVをダウンロード",
                data=csv_data.encode('utf-8-sig'),  # BOM so Excel reads the Japanese headers
                file_name=f"cutting_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
    
    with col2:
        st.markdown("#### 🔧 切断指示のエクスポート")
        
        # Cutting instructions
        if st.button("📋 切断指示を作成"):
            instructions = create_cutting_instructions(result)
            st.download_button(
                label="📄 切断指示をダウンロード",
                data=instructions,
                file_name=f"cutting_instructions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )
        
        # Work order export
        if st.button("📝 作業指示書を作成"):
            work_order = create_work_order(result)
            st.download_button(
                label="📋 作業指示書をダウンロード",
                data=work_order,
                file_name=f"work_order_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )

def create_json_export(result: BatchOptimizationResult) -> Dict[str, Any]:
    """Create comprehensive JSON export"""
    return {
        "export_info": {
            "timestamp": datetime.now().isoformat(),
            "system_version": "2.0",
            "architecture": "Individual Material Processing"
        },
        "summary": {
            "overall_efficiency": result.overall_efficiency,
            "processing_time": result.total_processing_time,
            "high_efficiency_batches": len(result.high_efficiency_results),
            "low_efficiency_batches": len(result.low_efficiency_results)
        },
        "batch_results": [
            {
                "material": br.batch.material_type,
                "thickness": br.batch.thickness,
                "efficiency": br.efficiency,
                "algorithm": br.algorithm_used,
                "sheets_used": br.total_sheets_used,
                "total_cost": br.total_cost,
                "processing_time": br.processing_time
            }
            for br in result.processing_results
        ]
    }

def create_csv_summary(result: BatchOptimizationResult) -> str:
    """Create CSV summary export"""
    import io
    
    summary_data = []
    for br in result.processing_results:
        summary_data.append({
            '材質': br.batch.material_type,
            '板厚(mm)': br.batch.thickness,
            '効率(%)': f"{br.efficiency:.1%}",
            '使用シート数': br.total_sheets_used,
            '総コスト(円)': br.total_cost,
            'アルゴリズム': br.algorithm_used,
            '処理時間(秒)': br.processing_time
        })
    
    df = pd.DataFrame(summary_data)
    return df.to_csv(index=False)

def create_cutting_instructions(result: BatchOptimizationResult) -> str:
    """Create cutting instructions text"""
    instructions = []
    instructions.append("鋼板切断 最適化結果")
    instructions.append("=" * 50)
    instructions.append(f"作成日時: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    instructions.append(f"総合効率: {result.overall_efficiency:.1%}")
    instructions.append("")
    
    for batch_result in result.processing_results:
        instructions.append(f"材質: {batch_result.batch.material_type} ({batch_result.batch.thickness}mm)")
        instructions.append(f"アルゴリズム: {batch_result.algorithm_used}")
        instructions.append(f"効率: {batch_result.efficiency:.1%}")
        instructions.append("-" * 30)
        
        for i, placement in enumerate(batch_result.placement_results):
            instructions.append(f"シート {i+1}:")
            instructions.append(f"  サイズ: {placement.sheet.width}x{placement.sheet.height}mm")
            instructions.append(f"  パネル数: {len(placement.panels)}")
            
            for j, panel in enumerate(placement.panels):
                rotation = " (回転)" if panel.rotated else ""
                rotation += " (残材取り)" if panel.from_offcut else ""
                instructions.append(f"    パネル {j+1}: {panel.panel.id} 位置 ({panel.x:.0f},{panel.y:.0f}) "
                                 f"サイズ {panel.actual_width:.0f}x{panel.actual_height:.0f}mm{rotation}")
        
        instructions.append("")
    
    return "\n".join(instructions)

def create_work_order(result: BatchOptimizationResult) -> str:
    """Create work order document"""
    work_order = []
    work_order.append("鋼板切断 作業指示書")
    work_order.append("=" * 40)
    work_order.append(f"日付: {datetime.now().strftime('%Y-%m-%d')}")
    work_order.append(f"指示書番号: WO-{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    work_order.append("")
    
    total_sheets = sum(len(br.placement_results) for br in result.processing_results)
    work_order.append(f"概要:")
    work_order.append(f"  シート総数: {total_sheets}")
    work_order.append(f"  総合効率: {result.overall_efficiency:.1%}")
    work_order.append("")
    
    work_order.append("必要材料:")
    for batch_result in result.processing_results:
        work_order.append(f"  - {batch_result.batch.material_type} {batch_result.batch.thickness}mm: {batch_result.total_sheets_used} 枚")
    
    work_order.append("")
    work_order.append("切断順序:")
    
    sheet_counter = 1
    for batch_result in result.processing_results:
        work_order.append(f"\n{batch_result.batch.material_type} の加工:")
        for placement in batch_result.placement_results:
            work_order.append(f"  シート {sheet_counter}: パネル {len(placement.panels)} 枚 - 効率 {placement.efficiency:.1%}")
            sheet_counter += 1
    
    return "\n".join(work_order)

if __name__ == "__main__":
    main()