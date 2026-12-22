#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sidebar Component for Steel Cutting Optimizer
鋼板切断最適化システムのサイドバーコンポーネント
"""

import streamlit as st
from utils.session_manager import (
    get_material_summary, 
    get_optimization_constraints,
    update_optimization_constraints,
    get_cached_material_options,
    get_cached_thickness_options
)

def render_sidebar():
    """
    Render the main sidebar with system settings and status
    システム設定とステータス表示のメインサイドバーをレンダリング
    """
    
    with st.sidebar:
        # Header
        st.markdown("### ⚙️ システム設定")
        st.markdown("---")
        
        # Current panel summary
        render_panel_summary()
        
        st.markdown("---")
        
        # Optimization settings
        render_optimization_settings()
        
        st.markdown("---")
        
        # Sheet templates
        render_sheet_templates()
        
        st.markdown("---")
        
        # Quick actions
        render_quick_actions()

def render_panel_summary():
    """Render current panels summary"""
    st.markdown("#### 📊 登録済みパネル")
    
    if not st.session_state.panels:
        st.info("パネルはまだ登録されていません")
        return
    
    summary = get_material_summary()
    
    # Total summary
    total_panels = len(st.session_state.panels)
    total_quantity = sum(p.quantity for p in st.session_state.panels)
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("パネル種類数", total_panels)
    with col2:
        st.metric("総枚数", total_quantity)
    
    # Material breakdown
    st.markdown("**材質別:**")
    for material, data in summary.items():
        with st.expander(f"{material}（{data['panel_count']}種類）"):
            st.metric("枚数", data['total_quantity'])
            st.metric("面積", f"{data['total_area']:,.0f} mm²")
            st.metric("板厚", f"{data['thickness']} mm")

def render_optimization_settings():
    """Render optimization settings"""
    st.markdown("#### 🎯 最適化設定")
    
    constraints = get_optimization_constraints()
    
    # Key settings
    kerf_width = st.slider(
        "切断代 (Kerf) (mm)",
        min_value=1.0,
        max_value=10.0,
        value=constraints.kerf_width,
        step=0.5,
        help="切断刃による切りしろの幅です"
    )
    
    safety_margin = st.slider(
        "安全マージン (mm)", 
        min_value=0.0,
        max_value=20.0,
        value=constraints.safety_margin,
        step=1.0,
        help="安全に切断するための追加の余裕です"
    )
    
    min_efficiency = st.slider(
        "最低効率しきい値",
        min_value=0.4,
        max_value=0.9,
        value=constraints.min_efficiency_threshold,
        step=0.05,
        format="%.0f%%",
        help="高効率と判定する最低効率です"
    )
    
    # Advanced settings toggle
    show_advanced = st.checkbox("詳細設定を表示", 
                               value=st.session_state.show_advanced_settings)
    st.session_state.show_advanced_settings = show_advanced
    
    if show_advanced:
        max_time = st.number_input(
            "最大処理時間 (秒)",
            min_value=10,
            max_value=300,
            value=int(constraints.max_processing_time),
            help="最適化にかける最大時間です"
        )
        
        max_sheets = st.number_input(
            "材質あたりの最大シート数",
            min_value=1,
            max_value=50,
            value=constraints.max_sheets_per_material,
            help="材質ごとに使用するシート数の上限です"
        )
    else:
        max_time = constraints.max_processing_time
        max_sheets = constraints.max_sheets_per_material
    
    # Update constraints if changed
    update_optimization_constraints(
        kerf_width=kerf_width,
        safety_margin=safety_margin,
        min_efficiency_threshold=min_efficiency,
        max_processing_time=max_time,
        max_sheets_per_material=max_sheets
    )

def render_sheet_templates():
    """Render sheet template settings"""
    st.markdown("#### 📐 シートテンプレート")
    
    # Show current templates
    templates = st.session_state.sheet_templates
    
    selected_material = st.selectbox(
        "設定する材質",
        options=list(templates.keys()),
        help="シートテンプレートを表示・編集する材質を選択します"
    )
    
    if selected_material:
        template = templates[selected_material]
        
        with st.expander(f"{selected_material} の設定"):
            col1, col2 = st.columns(2)
            
            with col1:
                new_width = st.number_input(
                    "幅 (mm)",
                    min_value=500,
                    max_value=3000,
                    value=int(template.width),
                    key=f"width_{selected_material}"
                )
                
                new_thickness = st.selectbox(
                    "板厚 (mm)",
                    options=get_cached_thickness_options(),
                    index=get_cached_thickness_options().index(template.thickness) if template.thickness in get_cached_thickness_options() else 5,
                    key=f"thickness_{selected_material}"
                )
            
            with col2:
                new_height = st.number_input(
                    "高さ (mm)",
                    min_value=1000,
                    max_value=6000,
                    value=int(template.height),
                    key=f"height_{selected_material}"
                )
                
                new_cost = st.number_input(
                    "シート単価 (¥)",
                    min_value=1000,
                    max_value=50000,
                    value=int(template.cost_per_sheet),
                    step=1000,
                    key=f"cost_{selected_material}"
                )
            
            # Update template if Apply button pressed
            if st.button(f"{selected_material} に変更を適用", key=f"apply_{selected_material}"):
                from models.core_models import SteelSheet
                
                st.session_state.sheet_templates[selected_material] = SteelSheet(
                    width=new_width,
                    height=new_height,
                    thickness=new_thickness,
                    material=selected_material,
                    cost_per_sheet=new_cost
                )
                st.success(f"{selected_material} のテンプレートを更新しました")
                st.rerun()

def render_quick_actions():
    """Render quick action buttons"""
    st.markdown("#### ⚡ クイック操作")
    
    # Demo button
    if st.button("🚀 968×712 デモを実行", help="968×712 のサンプルケースでシステムの動作を確認します"):
        st.session_state.demo_running = True
        st.info("デモを開始しました。結果はホーム画面で確認してください。")
    
    # Clear all panels
    if st.button("🗑️ 全パネルを削除", help="登録済みのパネルをすべて削除します"):
        from utils.session_manager import clear_all_panels
        clear_all_panels()
        st.success("すべてのパネルを削除しました")
        st.rerun()
    
    # Export data
    if st.button("💾 セッションをエクスポート", help="現在のセッションデータをダウンロードします"):
        from utils.session_manager import export_session_data
        import json
        
        data = export_session_data()
        st.download_button(
            label="📁 JSONをダウンロード",
            data=json.dumps(data, indent=2, ensure_ascii=False),
            file_name="cutting_optimizer_session.json",
            mime="application/json"
        )
    
    # Processing history
    if st.session_state.processing_history:
        st.markdown("#### 📈 最近の最適化")
        
        for i, entry in enumerate(reversed(st.session_state.processing_history[-3:])):  # Show last 3
            with st.expander(f"実行 {len(st.session_state.processing_history) - i}"):
                st.metric("パネル種類数", entry['panel_count'])
                st.metric("効率", f"{entry['efficiency']:.1%}")
                st.metric("処理時間", f"{entry['processing_time']:.2f}s")
    
    # System status
    st.markdown("---")
    st.markdown("#### 🔧 システム状態")
    
    # Algorithm status
    algorithm_status = "✅ SimpleMath + ComplexAlgorithm"
    st.success(f"**アルゴリズム:** {algorithm_status}")
    
    # Material mixing status  
    mixing_status = "🚫 無効（材質ごとに個別処理）"
    st.info(f"**材質の混在:** {mixing_status}")
    
    # Architecture status
    architecture_status = "✅ バージョン 2.0"
    st.success(f"**システム:** {architecture_status}")

def render_navigation_helper():
    """Render navigation helper in sidebar"""
    st.markdown("---")
    st.markdown("#### 🧭 ナビゲーション")
    
    pages = [
        ("🏠 ホーム", "概要とデモ"),
        ("🔧 パネル入力", "パネルの追加と管理"),
        ("🎯 最適化", "最適化の実行"),
        ("📊 結果", "切断レイアウトの確認")
    ]
    
    for page_name, description in pages:
        st.markdown(f"**{page_name}**")
        st.caption(description)