#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Steel Cutting Optimization System - Streamlit App
鋼板切断最適化システム - Streamlit アプリ

Modern Material-UI inspired interface with new architecture integration
"""

import sys
from pathlib import Path
import streamlit as st

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.session_manager import initialize_session_state
from components.sidebar import render_sidebar

# Page configuration with Material Design inspiration
st.set_page_config(
    page_title="鋼板切断最適化システム",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': None,
        'Report a bug': None,
        'About': """
        ## 鋼板切断最適化システム
        
        **バージョン 2.0**
        
        ### 主な機能
        - ✅ 数式計算による最適化（968x712 → 1シート4枚）
        - ✅ 材質ごとの個別処理（混在なし）
        - ✅ 効率の評価
        - ✅ 結果の図示
        
        ### 処理の流れ
        - **フェーズ1**: 材質ごとの個別処理
        - **フェーズ2**: 効率評価
        - **フェーズ3**: 残材の最適化（今後対応）
        """
    }
)

# Custom CSS for Material Design inspired styling
def load_custom_css():
    """Load custom CSS for Material Design styling"""
    st.markdown("""
    <style>
    /* Material Design Color Palette */
    :root {
        --primary-color: #2196F3;
        --primary-variant: #1976D2;
        --secondary-color: #FF9800;
        --background: #FAFAFA;
        --surface: #FFFFFF;
        --error: #F44336;
        --success: #4CAF50;
        --warning: #FF9800;
        --on-primary: #FFFFFF;
        --on-background: #212121;
        --on-surface: #212121;
    }
    
    /* Main container styling */
    .main-header {
        background: linear-gradient(135deg, var(--primary-color), var(--primary-variant));
        color: var(--on-primary);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 16px rgba(33, 150, 243, 0.2);
    }
    
    /* Card-like containers */
    .optimization-card {
        background: var(--surface);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
        border: 1px solid #E0E0E0;
    }
    
    /* Status indicators */
    .status-success { 
        color: var(--success); 
        font-weight: 600; 
    }
    .status-warning { 
        color: var(--warning); 
        font-weight: 600; 
    }
    .status-error { 
        color: var(--error); 
        font-weight: 600; 
    }
    
    /* Metrics styling */
    .metric-container {
        background: var(--surface);
        border-radius: 8px;
        padding: 1rem;
        border-left: 4px solid var(--primary-color);
    }
    
    /* Hide Streamlit default styling that conflicts */
    .stDeployButton {display:none;}
    footer {visibility: hidden;}
    .stDecoration {display:none;}
    </style>
    """, unsafe_allow_html=True)

def home():
    """Home page content"""
    
    # Initialize session state
    initialize_session_state()
    
    # Load custom styling
    load_custom_css()
    
    # Render sidebar
    render_sidebar()
    
    # Main header
    st.markdown("""
    <div class="main-header">
        <h1 style="margin:0; font-size: 2.5rem;">🔧 鋼板切断最適化システム</h1>
        <p style="margin:0.5rem 0 0 0; font-size: 1.1rem; opacity: 0.9;">
            材質ごとに最適化し、単純なケースは数式計算を優先します
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Welcome message and system status
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        st.markdown("### システム概要")
        st.markdown("""
        968×712 パネル（1シート4枚）のような単純なケースは **数式計算** を優先し、
        必要な場合のみ複雑なアルゴリズムを使用します。
        
        **主な特長:**
        - ✅ 材質ごとの個別処理（混在なし）
        - ✅ 単純なケースは数式で計算
        - ✅ 効率しきい値による評価
        """)
    
    with col2:
        st.markdown('<div class="metric-container">', unsafe_allow_html=True)
        st.metric(
            label="🎯 最適化方式", 
            value="自動選択",
            help="数式計算と複雑なアルゴリズムを自動で使い分けます"
        )
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col3:
        st.markdown('<div class="metric-container">', unsafe_allow_html=True)
        st.metric(
            label="🏭 材質の扱い", 
            value="個別処理",
            help="材質ごとに個別に処理します（混在なし）"
        )
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Navigation instructions
    st.markdown("---")
    st.markdown("### 📋 使い方")
    
    nav_col1, nav_col2, nav_col3 = st.columns(3)
    
    with nav_col1:
        st.markdown("""
        #### 1️⃣ パネル入力
        **パネル入力** ページで行うこと:
        - パネルを手入力、またはCSVから取り込み
        - 材質と板厚を設定
        - 切断パラメータを設定
        """)
    
    with nav_col2:
        st.markdown("""
        #### 2️⃣ 最適化
        **最適化** ページで行うこと:
        - 材質バッチを確認
        - 最適化を実行
        - 処理状況を確認
        """)
        
    with nav_col3:
        st.markdown("""
        #### 3️⃣ 結果
        **結果** ページで確認できること:
        - 切断レイアウトの表示
        - 材質別の効率分析
        - 切断指示のエクスポート
        """)
    
    # Demo section
    if st.button("🚀 968×712 デモを実行", type="primary", help="968×712 のサンプルケースを実行します"):
        run_demo()

def run_demo():
    """Run the 968x712 demo case"""
    with st.spinner("968×712 デモの最適化を実行中..."):
        try:
            # Import and run the demo
            from models.core_models import Panel
            from processing.phase1_individual import IndividualMaterialProcessor
            
            # Create the user's test case
            demo_panel = Panel(
                id="demo_968x712",
                width=968,
                height=712,
                quantity=12,
                material="SGCC", 
                thickness=6.0
            )
            
            # Process using new system
            processor = IndividualMaterialProcessor()
            result = processor.process_all_materials([demo_panel])
            
            # Display results
            all_batches = result.high_efficiency_results + result.low_efficiency_results
            if all_batches:
                batch = all_batches[0]
                
                st.success("✅ デモが完了しました")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("アルゴリズム", batch.algorithm_used)
                
                with col2:  
                    st.metric("効率", f"{batch.efficiency:.1%}")
                
                with col3:
                    st.metric("使用シート数", batch.total_sheets_used)
                
                with col4:
                    panels_per_sheet = len(batch.placement_results[0].panels) if batch.placement_results else 0
                    st.metric("パネル数/シート", panels_per_sheet)
                
                if batch.placement_results:
                    st.markdown("**1枚目のシートの配置:**")
                    for i, panel in enumerate(batch.placement_results[0].panels[:4]):  # Show first 4
                        st.text(f"パネル {i+1}: 位置 ({panel.x:.0f}, {panel.y:.0f}) サイズ {panel.actual_width:.0f}×{panel.actual_height:.0f}mm")
                
                if panels_per_sheet == 4:
                    st.success("🎯 想定どおり、1シートあたり4枚を配置できました")
                else:
                    st.warning(f"⚠️ 1シートあたり {panels_per_sheet} 枚でした（想定: 4枚）")
                    
        except Exception as e:
            st.error(f"デモの実行に失敗しました: {str(e)}")
            st.info("必要なモジュールが利用できるか確認してください。")

def load_japanese_font():
    """
    Load Noto Sans JP for every page (the font stack itself is set in .streamlit/config.toml).

    Without network access the import simply fails and the OS fonts listed
    after it in the config are used.
    """
    st.html("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@400;500;600;700&display=swap');
    </style>
    """)

def main():
    """
    Entrypoint: route between the home page and the page files under views/

    The directory is deliberately not called pages/: Streamlit auto-discovers a
    pages/ directory, and a page URL opened directly on a freshly started server
    would then show the file names instead of the titles below.
    """
    load_japanese_font()

    pages = [
        st.Page(home, title="ホーム", icon="🏠", default=True),
        st.Page("views/01_🔧_Panel_Input.py", title="パネル入力", icon="🔧"),
        st.Page("views/04_📦_Materials.py", title="材料管理", icon="📦"),
        st.Page("views/02_🎯_Optimization.py", title="最適化", icon="🎯"),
        st.Page("views/03_📊_Results.py", title="結果", icon="📊"),
        st.Page("views/03_📋_PI_Code_Manager.py", title="PIコード管理", icon="📋"),
    ]
    st.navigation(pages).run()

if __name__ == "__main__":
    main()