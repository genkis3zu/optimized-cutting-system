# 鋼板切断最適化システム / Steel Cutting Optimization System

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/streamlit-1.69-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

ギロチンカット制約下での2Dビンパッキング最適化による鋼板切断システム。材料効率向上と作業時間短縮を実現します。

*A steel cutting optimization system using 2D bin packing with guillotine cut constraints to improve material efficiency and reduce working time.*

## 🎯 システム概要 / System Overview

鋼板パネルの板取りを材料ごとに計算し、切断レイアウトを表示する Streamlit アプリです。

- **パネル入力**: グリッドでの手入力、CSV/TSV/テキストファイルの読み込み
- **PIコード展開**: PIコードから完成寸法を展開寸法に変換（`data/materials.db`）。展開寸法 = 完成寸法 + PIコードのW/H加算値
- **材料別最適化**: 材質・板厚ごとにグループ化し、単一サイズはグリッド計算、混在サイズは棚方式（ギロチンカット可能な配置）で板取り
- **結果表示**: Plotly による切断レイアウト図、材料別の効率、JSON/CSV/テキストでの出力
- **PIコード参照**: PIコードの検索・一覧・統計

### 🏗️ 構成 / Structure

```
optimized-cutting-system/
├── streamlit_app/               # Streamlit アプリ本体
│   ├── app.py                   # エントリーポイント
│   ├── views/                   # パネル入力 / 最適化 / 結果 / PIコード管理
│   ├── components/sidebar.py    # サイドバー
│   └── utils/session_manager.py # セッション状態
├── models/                      # データモデル（Panel, SteelSheet, バッチ, DB）
├── processing/                  # 寸法展開と材料別処理のワークフロー
├── core/
│   ├── batch_optimizer.py       # 板取りアルゴリズム（アプリが使用）
│   └── *.py                     # 旧データ層（パーサー・在庫/PI管理）。アプリからは未使用
├── data/                        # SQLite データベース
├── sample_data/                 # サンプル入出力（input.txt / output.txt / pi.txt / sizaidata.txt）
└── tests/                       # テスト
```

## 🛠️ セットアップ / Setup

### 前提条件 / Prerequisites
- Python 3.11+
- 推奨メモリ: 8GB+
- ブラウザ: Chrome/Edge（最新版）

### インストール / Installation

```bash
# リポジトリのクローン
git clone https://github.com/genkis3zu/optimized-cutting-system.git
cd optimized-cutting-system

# 仮想環境の作成・有効化
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# 依存関係のインストール
pip install -r requirements.txt
```

### 実行 / Running

リポジトリのルートで実行してください（`data/materials.db` を相対パスで開くため）。

```bash
# Streamlitアプリケーションの起動
streamlit run streamlit_app/app.py

# カスタムポートでの起動
streamlit run streamlit_app/app.py --server.port 8080

# 開発モード（自動リロード）
streamlit run streamlit_app/app.py --server.runOnSave true
```

アプリケーションは `http://localhost:8501` で利用可能になります。

## 📖 使用方法 / Usage

1. **Panel Input** でパネルを入力（グリッド入力またはファイル読み込み）し、ワークスペースに追加
2. **Optimization** で材料バッチを確認し、最適化を実行
3. **Results** で切断レイアウトと効率を確認し、結果を出力
4. **PI Code Manager** でPIコードと展開寸法を参照

## ⚠️ 既知の制限 / Known Limitations

- 母材サイズは材料DBの実在庫から自動選択されません。サイドバーのシートテンプレート（既定 1500×3100mm）で計算します
- サイドバーの安全マージン・最低効率しきい値は、まだ最適化計算に反映されません（切断代とシートテンプレートは反映されます）
- パネルの完成寸法は 幅50〜1500mm・高さ50〜3100mm の向き固定で検証します。範囲外の行は取り込まれず、画面に理由を表示します
- `sample_data/input.txt` の本番形式（製造番号・PI・部材名…の列）は、ファイル読み込みでまだ正しく解釈できません

## 🧪 テスト / Testing

```bash
# 全テストの実行
python -m pytest tests/

# アプリのスモークテスト（全ページの表示と主要ボタン）
python -m pytest tests/test_streamlit_app_smoke.py -v

# カバレッジ付きテスト
python -m pytest tests/ --cov=core --cov=models --cov=processing --cov-report=html
```

## 🔧 開発・保守 / Development

```bash
# リンティング
python -m pylint core/ models/ processing/ streamlit_app/

# フォーマッティング
python -m black core/ models/ processing/ streamlit_app/ tests/

# 型チェック
python -m mypy core/ models/ processing/
```

## 📝 ドキュメント / Documentation

- [📋 **プロジェクト仕様書**](docs/steel_cutting_spec.md) - 詳細な技術仕様
- [⚙️ **開発ガイド**](CLAUDE.md) - Claude Code向け開発指針

## 🤝 貢献 / Contributing

1. Forkしてください
2. フィーチャーブランチを作成: `git checkout -b feature/amazing-feature`
3. 変更をコミット: `git commit -m 'Add amazing feature'`
4. ブランチにプッシュ: `git push origin feature/amazing-feature`
5. Pull Requestを作成

## 📄 ライセンス / License

このプロジェクトはMITライセンスの下で公開されています。詳細は [LICENSE](LICENSE) をご覧ください。

## 🆘 サポート / Support

- **Issue報告**: [GitHub Issues](https://github.com/genkis3zu/optimized-cutting-system/issues)
- **機能要求**: [Feature Requests](https://github.com/genkis3zu/optimized-cutting-system/discussions)
- **ドキュメント**: [Wiki](https://github.com/genkis3zu/optimized-cutting-system/wiki)

---

**最終更新**: 2025年1月 | **バージョン**: v1.0.0