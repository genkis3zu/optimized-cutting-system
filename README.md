# 鋼板切断最適化システム / Steel Cutting Optimization System

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/streamlit-1.69-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

ギロチンカット制約下での2Dビンパッキング最適化による鋼板切断システム。材料効率向上と作業時間短縮を実現します。

*A steel cutting optimization system using 2D bin packing with guillotine cut constraints to improve material efficiency and reduce working time.*

## 🎯 システム概要 / System Overview

鋼板パネルの板取りを材料ごとに計算し、結果を表と切断レイアウトで表示する Streamlit アプリです。画面は日本語です。

- **パネル入力**: Excel のように編集できる表での手入力、CSV/TSV/テキストファイルの読み込み。本番形式（製造番号・PI・W・H・数量・色・板厚 の見出し付き）は列名で読み取ります
- **PIコード展開**: PIコードから完成寸法を展開寸法に変換（`data/materials.db`）。展開寸法 = 完成寸法 + PIコードのW/H加算値
- **材料管理**: 登録材料（母材）を Excel のような表で管理。「使用」にチェックした材料が板取りの候補になります
- **色と材質の対応**: 注文の「色」と材料の「材質」が違う名前のとき（例: 色 KWN-20 は材質 SE/E8 から取る）、対応表に登録しておくと自動で材質を設定します
- **最適化**: 材質・板厚ごとに、一致する登録材料から母材を選んで板取り。使う材料、アルゴリズム（自動 / サイズ別グリッド / 棚方式）、母材の選び方（歩留まり優先 / 枚数優先）を選べます
- **残材の再利用**: グリッドで並べたあとのシートの余りに、他のサイズのパネルを入れます（オン/オフ可）。使われずに残った残材は、寸法つきで表と図に表示します
- **結果表示**: 板取り表（使用材料の集計・パネル別・シート別・未使用の残材、CSV保存可）、Plotly による切断レイアウト図、JSON/CSV/テキストでの出力
- **PIコード参照**: PIコードの検索・一覧・統計

### 🏗️ 構成 / Structure

```
optimized-cutting-system/
├── streamlit_app/               # Streamlit アプリ本体
│   ├── app.py                   # エントリーポイント
│   ├── views/                   # パネル入力 / 材料管理 / 最適化 / 結果 / PIコード管理
│   ├── components/sidebar.py    # サイドバー
│   └── utils/session_manager.py # セッション状態
├── models/                      # データモデル（Panel, SteelSheet, バッチ, DB）
├── processing/                  # 入力ファイルの解析、寸法展開、材料別処理のワークフロー
├── core/
│   ├── batch_optimizer.py       # 板取りアルゴリズム（アプリが使用）
│   └── *.py                     # 旧データ層（パーサー・在庫/PI管理）。アプリからは未使用
├── data/                        # SQLite データベース（材料表・PIコード）
├── .streamlit/config.toml       # 表示設定（日本語フォント）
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

1. **パネル入力**: 表に入力するか、ファイルを読み込んで「全パネルを追加」
2. **材料管理**: 登録材料の表を確認・編集し、板取りに使う材料に「使用」チェックを入れて保存。色の名前が材質と違う場合は「色と材質の対応」に登録
3. **最適化**: 「材料の選定」で今回使う材料を確認し、「最適化実行」でアルゴリズムと母材の選び方を選んで開始
4. **結果**: 「板取り表」でどの材料を何枚使うかを確認（CSV保存可）、「切断レイアウト」で配置図を確認
5. **PIコード管理**: PIコードと展開寸法を参照

## ⚠️ 既知の制限 / Known Limitations

- 入力ファイルの「色」は、材料管理の「色と材質の対応」表か、材料表の材質名（KW-90 と KW90 は同じ扱い）で材質に置き換えます。どちらにもない色は、そのままの名前の材質として扱います（一致する登録材料がないため、対応表への追加が必要です）
- 色が空欄の行は材質「未指定」になります。パネル入力の表で材質を入れてください
- 一致する登録材料がない材質は、サイドバーのシートテンプレート（既定 1500×3100mm）で計算します
- 残材の再利用は、同じ最適化の中で、同じ材質・板厚のパネルに対して行います。前回までの残材を在庫として持ち越す仕組みはありません（残った残材は「未使用の残材」表で寸法を確認し、必要なら材料管理に登録してください）
- 材料DBに未登録のPIコードは展開されず、完成寸法のまま計算します（画面に警告を表示）
- サイドバーの安全マージン・最低効率しきい値は、まだ最適化計算に反映されません
- `data/materials.db` は Git で管理されています。材料管理ページで保存すると、このファイルに差分が出ます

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