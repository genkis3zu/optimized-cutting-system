# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Steel Cutting Optimization System - A Streamlit-based application for optimizing steel panel cutting operations with guillotine cut constraints. The system minimizes material waste while respecting real-world manufacturing constraints.

## Language

Japanese is the base language: user-visible text in the app (labels, messages, exported documents) and
commit messages / pull request descriptions are written in Japanese. Identifiers, session-state keys and
file names stay in English. The font stack for Japanese text is set in `.streamlit/config.toml`
(Noto Sans JP, loaded in `app.py`, with OS fonts as fallback).

## Development Commands

### Setup and Installation
```bash
# Create virtual environment
python -m venv venv

# Activate environment (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Application
```bash
# Run Streamlit app (from the repository root: data/materials.db is opened by relative path)
streamlit run streamlit_app/app.py

# Run with custom port
streamlit run streamlit_app/app.py --server.port 8080

# Development mode with auto-reload
streamlit run streamlit_app/app.py --server.runOnSave true
```

### Testing
```bash
# Run all tests
python -m pytest tests/

# Run specific test file (smoke test: every page renders, main buttons work)
python -m pytest tests/test_streamlit_app_smoke.py -v

# Run with coverage
python -m pytest tests/ --cov=core --cov=models --cov=processing --cov-report=html
```

### Code Quality
```bash
# Run linting
python -m pylint core/ models/ processing/ streamlit_app/

# Format code
python -m black core/ models/ processing/ streamlit_app/ tests/

# Type checking
python -m mypy core/ models/ processing/
```

## Architecture Overview

### Core Algorithm Components

The system implements multiple 2D bin packing algorithms with guillotine cut constraints:

1. **Guillotine Cut Constraint**: All cuts must go from edge to edge (no L-shaped cuts)
2. **Material Blocks**: Panels grouped by material type for batch processing
3. **Cutting Order**: Top-to-bottom processing within each material block

### Critical Business Constraints

- **Panel Size Limits**:
  - Minimum: 50mm × 50mm
  - Maximum Width: 1500mm
  - Maximum Height: 3100mm
- **Standard Sheet Size**: 1500mm × 3100mm (the fallback template; real stock sizes come from the material table)
- **Kerf (Cut Width)**: set in the sidebar (default 3mm) and left between panels; `IntegratedProcessor` defaults to 0 when used without the UI
- **PI code expansion**: cutting size = finished size + the PI code's W/H expansion. Plaster (プラスタ) and back plate (裏板) offsets belong to separate parts and are not added (checked against `sample_data/output.txt` by `tests/test_pi_expansion.py`)

### Module Responsibilities

- **streamlit_app/**: The Streamlit application
  - `app.py`: Entry point (home page)
  - `views/`: Panel Input, Materials, Optimization, Results, PI Code Manager (registered in `app.py` via `st.navigation`; not named `pages/` so Streamlit does not auto-discover them)
  - `components/sidebar.py`: Sidebar (settings, sheet templates, quick actions)
  - `utils/session_manager.py`: Session state helpers
  - `utils/material_tables.py`: Validation of the Materials page's tables (no Streamlit calls, unit-tested)

- **models/**: Dataclasses used by the app
  - `core_models.py`: Panel, SteelSheet, PlacedPanel, PlacementResult
  - `batch_models.py`: MaterialBatch, ProcessingResult, BatchOptimizationResult
  - `database_models.py`: MaterialDatabase (SQLite: materials and PI codes)

- **processing/**: Workflow
  - `input_parser.py`: Panel input files → rows. Header files are read by column name (production export: 製造番号 / PI / W / H / 数量 / 色 / 板厚 / NCNO), others by position
  - `dimension_processor.py`: PI code lookup and dimension expansion
  - `phase1_individual.py`: Groups panels by material/thickness, picks the matching registered stock sheets and optimizes each group
  - `integrated_processor.py`: Input → expansion → optimization pipeline

- **core/**:
  - `batch_optimizer.py`: Placement algorithms used by the app
  - `models.py`, `text_parser.py`, `material_manager.py`, `pi_manager.py`, `database_manager.py`,
    `persistence_adapter.py`, `result_formatter.py`: older data layer, not used by the app

### Placement Algorithms

Chosen on the Optimization page (`core/batch_optimizer.py`):

- **grid** (サイズ別グリッド): each panel size laid out as a grid. With `reuse_offcuts` (残材の再利用, default on) what the grid leaves of a sheet — the strip beside it, the strip beyond it, the end of an incomplete last row — is filled with other sizes, each again as a grid in the corner of the free rectangle (`SheetFill`). Leftovers are always split by edge-to-edge cuts, so the sheet stays guillotine-cuttable
- **shelf** (棚方式): mixed sizes in rows, largest first (guillotine-compatible)
- **auto** (自動): runs both and keeps the result with fewer unplaced panels, then higher efficiency, then fewer sheets

### Stock Sheets (登録材料)

- Stock sheets live in the `materials` table of `data/materials.db` (edited on the Materials page). Rows with `enabled = 1` are candidates.
- A material batch is cut from the candidates whose material and thickness match the panels (names compared loosely: KW-90 = KW90). Without a match the sidebar's sheet template is used (default 1500×3100).
- For every new sheet the optimizer tries each candidate (including the offcut fill) and keeps the best one: least waste (歩留まり優先) or most panels (枚数優先).
- `PlacedPanel.from_offcut` marks pieces cut from an offcut; `PlacementResult.offcuts` lists the unused rectangles (both sides ≥ 50mm) left on a sheet.
- Orders name a colour (色), not a material. `material_aliases` in `data/materials.db` (edited on the Materials page, 色と材質の対応) maps a colour to the material it is cut from, e.g. KWN-20 → SE/E8. `processing.input_parser.resolve_material` applies it; the panel keeps the colour in `Panel.color` and `Panel.material` is the stock material.
- Tests must not write to `data/materials.db`: the smoke tests run the app against a temporary copy.

### Data Flow

1. **Input**: Text data or manual panel entry → Parser → Panel objects
2. **Processing**: Panels → Optimizer (with material grouping) → Placement
3. **Output**: PlacementResult → Visualization + Work Instructions + Reports

### State Management

Use Streamlit's session state for:
- Current panel list
- Optimization results
- User preferences
- Cutting plan history

### Key Implementation Considerations

- **Material Grouping**: Always process panels by material type first
- **Rotation Logic**: Check `allow_rotation` flag before rotating panels
- **Efficiency Calculation**: `(used_area / total_sheet_area) * 100`
- **Work Instructions**: Must include safety notes and quality checkpoints

## Performance Targets

- Small batches (≤20 panels): < 1 second
- Medium batches (≤50 panels): < 5 seconds
- Large batches (≤100 panels): < 30 seconds

## Text Data Parser Formats

The system should support multiple input formats:
- CSV: `id,width,height,quantity,material,thickness`
- Tab-delimited: Copy-paste from Excel
- JSON: Structured panel data
- Custom text: Flexible parsing with configurable delimiters