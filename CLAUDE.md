# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Steel Cutting Optimization System: optimizes steel panel cutting with guillotine cut constraints, choosing stock sheet sizes per material to minimize waste.

**The project is being rebuilt in Rust.** New work goes into the Cargo workspace under `crates/`. The Python/Streamlit code (`app.py`, `pages/`, `streamlit_app/`, `core/`, `cutting/`, `ui/`, `tests/` …) is kept for reference only and is broken: its last commit deleted `core/optimizer.py` and `core/algorithms/`, so most of it no longer imports.

## Rust Workspace

```bash
# Core + CLI (the workspace default members)
cargo build --release
cargo test

# Everything, including the desktop app (needs libwebkit2gtk-4.1-dev, libgtk-3-dev on Linux)
cargo test --workspace
cargo clippy --workspace --all-targets
cargo fmt --all

# Desktop app: the binary runs as is, the ui/ folder is embedded at build time
cargo build -p cutopt-desktop --release

# CLI on the sample order with the real master data
./target/release/cutopt sample_data/input.txt --pi data/pi_codes.json \
  --inventory config/material_inventory.json --mapping config/material_mapping.json \
  --html out/report.html
```

- `crates/cutopt-core`: library with no file or network I/O (text in, data out)
  - `parse.rs`: panel lists from shop TSV (Japanese headers), CSV, JSON
  - `catalog.rs`: PI codes (blank expansion), material aliases, stock inventory, read from the existing JSON files in `data/` and `config/`. `MaterialMap` is the 色と材質の対応 table: other spellings of a material and colours cut from a material with another name (`KWN-20` → `SECC`); it keeps its pairs for editing and writes the master JSON. `Inventory` also reads and writes the material table as CSV/TSV and writes the master JSON. Stock rows have an `enabled` flag; unticked rows are never cut from
  - `guillotine.rs`: single-sheet guillotine packer and `check_layout`, the validity check the tests rely on
  - `optimize.rs`: material blocks, stock size selection and the algorithm choice (`Algorithm`: auto / ffd / bfd / blf). Auto searches every plan and also runs the three fixed ones, so it is never worse than them. `StockChoice` says which stock size is cut next: least waste (`yield`, the default) or most pieces (`pieces`, fewer sheets). Every sheet lists its unused remainders in `SheetLayout::offcuts` (both edges ≥ 50 mm)
  - `remnant.rs`: the remnant stock (残材在庫). `RemnantStock::carry_over` applies a confirmed plan: remnants the plan cut from (sheets with `StockSheet::remnant`, named by number in `code`) leave the stock, the offcuts chosen from `offcut_groups` enter it. `Settings::remnants` (`RemnantUse`: first / compare / off) says how a plan uses the stock; with `first`, a remnant that takes at least one piece is cut before any new sheet
  - `report.rs`: console summary, per-panel TSV, unused-offcut table and TSV (未使用の残材), HTML report with SVG sheet drawings (offcuts drawn dashed). `report_body` is the fragment the desktop app shows; its CSS is scoped to `.report`
  - `text.rs`: full-width folding and `decode` (UTF-8 / UTF-16 / Shift_JIS)
- `crates/cutopt-cli`: the `cutopt` binary
- `crates/cutopt-desktop`: Tauri 2 desktop app
  - `src/app.rs`, `src/master.rs`: command logic without Tauri types, unit tested. Master files are looked for in the user's folder, then in the app data folder (edits made in the app), then built in. The remnant stock (`remnants.json`) has no built-in copy. A result is confirmed once (`confirm_plan`); a confirmed result is a record and the window no longer recomputes it when settings or tables change
  - `src/main.rs`: thin `#[tauri::command]` wrappers and the OS file dialogs
  - `ui/`: plain HTML/CSS/JS, no bundler or npm step. The materials tab is a spreadsheet-like grid (edit, sort, filter, paste from Excel, undo) that saves on every change. The 色と材質 tab edits the material name table the same way (saved to `material_mapping.json`), the 残材 tab the remnant stock. BIZ UDPGothic is bundled in `ui/fonts/` so Japanese text looks the same on every PC. App classes are prefixed `app-`; text from the backend goes in with `textContent`, only the report fragment (escaped in Rust) is set as HTML
  - `e2e/`: `run.sh` drives the release build through `tauri-driver` on Xvfb. Rebuild the app first: the UI is embedded at compile time, and cargo does not always notice changes under `ui/` (touch `src/main.rs`)

A finished panel has to fit a 1500 × 3100 sheet one way round: `Panel::validate` accepts a 1932 × 171 strip when the panel may be turned. Blank size = finished size + the PI code's W/H expansion, nothing else; `tests/sample_data.rs` checks this against the shop's own `sample_data/output.txt`.

Material blocks are (material, thickness); sheets never mix blocks. Every layout must pass `check_layout`. User-facing text, commit messages and pull request text are Japanese. Data the user manages or reviews (materials, panels, results) is shown as tables with CSV/TSV export; drawings are a supplement.

The sections below describe the legacy Python version. The business constraints in them still apply.

## Development Commands (legacy Python)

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
# Run Streamlit app
streamlit run app.py

# Run with custom port
streamlit run app.py --server.port 8080

# Development mode with auto-reload
streamlit run app.py --server.runOnSave true
```

### Testing
```bash
# Run all tests
python -m pytest tests/

# Run specific test file
python -m pytest tests/test_optimizer.py -v

# Run with coverage
python -m pytest tests/ --cov=core --cov=cutting --cov-report=html
```

### Code Quality
```bash
# Run linting
python -m pylint core/ cutting/ ui/

# Format code
python -m black core/ cutting/ ui/ tests/

# Type checking
python -m mypy core/ cutting/ ui/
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
- **Standard Sheet Size**: 1500mm × 3100mm
- **Kerf (Cut Width)**: 3-5mm must be considered in calculations

### Module Responsibilities

- **core/**: Contains optimization algorithms and data models
  - `optimizer.py`: Algorithm selection and orchestration
  - `guillotine.py`: Guillotine-specific packing logic
  - `models.py`: Panel, SteelSheet, PlacementResult dataclasses
  - `text_parser.py`: Parses various text formats to Panel objects

- **cutting/**: Work instruction generation
  - `instruction.py`: Generates step-by-step cutting instructions
  - `sequence.py`: Optimizes cutting order for efficiency
  - `validator.py`: Validates size constraints and feasibility

- **ui/**: Streamlit interface components
  - `visualizer.py`: 2D visualization of cutting plans
  - `work_instruction_ui.py`: Displays cutting instructions
  - `components.py`: Reusable UI components

### Algorithm Implementation Priority

1. **First Fit Decreasing (FFD)**: Fast, baseline implementation
2. **Best Fit Decreasing (BFD)**: Better efficiency, moderate speed
3. **Bottom-Left-Fill (BLF)**: Optimized for guillotine constraints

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