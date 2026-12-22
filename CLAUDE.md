# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Steel Cutting Optimization System - A Streamlit-based application for optimizing steel panel cutting operations with guillotine cut constraints. The system minimizes material waste while respecting real-world manufacturing constraints.

## Language

Japanese is the base language: user-visible text in the app (labels, messages, exported documents) and
commit messages / pull request descriptions are written in Japanese. Identifiers, session-state keys and
file names stay in English.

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
- **Standard Sheet Size**: 1500mm × 3100mm
- **Kerf (Cut Width)**: set in the sidebar (default 3mm) and left between panels; `IntegratedProcessor` defaults to 0 when used without the UI
- **PI code expansion**: cutting size = finished size + the PI code's W/H expansion. Plaster (プラスタ) and back plate (裏板) offsets belong to separate parts and are not added (checked against `sample_data/output.txt` by `tests/test_pi_expansion.py`)

### Module Responsibilities

- **streamlit_app/**: The Streamlit application
  - `app.py`: Entry point (home page)
  - `views/`: Panel Input, Optimization, Results, PI Code Manager (registered in `app.py` via `st.navigation`; not named `pages/` so Streamlit does not auto-discover them)
  - `components/sidebar.py`: Sidebar (settings, sheet templates, quick actions)
  - `utils/session_manager.py`: Session state helpers

- **models/**: Dataclasses used by the app
  - `core_models.py`: Panel, SteelSheet, PlacedPanel, PlacementResult
  - `batch_models.py`: MaterialBatch, ProcessingResult, BatchOptimizationResult
  - `database_models.py`: MaterialDatabase (SQLite: materials and PI codes)

- **processing/**: Workflow
  - `dimension_processor.py`: PI code lookup and dimension expansion
  - `phase1_individual.py`: Groups panels by material/thickness and optimizes each group
  - `integrated_processor.py`: Input → expansion → optimization pipeline

- **core/**:
  - `batch_optimizer.py`: Placement algorithms used by the app
  - `models.py`, `text_parser.py`, `material_manager.py`, `pi_manager.py`, `database_manager.py`,
    `persistence_adapter.py`, `result_formatter.py`: older data layer, not used by the app

### Placement Algorithms

- **Simple math**: single panel size per material → grid placement
- **Shelf first-fit**: mixed sizes → rows of panels, sorted by area (guillotine-compatible)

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