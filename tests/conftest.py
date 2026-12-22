"""Shared pytest setup: make the project and the Streamlit app importable."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = PROJECT_ROOT / "streamlit_app"

# `streamlit run streamlit_app/app.py` puts the app directory on sys.path, which
# is how the pages resolve `utils` and `components`; mirror that for tests.
for path in (PROJECT_ROOT, APP_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
