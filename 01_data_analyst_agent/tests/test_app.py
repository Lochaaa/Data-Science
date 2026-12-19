"""Smoke test for the web UI: the page loads and renders a finished run (no Ollama needed)."""
import json
from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_loads_without_errors():
    at = st_testing.AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("Data Analyst Agent" in t.value for t in at.title)
