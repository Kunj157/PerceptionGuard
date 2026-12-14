"""Smoke tests: the Streamlit dashboard renders without exceptions."""

from pathlib import Path

import pandas as pd
import pytest

from src.regression_checker import init_db, insert_run

st_testing = pytest.importorskip("streamlit.testing.v1")
APP = str(Path(__file__).resolve().parent.parent / "src" / "app.py")


def run_app(data_dir: Path, monkeypatch):
    monkeypatch.setenv("PERCEPTIONGUARD_DATA_DIR", str(data_dir))
    return st_testing.AppTest.from_file(APP, default_timeout=30).run()


def test_app_without_database_shows_warning(tmp_path, monkeypatch):
    at = run_app(tmp_path, monkeypatch)
    assert not at.exception
    assert "No metrics database found" in at.warning[0].value


def test_app_renders_all_tabs_with_data(tmp_path, monkeypatch):
    conn = init_db(tmp_path / "metrics.db")
    insert_run(conn, "abc", "clear", "highway", "day", 0.30, "pass")
    insert_run(conn, "abc", "rainy", "city street", "night", 0.20, "warning")
    conn.close()
    pd.DataFrame(
        {
            "weather": ["clear", "rainy"],
            "scene": ["highway", "city street"],
            "time_of_day": ["day", "night"],
            "count": [40, 3],
            "status": ["adequate", "critical"],
        }
    ).to_csv(tmp_path / "coverage.csv", index=False)

    at = run_app(tmp_path, monkeypatch)
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Total Images"] == "43"
    assert "WARNING" in metrics["Overall Verdict"]
    for tab in ("Coverage", "Details", "Overview"):
        at.sidebar.radio[0].set_value(tab).run()
        assert not at.exception, tab
