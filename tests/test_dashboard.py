from pathlib import Path

import pandas as pd
import pytest

from src.dashboard import build_accuracy_table, build_coverage_heatmap, get_latest_run, get_runs
from src.regression_checker import init_db, insert_run


def _populate_db(db_path: Path):
    conn = init_db(db_path)
    insert_run(conn, "sha1", "clear", "highway", "day", 0.85, "pass")
    insert_run(conn, "sha1", "rainy", "city street", "night", 0.72, "warning")
    insert_run(conn, "sha2", "clear", "highway", "day", 0.80, "pass")
    conn.close()


def test_get_runs(tmp_path):
    db = tmp_path / "test.db"
    _populate_db(db)
    df = get_runs(db)
    assert len(df) == 3


def test_get_runs_missing_db(tmp_path):
    df = get_runs(tmp_path / "nonexistent.db")
    assert len(df) == 0


def test_get_latest_run(tmp_path):
    db = tmp_path / "test.db"
    _populate_db(db)
    latest = get_latest_run(db)
    assert len(latest) >= 1
    assert "commit_sha" in latest.columns


def test_build_accuracy_table(tmp_path):
    db = tmp_path / "test.db"
    _populate_db(db)
    runs = get_runs(db)
    table = build_accuracy_table(runs)
    assert not table.empty
    assert table.shape[0] >= 1


def test_build_coverage_heatmap(tmp_path):
    db = tmp_path / "test.db"
    _populate_db(db)
    db_sha1_only = tmp_path / "one.db"
    conn = init_db(db_sha1_only)
    insert_run(conn, "sha1", "clear", "highway", "day", 0.85, "pass")
    insert_run(conn, "sha1", "rainy", "city street", "night", 0.72, "warning")
    conn.close()
    heatmap = build_coverage_heatmap(get_latest_run(db_sha1_only))
    # every bucket of the run is in the matrix, not only the last inserted row
    assert heatmap.loc["clear", "highway"] == 0.85
    assert heatmap.loc["rainy", "city street"] == 0.72


def test_build_accuracy_table_empty():
    df = build_accuracy_table(pd.DataFrame())
    assert len(df) == 0


def test_build_coverage_heatmap_empty():
    df = build_coverage_heatmap(pd.DataFrame())
    assert len(df) == 0


def test_get_stats_uses_latest_run_and_worst_verdict(tmp_path):
    from src.dashboard import get_stats

    db = tmp_path / "test.db"
    conn = init_db(db)
    insert_run(conn, "old", "clear", "highway", "day", 0.10, "critical")
    insert_run(conn, "new", "clear", "highway", "day", 0.50, "pass")
    insert_run(conn, "new", "rainy", "city street", "night", 0.30, "warning")
    conn.close()
    coverage = pd.DataFrame({"count": [40, 2], "status": ["adequate", "critical"]})
    stats = get_stats(get_runs(db), coverage, get_latest_run(db))
    assert stats["verdict"] == "warning"
    assert stats["avg_map"] == pytest.approx(0.40)
    assert stats["total_buckets"] == 2
    assert stats["total_images"] == 42
    assert stats["coverage_gaps"] == 1
