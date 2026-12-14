from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from src.gate import CRITICAL_DROP, WARNING_DROP, classify, relative_drop

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    commit_sha TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    weather TEXT NOT NULL,
    scene TEXT NOT NULL,
    time_of_day TEXT NOT NULL,
    mean_ap REAL NOT NULL,
    verdict TEXT NOT NULL
);
"""


def init_db(db_path: Path) -> sqlite3.Connection:
    """Create or open the metrics database and ensure schema exists."""
    conn = sqlite3.connect(str(db_path))
    conn.executescript(SCHEMA)
    return conn


def insert_run(
    conn: sqlite3.Connection,
    commit_sha: str,
    weather: str,
    scene: str,
    time_of_day: str,
    mean_ap: float,
    verdict: str,
    timestamp: str | None = None,
) -> None:
    """Insert a single scenario bucket result into the runs table."""
    ts = timestamp or datetime.now(UTC).isoformat()
    conn.execute(
        "INSERT INTO runs (commit_sha, timestamp, weather, scene, time_of_day, mean_ap, verdict) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (commit_sha, ts, weather, scene, time_of_day, mean_ap, verdict),
    )
    conn.commit()


def insert_results(conn: sqlite3.Connection, commit_sha: str, results: pd.DataFrame) -> None:
    """Store all buckets of one run with one shared timestamp."""
    ts = datetime.now(UTC).isoformat()
    for row in results.itertuples():
        insert_run(
            conn,
            commit_sha,
            str(row.weather),
            str(row.scene),
            str(row.time_of_day),
            float(row.mean_ap),  # type: ignore[arg-type]
            str(row.verdict),
            timestamp=ts,
        )


def get_baseline(conn: sqlite3.Connection) -> pd.DataFrame | None:
    """Get the most recent run's results as baseline.

    Returns None if no prior runs exist.
    """
    df = pd.read_sql_query("SELECT * FROM runs ORDER BY timestamp DESC", conn)
    if df.empty:
        return None
    latest_ts = df["timestamp"].iloc[0]
    return df[df["timestamp"] == latest_ts].copy()


def compare_against_baseline(
    current: pd.DataFrame,
    baseline: pd.DataFrame | None,
    critical: float = CRITICAL_DROP,
    warning: float = WARNING_DROP,
) -> pd.DataFrame:
    """Compare current results with the previous run and assign verdicts.

    Uses the same rule as the CI gate (src/gate.py): a bucket is critical when
    its mAP drops 10% or more relative to the baseline, warning at 5%.
    This is local history only. The CI gate compares with ci/baseline.json.

    Returns the current metrics plus 'delta_ap' (baseline - current),
    'relative_drop' and 'verdict' columns. Buckets without a baseline pass.
    """
    result = current.copy()
    result["delta_ap"] = 0.0
    result["relative_drop"] = 0.0
    result["verdict"] = "pass"
    if baseline is None:
        return result

    group_cols = ["weather", "scene", "time_of_day"]
    baseline_map = baseline.set_index(group_cols)["mean_ap"].to_dict()
    for idx, row in result.iterrows():
        key = (row["weather"], row["scene"], row["time_of_day"])
        if key not in baseline_map:
            continue
        drop = relative_drop(baseline_map[key], row["mean_ap"])
        result.at[idx, "delta_ap"] = baseline_map[key] - row["mean_ap"]
        result.at[idx, "relative_drop"] = drop
        result.at[idx, "verdict"] = classify(drop, critical, warning)
    return result


def overall_verdict(results: pd.DataFrame) -> str:
    """Return 'pass' unless any bucket is critical or warning."""
    if (results["verdict"] == "critical").any():
        return "critical"
    if (results["verdict"] == "warning").any():
        return "warning"
    return "pass"
