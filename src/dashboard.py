from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd


def get_runs(db_path: Path) -> pd.DataFrame:
    """Load all runs from the metrics database."""
    if not db_path.exists():
        return pd.DataFrame()
    conn = sqlite3.connect(str(db_path))
    df = pd.read_sql_query("SELECT * FROM runs ORDER BY timestamp", conn)
    conn.close()
    return df


def get_latest_run(db_path: Path) -> pd.DataFrame:
    """Load the most recent run's results (all buckets from latest batch)."""
    df = get_runs(db_path)
    if df.empty:
        return df
    if df["commit_sha"].nunique() == 1:
        return df.copy()
    latest_commit = df["commit_sha"].iloc[-1]
    return df[df["commit_sha"] == latest_commit].copy()


def get_coverage_data(data_dir: Path) -> pd.DataFrame:
    """Load coverage table from CSV."""
    coverage_path = data_dir / "coverage.csv"
    if not coverage_path.exists():
        return pd.DataFrame()
    return pd.read_csv(coverage_path)


VERDICT_ORDER = ("critical", "warning", "pass")


def worst_verdict(verdicts: pd.Series) -> str:
    """Return the most severe verdict in the series, or "unknown"."""
    present = set(verdicts.astype(str))
    return next((v for v in VERDICT_ORDER if v in present), "unknown")


def get_stats(
    runs_df: pd.DataFrame, coverage_df: pd.DataFrame, latest_run: pd.DataFrame | None = None
) -> dict:
    """Compute KPI statistics for the dashboard from the latest run."""
    if runs_df.empty:
        return {
            "total_images": 0,
            "total_buckets": 0,
            "avg_map": 0.0,
            "coverage_gaps": 0,
            "verdict": "unknown",
        }
    latest = latest_run if latest_run is not None else runs_df
    has_coverage = not coverage_df.empty
    return {
        "total_images": int(coverage_df["count"].sum()) if has_coverage else 0,
        "total_buckets": len(latest.groupby(["weather", "scene", "time_of_day"])),
        "avg_map": float(latest["mean_ap"].mean()),
        "coverage_gaps": (
            int(coverage_df["status"].isin(["critical", "low"]).sum()) if has_coverage else 0
        ),
        "verdict": worst_verdict(latest["verdict"]),
    }


def get_bucket_summary(latest_run: pd.DataFrame) -> pd.DataFrame:
    """Get a clean summary of the latest run's bucket results."""
    if latest_run.empty:
        return pd.DataFrame()
    cols = ["weather", "scene", "time_of_day", "mean_ap", "verdict"]
    available = [c for c in cols if c in latest_run.columns]
    return latest_run[available].copy()


def build_accuracy_table(runs_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot runs into a timestamp x scenario matrix of mAP values."""
    if runs_df.empty:
        return runs_df
    runs_df = runs_df.copy()
    runs_df["scenario"] = (
        runs_df["weather"] + " / " + runs_df["scene"] + " / " + runs_df["time_of_day"]
    )
    pivot = runs_df.pivot_table(
        index="timestamp", columns="scenario", values="mean_ap", aggfunc="first"
    )
    return pivot


def build_coverage_heatmap(run_df: pd.DataFrame) -> pd.DataFrame:
    """Build a weather x scene matrix of mean AP for one run (mean over time of day)."""
    if run_df.empty:
        return run_df
    return run_df.pivot_table(index="weather", columns="scene", values="mean_ap", aggfunc="mean")
