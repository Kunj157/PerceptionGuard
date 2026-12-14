"""Local end-to-end run: coverage, test suite, inference, per-scenario mAP, history.

Needs the data from `python scripts/download_data.py`. Results go to
data/metrics.db for the dashboard. This compares with the previous local run;
the CI gate compares with the committed ci/baseline.json instead.

Usage:
    python scripts/run_pipeline.py [--commit-sha SHA]
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.bdd_data import ground_truth_map, load_samples, scenario_key
from src.coverage_analyzer import compute_coverage, coverage_summary, save_coverage_table
from src.eval_harness import METRIC_NAME, score_scenarios
from src.inference import load_model, run_inference
from src.regression_checker import (
    compare_against_baseline,
    get_baseline,
    init_db,
    insert_results,
    overall_verdict,
)
from src.test_suite import build_manifest, curate_test_suite, save_manifest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
METADATA_CSV = DATA_DIR / "metadata.csv"
IMAGES_DIR = DATA_DIR / "bdd100k_raw" / "data"
SAMPLES_JSON = DATA_DIR / "bdd100k_raw" / "samples.json"
DB_PATH = DATA_DIR / "metrics.db"
COVERAGE_CSV = DATA_DIR / "coverage.csv"
MANIFEST_JSON = DATA_DIR / "test_suite.json"


def load_metadata() -> pd.DataFrame:
    df = pd.read_csv(METADATA_CSV)
    df = df.rename(columns={"filename": "name", "timeofday": "time_of_day"})
    df["weather"] = df["weather"].replace({"undefined": "unknown"})
    df["time_of_day"] = df["time_of_day"].replace({"daytime": "day", "undefined": "unknown"})
    df["scene"] = df["scene"].replace({"undefined": "unknown"})
    df["image_path"] = df["filepath"]
    return df


def load_ground_truth_map() -> dict[str, list[dict]]:
    return ground_truth_map(load_samples(SAMPLES_JSON))


log = logging.getLogger("pipeline")


def current_commit() -> str:
    try:
        out = subprocess.run(  # noqa: S603 - fixed command, no user input
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "local-run"


def check_inputs() -> None:
    missing = [p for p in (METADATA_CSV, SAMPLES_JSON, IMAGES_DIR) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {', '.join(str(p) for p in missing)}. "
            "Run `python scripts/download_data.py` first."
        )


def run(commit_sha: str) -> str:
    check_inputs()
    metadata = load_metadata()
    log.info("Loaded %d images with metadata", len(metadata))

    coverage = compute_coverage(metadata)
    save_coverage_table(coverage, COVERAGE_CSV)
    log.info("Coverage: %s", coverage_summary(coverage))

    suite = curate_test_suite(metadata, IMAGES_DIR, target_per_bucket=5)
    manifest = build_manifest(suite)
    save_manifest(manifest, MANIFEST_JSON)
    log.info("Test suite: %d images across %d buckets", len(suite), len(manifest["buckets"]))

    gt_map = load_ground_truth_map()
    model = load_model(DATA_DIR / "yolov8n.pt")
    log.info("Running inference on %d images", len(suite))
    predictions = run_inference(model, suite["image_path"].tolist())

    scenario_of = {
        str(name): scenario_key(str(weather), str(scene), str(tod))
        for name, weather, scene, tod in zip(
            suite["name"], suite["weather"], suite["scene"], suite["time_of_day"], strict=True
        )
    }
    scores, _ = score_scenarios(predictions, gt_map, scenario_of, skip_undefined=True)
    if not scores:
        raise RuntimeError("No scenario has ground truth of an evaluated class.")
    bucket_metrics = pd.DataFrame(
        [(*key.split("/", 2), value) for key, value in scores.items()],
        columns=["weather", "scene", "time_of_day", "mean_ap"],
    )
    log.info("Per-bucket %s:\n%s", METRIC_NAME, bucket_metrics.to_string(index=False))

    conn = init_db(DB_PATH)
    try:
        results = compare_against_baseline(bucket_metrics, get_baseline(conn))
        insert_results(conn, commit_sha, results)
    finally:
        conn.close()
    verdict = overall_verdict(results)
    log.info("Verdict against the previous local run: %s", verdict)
    log.info("Stored in %s. Run `streamlit run src/app.py` to view.", DB_PATH)
    return verdict


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the local evaluation pipeline")
    parser.add_argument("--commit-sha", default=None, help="Label for this run (default: git HEAD)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        run(args.commit_sha or current_commit())
    except (FileNotFoundError, RuntimeError) as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
