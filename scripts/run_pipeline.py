"""End-to-end pipeline runner with real BDD100K data."""

from __future__ import annotations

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
    insert_run,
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


def main():
    print("=== PerceptionGuard End-to-End Pipeline ===\n")

    metadata = load_metadata()
    print(f"Loaded {len(metadata)} images with metadata")

    coverage = compute_coverage(metadata)
    save_coverage_table(coverage, COVERAGE_CSV)
    summary = coverage_summary(coverage)
    print(f"Coverage: {summary}")

    suite = curate_test_suite(metadata, IMAGES_DIR, target_per_bucket=5)
    manifest = build_manifest(suite)
    save_manifest(manifest, MANIFEST_JSON)
    print(f"Test suite: {len(suite)} images across {len(manifest['buckets'])} buckets")

    gt_map = load_ground_truth_map()
    print(f"Loaded ground truth for {len(gt_map)} images")

    print("\nLoading YOLOv8n model...")
    model = load_model(DATA_DIR / "yolov8n.pt")

    print(f"Running inference on {len(suite)} images...")
    image_paths = suite["image_path"].tolist()
    predictions = run_inference(model, image_paths)

    total_gt_boxes = sum(len(gt_map.get(name, [])) for name in suite["name"])
    print(f"Ground truth: {total_gt_boxes} evaluated boxes across {len(suite)} images")

    scenario_of = {
        str(name): scenario_key(str(weather), str(scene), str(tod))
        for name, weather, scene, tod in zip(
            suite["name"], suite["weather"], suite["scene"], suite["time_of_day"], strict=True
        )
    }
    scores, _ = score_scenarios(predictions, gt_map, scenario_of, skip_undefined=True)
    bucket_metrics = pd.DataFrame(
        [(*key.split("/", 2), value) for key, value in scores.items()],
        columns=["weather", "scene", "time_of_day", "mean_ap"],
    )
    print(f"\nPer-bucket {METRIC_NAME}:")
    print(bucket_metrics.to_string(index=False))

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = init_db(DB_PATH)
    baseline = get_baseline(conn)

    if bucket_metrics.empty:
        print("Warning: no bucket metrics to store")
        conn.close()
        return

    results = compare_against_baseline(bucket_metrics, baseline)
    verdict = overall_verdict(results)
    print(f"\nOverall verdict: {verdict}")

    for _, row in results.iterrows():
        insert_run(
            conn,
            commit_sha="local-run",
            weather=row["weather"],
            scene=row["scene"],
            time_of_day=row["time_of_day"],
            mean_ap=row["mean_ap"],
            verdict=row["verdict"],
        )
    conn.close()

    print(f"\nResults stored in {DB_PATH}")
    print("Run `streamlit run src/app.py` to view the dashboard")


if __name__ == "__main__":
    main()
