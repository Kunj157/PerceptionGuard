from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultralytics import YOLO

from scripts.run_pipeline import (
    build_ground_truth,
    load_ground_truth_map,
    load_metadata,
)
from src.eval_harness import aggregate_bucket_metrics, compute_map_per_bucket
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
MANIFEST_JSON = DATA_DIR / "test_suite.json"


def run_gate(commit_sha: str, output_path: Path) -> dict:
    """Run the full evaluation pipeline and return gate results."""
    metadata = load_metadata()

    suite = curate_test_suite(metadata, IMAGES_DIR, target_per_bucket=5)
    manifest = build_manifest(suite)
    save_manifest(manifest, MANIFEST_JSON)

    gt_map = load_ground_truth_map()

    model = YOLO("yolov8n.pt")
    image_paths = suite["image_path"].tolist()
    from scripts.run_pipeline import run_inference
    predictions = run_inference(model, image_paths)

    gt = build_ground_truth(suite, gt_map)
    image_metrics = compute_map_per_bucket(predictions, gt)
    bucket_metrics = aggregate_bucket_metrics(image_metrics, metadata)

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = init_db(DB_PATH)
    baseline = get_baseline(conn)

    results = compare_against_baseline(bucket_metrics, baseline)
    verdict = overall_verdict(results)
    print(f"Overall verdict: {verdict}")

    for _, row in results.iterrows():
        insert_run(
            conn,
            commit_sha=commit_sha,
            weather=row["weather"],
            scene=row["scene"],
            time_of_day=row["time_of_day"],
            mean_ap=row["mean_ap"],
            verdict=row["verdict"],
        )

    gate_result = {
        "commit_sha": commit_sha,
        "overall": verdict,
        "details": results.to_dict(orient="records"),
    }

    with open(output_path, "w") as f:
        json.dump(gate_result, f, indent=2)

    conn.close()
    return gate_result


def main():
    parser = argparse.ArgumentParser(description="PerceptionGuard CI gate runner")
    parser.add_argument("--commit-sha", required=True, help="Git commit SHA")
    parser.add_argument("--output", default="gate_result.json", help="Output JSON path")
    args = parser.parse_args()

    result = run_gate(args.commit_sha, Path(args.output))
    print(f"Gate result: {result['overall']}")
    sys.exit(0 if result["overall"] != "critical" else 1)


if __name__ == "__main__":
    main()
