"""PerceptionGuard CI gate.

Runs the model on the fixed gate test set, scores every scenario and compares
the scores with the committed baseline (ci/baseline.json).

Exit codes:
    0  pass or warning
    1  at least one scenario dropped 10% or more (regression)
    2  the gate could not decide (missing data, baseline mismatch, crash)

Usage:
    python ci/run_gate.py --commit-sha <sha>            # fetch data, evaluate, compare
    python ci/run_gate.py --fetch-only                  # only download the gate data
    python ci/run_gate.py --update-baseline --commit-sha <sha>
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval_harness import METRIC_NAME, score_scenarios  # noqa: E402
from src.gate import (  # noqa: E402
    EXIT_ERROR,
    GateError,
    build_baseline,
    decide,
    decision_to_dict,
    file_sha256,
    load_baseline,
    render_markdown,
)
from src.gate_set import (  # noqa: E402
    fetch_gate_data,
    load_gate_ground_truth,
    load_gate_set,
    scenario_of,
)
from src.inference import MODEL_SHA256  # noqa: E402

CI_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CI_DIR.parent
GATE_SET = CI_DIR / "gate_set.json"
BASELINE = CI_DIR / "baseline.json"
CACHE_DIR = PROJECT_ROOT / "data" / "gate"
WEIGHTS = CACHE_DIR / "yolov8n.pt"

log = logging.getLogger("gate")


def fingerprint() -> dict[str, str]:
    """Values that must match between the baseline and the current run."""
    return {
        "metric": METRIC_NAME,
        "gate_set_sha256": file_sha256(GATE_SET),
        "model_sha256": MODEL_SHA256,
    }


def evaluate(cache_dir: Path) -> tuple[dict[str, float], dict[str, int]]:
    """Run inference on the gate set and return per-scenario scores and counts."""
    from src.inference import load_model, run_inference

    gate_set = load_gate_set(GATE_SET)
    ground_truth = load_gate_ground_truth(cache_dir)
    image_paths = [str(cache_dir / "data" / img["name"]) for img in gate_set["images"]]
    absent = [p for p in image_paths if not Path(p).exists()]
    if absent:
        raise GateError(f"{len(absent)} gate images are missing, first: {absent[0]}")

    model = load_model(WEIGHTS)
    log.info("Running inference on %d images", len(image_paths))
    predictions = run_inference(model, image_paths)
    return score_scenarios(predictions, ground_truth, scenario_of(gate_set))


def write_github_outputs(overall: str, summary_md: str) -> None:
    """Expose the verdict to later workflow steps and to the job summary."""
    output_file = os.environ.get("GITHUB_OUTPUT")
    if output_file:
        with open(output_file, "a") as f:
            f.write(f"overall={overall}\n")
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a") as f:
            f.write(summary_md)


def run(args: argparse.Namespace) -> int:
    fetch_gate_data(load_gate_set(GATE_SET), args.cache_dir)
    if args.fetch_only:
        return 0

    raw_scores, counts = evaluate(args.cache_dir)
    scores = {name: round(value, 6) for name, value in raw_scores.items()}

    if args.update_baseline:
        baseline = build_baseline(scores, counts, fingerprint(), args.commit_sha)
        BASELINE.write_text(json.dumps(baseline, indent=2) + "\n")
        log.info("Wrote %s with %d scenarios", BASELINE, len(scores))
        return 0

    decision = decide(scores, load_baseline(BASELINE, fingerprint()))
    result = decision_to_dict(decision, args.commit_sha)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    summary = render_markdown(decision)
    print(summary)
    write_github_outputs(decision.overall, summary)
    return decision.exit_code


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PerceptionGuard CI gate runner")
    parser.add_argument("--commit-sha", default="local", help="Git commit SHA of this run")
    parser.add_argument("--output", type=Path, default=Path("gate_result.json"))
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--fetch-only", action="store_true", help="Only download gate data")
    parser.add_argument(
        "--update-baseline", action="store_true", help="Write ci/baseline.json from this run"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    args = parse_args(argv)
    try:
        return run(args)
    except GateError as exc:
        log.error("Gate error: %s", exc)
    except Exception:
        log.exception("Gate crashed")
    write_github_outputs("error", "## PerceptionGuard gate: ERROR\n\nSee the job log.\n")
    return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
