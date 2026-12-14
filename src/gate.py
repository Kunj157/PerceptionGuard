"""Regression gate decision logic.

The gate compares per-scenario scores of the current model against a baseline
that is committed to the repository (ci/baseline.json). It never reads the
baseline from a database, so a regressed run can not become the next baseline.

Rule: a scenario is "critical" when its score drops by CRITICAL_DROP (10%) or
more relative to the baseline score. The relative drop is

    (baseline - current) / max(baseline, MIN_BASELINE)

MIN_BASELINE keeps the ratio stable for scenarios with a score close to zero.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

CRITICAL_DROP = 0.10
WARNING_DROP = 0.05
MIN_BASELINE = 0.05
_EPS = 1e-9

EXIT_PASS = 0
EXIT_REGRESSION = 1
EXIT_ERROR = 2

BASELINE_SCHEMA_VERSION = 1


class GateError(Exception):
    """Raised when the gate can not make a decision. Maps to EXIT_ERROR."""


@dataclass(frozen=True)
class ScenarioResult:
    scenario: str
    baseline: float
    current: float
    relative_drop: float
    verdict: str


@dataclass
class GateDecision:
    overall: str
    scenarios: list[ScenarioResult] = field(default_factory=list)
    new_scenarios: list[str] = field(default_factory=list)

    @property
    def exit_code(self) -> int:
        return EXIT_REGRESSION if self.overall == "critical" else EXIT_PASS


def relative_drop(baseline: float, current: float, min_baseline: float = MIN_BASELINE) -> float:
    """Return the drop of `current` below `baseline` as a fraction of the baseline.

    A negative value means the score improved.
    """
    return (baseline - current) / max(baseline, min_baseline)


def classify(drop: float, critical: float = CRITICAL_DROP, warning: float = WARNING_DROP) -> str:
    if drop >= critical - _EPS:
        return "critical"
    if drop >= warning - _EPS:
        return "warning"
    return "pass"


def decide(
    current: dict[str, float],
    baseline: dict[str, float],
    critical: float = CRITICAL_DROP,
    warning: float = WARNING_DROP,
) -> GateDecision:
    """Compare current scores with baseline scores, scenario by scenario.

    Every baseline scenario must be present in `current`. A missing scenario
    raises GateError, because a gate that skips data it can not see is not a gate.
    """
    if not baseline:
        raise GateError("Baseline has no scenarios.")
    missing = sorted(set(baseline) - set(current))
    if missing:
        raise GateError(f"Scenarios in the baseline but not in this run: {missing}")

    results = []
    for scenario in sorted(baseline):
        drop = relative_drop(baseline[scenario], current[scenario])
        results.append(
            ScenarioResult(
                scenario=scenario,
                baseline=baseline[scenario],
                current=current[scenario],
                relative_drop=drop,
                verdict=classify(drop, critical, warning),
            )
        )

    verdicts = {r.verdict for r in results}
    overall = next((v for v in ("critical", "warning") if v in verdicts), "pass")
    return GateDecision(
        overall=overall,
        scenarios=results,
        new_scenarios=sorted(set(current) - set(baseline)),
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_baseline(path: Path, expected: dict[str, str]) -> dict[str, float]:
    """Load the committed baseline and check that it was made for this setup.

    `expected` maps fingerprint keys (metric, gate_set_sha256, model_sha256)
    to the values of the current run. Any difference raises GateError.
    """
    if not path.exists():
        raise GateError(
            f"Baseline file {path} not found. Create it with "
            "`python ci/run_gate.py --update-baseline` and commit it."
        )
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise GateError(f"Baseline file {path} is not valid JSON: {exc}") from exc

    if data.get("schema_version") != BASELINE_SCHEMA_VERSION:
        raise GateError(f"Baseline schema_version must be {BASELINE_SCHEMA_VERSION}.")
    for key, value in expected.items():
        if data.get(key) != value:
            raise GateError(
                f"Baseline {key} is {data.get(key)!r} but this run uses {value!r}. "
                "Regenerate the baseline with --update-baseline in a reviewed PR."
            )
    return {name: float(entry["score"]) for name, entry in data["scenarios"].items()}


def build_baseline(
    scores: dict[str, float],
    image_counts: dict[str, int],
    fingerprint: dict[str, str],
    commit_sha: str,
) -> dict:
    return {
        "schema_version": BASELINE_SCHEMA_VERSION,
        **fingerprint,
        "created_from_commit": commit_sha,
        "scenarios": {
            name: {"score": round(scores[name], 6), "images": image_counts[name]}
            for name in sorted(scores)
        },
    }


def decision_to_dict(decision: GateDecision, commit_sha: str) -> dict:
    return {
        "commit_sha": commit_sha,
        "overall": decision.overall,
        "thresholds": {"critical_drop": CRITICAL_DROP, "warning_drop": WARNING_DROP},
        "details": [
            {
                "scenario": r.scenario,
                "baseline": round(r.baseline, 6),
                "current": round(r.current, 6),
                "relative_drop": round(r.relative_drop, 6),
                "verdict": r.verdict,
            }
            for r in decision.scenarios
        ],
        "new_scenarios": decision.new_scenarios,
    }


def render_markdown(decision: GateDecision) -> str:
    """Markdown table for the job summary and the PR comment."""
    icons = {"pass": "PASS", "warning": "WARNING", "critical": "FAIL"}
    lines = [
        f"## PerceptionGuard gate: {icons[decision.overall]}",
        "",
        f"A scenario fails when its score drops {CRITICAL_DROP:.0%} or more below the "
        f"committed baseline (warning at {WARNING_DROP:.0%}).",
        "",
        "| Scenario | Baseline | Current | Drop | Verdict |",
        "|---|---:|---:|---:|---|",
    ]
    for r in decision.scenarios:
        lines.append(
            f"| {r.scenario} | {r.baseline:.4f} | {r.current:.4f} | "
            f"{r.relative_drop:+.1%} | {r.verdict} |"
        )
    if decision.new_scenarios:
        lines += ["", f"Not gated (no baseline yet): {', '.join(decision.new_scenarios)}"]
    return "\n".join(lines) + "\n"
