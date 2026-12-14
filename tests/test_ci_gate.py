"""End-to-end tests of ci/run_gate.py with the model and data replaced by fixed scores."""

import json

import pytest

from ci import run_gate
from src.gate import build_baseline, file_sha256

BASELINE_SCORES = {"clear/highway/day": 0.50, "rainy/city street/night": 0.30}


@pytest.fixture
def gate_env(tmp_path, monkeypatch):
    """Point the gate at a temporary baseline and fake data with given scores."""
    baseline_path = tmp_path / "baseline.json"
    fingerprint = {"metric": "m", "gate_set_sha256": "g", "model_sha256": "w"}
    baseline_path.write_text(
        json.dumps(build_baseline(BASELINE_SCORES, {k: 25 for k in BASELINE_SCORES},
                                  fingerprint, "base"))
    )
    monkeypatch.setattr(run_gate, "BASELINE", baseline_path)
    monkeypatch.setattr(run_gate, "fingerprint", lambda: fingerprint)
    monkeypatch.setattr(run_gate, "fetch_gate_data", lambda *a, **k: None)
    monkeypatch.setattr(run_gate, "load_gate_set", lambda *a, **k: {})
    github_output = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(github_output))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))

    def run(scores):
        monkeypatch.setattr(
            run_gate, "evaluate", lambda _: (scores, {k: 25 for k in scores})
        )
        output = tmp_path / "result.json"
        code = run_gate.main(["--commit-sha", "abc123", "--output", str(output)])
        result = json.loads(output.read_text()) if output.exists() else None
        return code, result, github_output.read_text()

    return run


def test_unchanged_model_passes(gate_env):
    code, result, gh_out = gate_env(dict(BASELINE_SCORES))
    assert code == 0
    assert result["overall"] == "pass"
    assert result["commit_sha"] == "abc123"
    assert "overall=pass" in gh_out


def test_ten_percent_drop_exits_1_and_sets_output(gate_env):
    code, result, gh_out = gate_env({**BASELINE_SCORES, "clear/highway/day": 0.45})
    assert code == 1
    assert result["overall"] == "critical"
    assert "overall=critical" in gh_out


def test_drop_under_threshold_exits_0(gate_env):
    code, result, _ = gate_env({**BASELINE_SCORES, "clear/highway/day": 0.46})
    assert code == 0
    assert result["overall"] == "warning"


def test_missing_scenario_exits_2(gate_env):
    code, result, gh_out = gate_env({"clear/highway/day": 0.50})
    assert code == 2
    assert result is None
    assert "overall=error" in gh_out


def test_crash_in_evaluation_exits_2(gate_env, monkeypatch):
    def boom(_):
        raise FileNotFoundError("data/gate/samples_subset.json")

    monkeypatch.setattr(run_gate, "evaluate", boom)
    assert run_gate.main(["--commit-sha", "x"]) == 2


def test_committed_baseline_matches_committed_gate_set():
    """The committed baseline must have been made for the committed gate set."""
    baseline = json.loads(run_gate.BASELINE.read_text())
    gate_set = json.loads(run_gate.GATE_SET.read_text())
    assert baseline["gate_set_sha256"] == file_sha256(run_gate.GATE_SET)
    assert set(baseline["scenarios"]) == {img["scenario"] for img in gate_set["images"]}
