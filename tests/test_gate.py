import json

import pytest

from src.gate import (
    EXIT_PASS,
    EXIT_REGRESSION,
    GateError,
    build_baseline,
    classify,
    decide,
    load_baseline,
    relative_drop,
    render_markdown,
)

FINGERPRINT = {"metric": "m", "gate_set_sha256": "g", "model_sha256": "w"}


def test_relative_drop_is_fraction_of_baseline():
    assert relative_drop(0.40, 0.36) == pytest.approx(0.10)
    assert relative_drop(0.40, 0.44) == pytest.approx(-0.10)


def test_relative_drop_uses_floor_for_tiny_baselines():
    # 0.01 -> 0.0 is a 100% relative drop, but only 0.01 / 0.05 = 20% with the floor
    assert relative_drop(0.01, 0.0) == pytest.approx(0.20)


@pytest.mark.parametrize(
    ("drop", "verdict"),
    [
        (0.10, "critical"),
        (0.25, "critical"),
        (0.0999, "warning"),
        (0.05, "warning"),
        (0.0499, "pass"),
        (-0.3, "pass"),
    ],
)
def test_classify_thresholds(drop, verdict):
    assert classify(drop) == verdict


def test_ten_percent_drop_in_one_scenario_fails_the_gate():
    baseline = {"clear/highway/day": 0.50, "rainy/city street/night": 0.30}
    current = {"clear/highway/day": 0.45, "rainy/city street/night": 0.30}
    decision = decide(current, baseline)
    assert decision.overall == "critical"
    assert decision.exit_code == EXIT_REGRESSION
    verdicts = {r.scenario: r.verdict for r in decision.scenarios}
    assert verdicts == {"clear/highway/day": "critical", "rainy/city street/night": "pass"}


def test_drop_just_under_ten_percent_passes_with_warning():
    decision = decide({"a": 0.4501}, {"a": 0.50})
    assert decision.overall == "warning"
    assert decision.exit_code == EXIT_PASS


def test_improvement_passes():
    decision = decide({"a": 0.9}, {"a": 0.5})
    assert decision.overall == "pass"
    assert decision.exit_code == EXIT_PASS


def test_missing_scenario_is_an_error_not_a_pass():
    with pytest.raises(GateError, match="not in this run"):
        decide({"a": 0.5}, {"a": 0.5, "b": 0.5})


def test_empty_baseline_is_an_error():
    with pytest.raises(GateError):
        decide({"a": 0.5}, {})


def test_new_scenarios_are_reported_but_not_gated():
    decision = decide({"a": 0.5, "b": 0.0}, {"a": 0.5})
    assert decision.overall == "pass"
    assert decision.new_scenarios == ["b"]


def test_baseline_round_trip(tmp_path):
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(build_baseline({"a": 0.123456789}, {"a": 25}, FINGERPRINT, "abc")))
    assert load_baseline(path, FINGERPRINT) == {"a": 0.123457}


def test_baseline_missing_file_is_an_error(tmp_path):
    with pytest.raises(GateError, match="not found"):
        load_baseline(tmp_path / "nope.json", FINGERPRINT)


def test_baseline_for_other_model_is_an_error(tmp_path):
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(build_baseline({"a": 0.5}, {"a": 25}, FINGERPRINT, "abc")))
    with pytest.raises(GateError, match="model_sha256"):
        load_baseline(path, {**FINGERPRINT, "model_sha256": "other"})


def test_markdown_lists_every_scenario():
    md = render_markdown(decide({"a": 0.4, "b": 0.5}, {"a": 0.5, "b": 0.5}))
    assert "FAIL" in md
    assert "| a |" in md and "| b |" in md
