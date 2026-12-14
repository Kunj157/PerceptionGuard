import pandas as pd

from src.regression_checker import (
    compare_against_baseline,
    get_baseline,
    init_db,
    insert_results,
    insert_run,
    overall_verdict,
)


def _make_results(ap_map: dict[tuple, float]) -> pd.DataFrame:
    records = [
        {"weather": w, "scene": s, "time_of_day": t, "mean_ap": ap}
        for (w, s, t), ap in ap_map.items()
    ]
    return pd.DataFrame(records)


def test_init_db_creates_table(tmp_path):
    conn = init_db(tmp_path / "test.db")
    tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    conn.close()
    assert ("runs",) in tables


def test_insert_and_get_baseline(tmp_path):
    conn = init_db(tmp_path / "test.db")
    insert_run(conn, "abc123", "clear", "highway", "day", 0.85, "pass")
    baseline = get_baseline(conn)
    conn.close()
    assert baseline is not None
    assert len(baseline) == 1
    assert baseline.iloc[0]["mean_ap"] == 0.85


def test_get_baseline_empty_db(tmp_path):
    conn = init_db(tmp_path / "test.db")
    baseline = get_baseline(conn)
    conn.close()
    assert baseline is None


def test_compare_no_baseline():
    current = _make_results({("clear", "highway", "day"): 0.8})
    result = compare_against_baseline(current, None)
    assert (result["verdict"] == "pass").all()
    assert (result["delta_ap"] == 0.0).all()


def test_compare_pass():
    current = _make_results({("clear", "highway", "day"): 0.80})
    baseline = _make_results({("clear", "highway", "day"): 0.82})
    result = compare_against_baseline(current, baseline)
    assert result.iloc[0]["verdict"] == "pass"
    assert abs(result.iloc[0]["delta_ap"] - 0.02) < 1e-6


def test_compare_warning():
    current = _make_results({("clear", "highway", "day"): 0.75})
    baseline = _make_results({("clear", "highway", "day"): 0.82})
    result = compare_against_baseline(current, baseline)
    assert result.iloc[0]["verdict"] == "warning"


def test_compare_critical():
    current = _make_results({("clear", "highway", "day"): 0.65})
    baseline = _make_results({("clear", "highway", "day"): 0.82})
    result = compare_against_baseline(current, baseline)
    assert result.iloc[0]["verdict"] == "critical"


def test_compare_new_bucket_no_baseline():
    current = _make_results({("foggy", "tunnel", "night"): 0.70})
    baseline = _make_results({("clear", "highway", "day"): 0.80})
    result = compare_against_baseline(current, baseline)
    assert result.iloc[0]["verdict"] == "pass"


def test_overall_verdict_pass():
    df = pd.DataFrame([{"verdict": "pass"}, {"verdict": "pass"}])
    assert overall_verdict(df) == "pass"


def test_overall_verdict_warning():
    df = pd.DataFrame([{"verdict": "pass"}, {"verdict": "warning"}])
    assert overall_verdict(df) == "warning"


def test_overall_verdict_critical():
    df = pd.DataFrame([{"verdict": "warning"}, {"verdict": "critical"}])
    assert overall_verdict(df) == "critical"


def test_insert_results_shares_one_timestamp_so_baseline_has_all_buckets(tmp_path):
    conn = init_db(tmp_path / "test.db")
    results = _make_results({("clear", "highway", "day"): 0.5, ("rainy", "highway", "night"): 0.3})
    results["verdict"] = "pass"
    insert_results(conn, "abc", results)
    baseline = get_baseline(conn)
    conn.close()
    assert baseline is not None and len(baseline) == 2


def test_compare_uses_relative_drop_like_the_gate():
    # 0.20 -> 0.18 is only 0.02 absolute but a 10% relative drop
    current = _make_results({("clear", "highway", "day"): 0.18})
    baseline = _make_results({("clear", "highway", "day"): 0.20})
    result = compare_against_baseline(current, baseline)
    assert result.iloc[0]["verdict"] == "critical"
    assert abs(result.iloc[0]["relative_drop"] - 0.10) < 1e-9
