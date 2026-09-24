"""Unit tests for fault_report.py (run with: pytest test_fault_report.py -v)."""

import pandas as pd
import pytest

from fault_report import build_fault_report, summarize_vessels, write_report


def make_trips(spec):
    """spec: list of (mmsi, name, n_trips, n_delayed). Each delayed trip is 600 s late."""
    rows = []
    for mmsi, name, n, d in spec:
        for i in range(n):
            late = i < d
            rows.append(
                {"MMSI": float(mmsi), "VesselName": name, "route": "A <-> B",
                 "delay_sec": 600.0 if late else -60.0, "is_delayed_refined": late}
            )
    return pd.DataFrame(rows)


def test_problem_vessel_is_flagged_and_ranked_first():
    trips = make_trips([(1, "GOOD", 40, 0), (2, "BAD", 10, 4), (3, "OK", 50, 1)])
    r = build_fault_report(trips)
    assert r.flagged_count == 1
    assert r.vessels.iloc[0]["VesselName"] == "BAD"
    assert r.flagged_share_of_delays == pytest.approx(4 / 5)


def test_too_few_trips_is_not_flagged():
    # 2 of 2 trips late looks terrible, but 2 trips is not enough evidence.
    trips = make_trips([(1, "TINY", 2, 2), (2, "BIG", 100, 1)])
    r = build_fault_report(trips, min_trips=5)
    assert not r.vessels.set_index("VesselName").loc["TINY", "flagged"]


def test_single_bad_trip_is_not_flagged():
    trips = make_trips([(1, "ONE_BAD_DAY", 6, 1), (2, "FLEET", 200, 0)])
    r = build_fault_report(trips, min_delayed=2)
    assert r.flagged_count == 0


def test_extra_delay_counts_only_delayed_trips():
    v = summarize_vessels(make_trips([(1, "X", 5, 2)])).iloc[0]
    assert v["extra_delay_min"] == pytest.approx(20.0)  # 2 trips x 10 min; early trips ignored


def test_missing_column_raises():
    with pytest.raises(ValueError, match="missing required columns"):
        summarize_vessels(pd.DataFrame({"MMSI": [1]}))


def test_empty_input_raises():
    with pytest.raises(ValueError, match="no trips"):
        summarize_vessels(make_trips([]).reindex(columns=list(make_trips([(1, "X", 1, 0)]).columns)))


def test_report_files_are_written(tmp_path):
    r = build_fault_report(make_trips([(1, "GOOD", 40, 0), (2, "BAD", 10, 4)]))
    csv_path, md_path = write_report(r, tmp_path)
    assert csv_path.exists() and md_path.exists()
    assert "BAD" in md_path.read_text()
