"""
Unit tests for ais_validation.py.

Run with: pytest test_ais_validation.py -v
"""

import numpy as np
import pandas as pd

from ais_validation import (
    clean_sentinel_values,
    deduplicate_ais_pings,
    validate_ais_pipeline,
)


# ---------------------------------------------------------------------
# Sentinel value tests
# ---------------------------------------------------------------------

def test_heading_511_is_nullified():
    df = pd.DataFrame({
        "Heading": [511, 90, 511, 180],
        "COG": [45, 45, 45, 45],
        "SOG": [5.0, 5.0, 5.0, 5.0],
    })
    cleaned, report = clean_sentinel_values(df)

    assert cleaned["Heading"].isna().sum() == 2
    assert report.heading_nulled == 2
    # non-sentinel headings untouched
    assert list(cleaned["Heading"].dropna()) == [90, 180]


def test_cog_360_nullified_only_when_heading_also_missing():
    df = pd.DataFrame({
        # row 0: COG=360, Heading=511 (unavailable) -> COG should be nulled
        # row 1: COG=360, Heading=90 (valid)        -> COG should be KEPT
        "Heading": [511, 90],
        "COG": [360, 360],
        "SOG": [5.0, 5.0],
    })
    cleaned, report = clean_sentinel_values(df)

    assert pd.isna(cleaned.loc[0, "COG"])
    assert cleaned.loc[1, "COG"] == 360
    assert report.cog_nulled == 1
    assert report.cog_genuine_360_kept == 1


def test_sog_sentinel_and_variants_nullified():
    df = pd.DataFrame({
        "Heading": [90, 90, 90, 90],
        "COG": [45, 45, 45, 45],
        "SOG": [102.3, 102.25, 25.0, 0.0],
    })
    cleaned, report = clean_sentinel_values(df)

    assert cleaned["SOG"].isna().sum() == 2
    assert report.sog_nulled == 2
    # legitimate stationary vessel (SOG=0) must NOT be nullified
    assert cleaned.loc[3, "SOG"] == 0.0


def test_clean_sentinel_values_does_not_mutate_input():
    df = pd.DataFrame({
        "Heading": [511],
        "COG": [360],
        "SOG": [102.3],
    })
    original = df.copy()
    clean_sentinel_values(df)
    pd.testing.assert_frame_equal(df, original)


# ---------------------------------------------------------------------
# Deduplication tests
# ---------------------------------------------------------------------

def test_exact_duplicate_rows_dropped():
    df = pd.DataFrame({
        "MMSI": [1, 1, 2],
        "BaseDateTime": ["t1", "t1", "t2"],
        "LAT": [49.0, 49.0, 50.0],
        "LON": [-123.0, -123.0, -124.0],
    })
    cleaned, report = deduplicate_ais_pings(df)

    assert len(cleaned) == 2
    assert report.exact_duplicates_dropped == 1


def test_tight_spread_group_collapsed_to_one_row():
    # Same MMSI + timestamp, positions ~0.0001 deg apart -> same ping
    df = pd.DataFrame({
        "MMSI": [1, 1],
        "BaseDateTime": ["t1", "t1"],
        "LAT": [49.00000, 49.00005],
        "LON": [-123.00000, -123.00005],
    })
    cleaned, report = deduplicate_ais_pings(df, spread_threshold=0.001)

    assert len(cleaned) == 1
    assert report.groups_collapsed == 1
    assert report.groups_kept_as_distinct == 0


def test_wide_spread_group_kept_as_distinct():
    # Same MMSI + timestamp, but positions far apart -> genuinely distinct pings
    df = pd.DataFrame({
        "MMSI": [1, 1],
        "BaseDateTime": ["t1", "t1"],
        "LAT": [49.0, 50.5],
        "LON": [-123.0, -124.5],
    })
    cleaned, report = deduplicate_ais_pings(df, spread_threshold=0.001)

    assert len(cleaned) == 2
    assert report.groups_kept_as_distinct == 1
    assert report.groups_collapsed == 0


def test_unique_rows_pass_through_untouched():
    df = pd.DataFrame({
        "MMSI": [1, 2, 3],
        "BaseDateTime": ["t1", "t2", "t3"],
        "LAT": [49.0, 50.0, 51.0],
        "LON": [-123.0, -124.0, -125.0],
    })
    cleaned, report = deduplicate_ais_pings(df)

    assert len(cleaned) == 3
    assert report.exact_duplicates_dropped == 0
    assert report.duplicate_groups_found == 0


def test_deduplicate_does_not_mutate_input():
    df = pd.DataFrame({
        "MMSI": [1, 1],
        "BaseDateTime": ["t1", "t1"],
        "LAT": [49.0, 49.0],
        "LON": [-123.0, -123.0],
    })
    original = df.copy()
    deduplicate_ais_pings(df)
    pd.testing.assert_frame_equal(df, original)


# ---------------------------------------------------------------------
# Full pipeline test
# ---------------------------------------------------------------------

def test_validate_ais_pipeline_runs_dedupe_then_sentinel_cleaning():
    df = pd.DataFrame({
        "MMSI": [1, 1, 2],
        "BaseDateTime": ["t1", "t1", "t2"],
        # rows 0 and 1 share MMSI+time but aren't byte-identical rows
        # (positions differ slightly, within spread_threshold) so this
        # exercises the group-spread collapse path, not the exact-
        # duplicate-row-drop path.
        "LAT": [49.00000, 49.00003, 50.0],
        "LON": [-123.00000, -123.00003, -124.0],
        "Heading": [511, 511, 90],
        "COG": [360, 360, 45],
        "SOG": [102.3, 102.3, 12.0],
    })
    cleaned, report = validate_ais_pipeline(df)

    # duplicate pair collapsed to 1 row, plus the distinct row = 2 rows total
    assert len(cleaned) == 2
    assert report["dedupe"]["groups_collapsed"] == 1
    assert report["sentinel"]["heading_nulled"] == 1  # only 1 row survives to be cleaned
    assert cleaned["Heading"].isna().sum() == 1
