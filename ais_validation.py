"""
ais_validation.py

Reusable data-integrity checks for AIS (Automatic Identification System)
vessel-traffic data.

Extracted from the exploratory analysis in ferry_analysis.ipynb and
turned into standalone, testable functions. Two problems, each handled
the way the AIS spec actually calls for rather than with a generic
"drop weird values" rule:

1. Sentinel values: AIS uses specific numbers to mean "not available"
   rather than actual measurements (Heading=511, COG=360, SOG>=102.2).
   Treating them as real data would silently corrupt any downstream
   speed/heading analysis.

2. Duplicate pings: rows sharing the same vessel (MMSI) and timestamp
   are not automatically duplicates. Some are the same ping logged
   twice; others are genuinely distinct AIS transmissions that happen
   to share a timestamp. We tell them apart by how far apart their
   reported positions are.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class SentinelCleanReport:
    """Counts of sentinel values nullified, for logging/CI output."""

    heading_nulled: int = 0
    cog_nulled: int = 0
    sog_nulled: int = 0
    cog_genuine_360_kept: int = 0

    def as_dict(self) -> dict:
        return {
            "heading_nulled": self.heading_nulled,
            "cog_nulled": self.cog_nulled,
            "sog_nulled": self.sog_nulled,
            "cog_genuine_360_kept": self.cog_genuine_360_kept,
        }


def clean_sentinel_values(
    df: pd.DataFrame,
    heading_col: str = "Heading",
    cog_col: str = "COG",
    sog_col: str = "SOG",
    heading_sentinel: int = 511,
    cog_sentinel: int = 360,
    sog_sentinel_threshold: float = 102.2,
) -> tuple[pd.DataFrame, SentinelCleanReport]:
    """
    Replace AIS sentinel ("not available") values with NaN.

    Rules (matched to the AIS spec, not a blanket outlier filter):
      - Heading == 511 is always a sentinel -> NaN.
      - COG == 360 is ambiguous on its own (it's also a genuine
        "heading due north" reading). We only treat it as a sentinel
        when Heading is ALSO unavailable for that same row, since
        cross-checking against Heading showed COG=360 co-occurring
        with a missing Heading ~94% of the time. A COG=360 reading
        with a valid Heading is left untouched.
      - SOG >= 102.2 is a sentinel (spec value is exactly 102.3, but
        we catch anything at or above 102.2 to be robust to minor
        float variants).

    Returns a (cleaned_df, report) tuple. The input DataFrame is not
    mutated; a copy is returned.
    """
    cleaned = df.copy()
    report = SentinelCleanReport()

    # Heading: 511 = not available
    heading_mask = cleaned[heading_col] == heading_sentinel
    report.heading_nulled = int(heading_mask.sum())
    cleaned.loc[heading_mask, heading_col] = np.nan

    # COG: only nullify 360 where Heading is also unavailable
    cog_sentinel_mask = (cleaned[cog_col] == cog_sentinel) & cleaned[heading_col].isna()
    report.cog_nulled = int(cog_sentinel_mask.sum())
    cleaned.loc[cog_sentinel_mask, cog_col] = np.nan
    report.cog_genuine_360_kept = int((cleaned[cog_col] == cog_sentinel).sum())

    # SOG: sentinel is 102.3, but catch >= 102.2 to be safe
    sog_mask = cleaned[sog_col] >= sog_sentinel_threshold
    report.sog_nulled = int(sog_mask.sum())
    cleaned.loc[sog_mask, sog_col] = np.nan

    return cleaned, report


@dataclass
class DedupeReport:
    """Counts describing what the deduplication pass actually did."""

    exact_duplicates_dropped: int = 0
    duplicate_groups_found: int = 0
    groups_collapsed: int = 0
    groups_kept_as_distinct: int = 0
    rows_before: int = 0
    rows_after: int = 0


def _position_spread(group: pd.DataFrame, lat_col: str, lon_col: str) -> float:
    """Euclidean spread (in degrees) of lat/lon within a group of pings."""
    lat_spread = group[lat_col].max() - group[lat_col].min()
    lon_spread = group[lon_col].max() - group[lon_col].min()
    return float(np.sqrt(lat_spread**2 + lon_spread**2))


def deduplicate_ais_pings(
    df: pd.DataFrame,
    id_col: str = "MMSI",
    time_col: str = "BaseDateTime",
    lat_col: str = "LAT",
    lon_col: str = "LON",
    spread_threshold: float = 0.001,
) -> tuple[pd.DataFrame, DedupeReport]:
    """
    Remove duplicate AIS pings without over-collapsing distinct ones.

    Two vessel/timestamp groups can look identical on (id_col, time_col)
    for two different reasons:
      - the exact same ping was logged twice (true duplicate)
      - two genuinely different pings from the same vessel happened to
        round to the same timestamp (distinct data, not noise)

    We tell these apart by measuring how far apart the reported
    positions are within each group. A tight spread (< spread_threshold
    degrees, ~111m at the equator for 0.001) is treated as the same
    physical ping and collapsed to one row. A wider spread is kept as
    distinct, separate rows.

    Returns a (cleaned_df, report) tuple. The input DataFrame is not
    mutated.
    """
    report = DedupeReport(rows_before=len(df))

    # Step 1: drop exact duplicate rows (every column identical)
    working = df.drop_duplicates().copy()
    report.exact_duplicates_dropped = report.rows_before - len(working)

    # Step 2: split into rows with a unique (id, time) vs rows sharing one
    dupe_mask = working.duplicated(subset=[id_col, time_col], keep=False)
    df_unique = working[~dupe_mask]
    df_dupes = working[dupe_mask].copy()

    if df_dupes.empty:
        report.rows_after = len(df_unique)
        return df_unique.reset_index(drop=True), report

    report.duplicate_groups_found = df_dupes.groupby([id_col, time_col]).ngroups

    def _resolve_group(group: pd.DataFrame) -> pd.DataFrame:
        spread = _position_spread(group, lat_col, lon_col)
        if spread < spread_threshold:
            report.groups_collapsed += 1
            return group.iloc[[0]]
        report.groups_kept_as_distinct += 1
        return group

    df_dupes_resolved = df_dupes.groupby(
        [id_col, time_col], group_keys=False
    ).apply(_resolve_group)

    result = pd.concat([df_unique, df_dupes_resolved], ignore_index=True)
    report.rows_after = len(result)
    return result, report


def validate_ais_pipeline(
    df: pd.DataFrame,
    id_col: str = "MMSI",
    time_col: str = "BaseDateTime",
    lat_col: str = "LAT",
    lon_col: str = "LON",
    heading_col: str = "Heading",
    cog_col: str = "COG",
    sog_col: str = "SOG",
) -> tuple[pd.DataFrame, dict]:
    """
    Run the full validation pipeline: dedupe, then sentinel cleaning.

    This is the single entry point a CI job or notebook cell should
    call. Returns the cleaned DataFrame plus a combined report dict
    suitable for logging or asserting against in tests.
    """
    deduped, dedupe_report = deduplicate_ais_pings(
        df, id_col=id_col, time_col=time_col, lat_col=lat_col, lon_col=lon_col
    )
    cleaned, sentinel_report = clean_sentinel_values(
        deduped,
        heading_col=heading_col,
        cog_col=cog_col,
        sog_col=sog_col,
    )
    combined_report = {
        "dedupe": dedupe_report.__dict__,
        "sentinel": sentinel_report.as_dict(),
    }
    return cleaned, combined_report
