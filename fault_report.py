"""
fault_report.py

Turns the trip-level delay results in ferry_trips_final.csv into a
vessel exception report: a short, ranked list of the vessels whose
delay rate is well above the fleet's normal rate, so an operations or
maintenance team knows which vessels to look at first.

How a vessel gets flagged (all three must hold):
  1. It ran at least `min_trips` trips (too few trips = too little evidence).
  2. It had at least `min_delayed` delayed trips (one bad day is not a pattern).
  3. Its delay rate is at least `rate_multiplier` times the fleet delay rate.

"Delayed" uses the existing is_delayed_refined column from the analysis
notebook (over 1.5x the route median AND over 10 minutes late).

Usage:
    python fault_report.py                      # defaults
    python fault_report.py --input my.csv --out reports
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {"MMSI", "VesselName", "route", "delay_sec", "is_delayed_refined"}


@dataclass
class FaultReport:
    """Everything the report needs, in one object (easy to test and log)."""

    vessels: pd.DataFrame          # one row per vessel, sorted worst first
    total_trips: int
    total_delayed: int
    fleet_delay_rate: float
    flagged_count: int
    flagged_share_of_delays: float  # fraction of all delayed trips from flagged vessels


def summarize_vessels(trips: pd.DataFrame) -> pd.DataFrame:
    """Aggregate trip rows into one row per vessel."""
    missing = REQUIRED_COLUMNS - set(trips.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {sorted(missing)}")
    if trips.empty:
        raise ValueError("Input has no trips.")

    t = trips.copy()
    t["is_delayed_refined"] = t["is_delayed_refined"].astype(bool)
    # Extra minutes only counts lateness on trips that were actually flagged.
    t["extra_min"] = t["delay_sec"].where(t["is_delayed_refined"], 0).clip(lower=0) / 60

    out = (
        t.groupby(["MMSI", "VesselName"], dropna=False)
        .agg(
            trips=("route", "size"),
            delayed_trips=("is_delayed_refined", "sum"),
            routes=("route", "nunique"),
            extra_delay_min=("extra_min", "sum"),
        )
        .reset_index()
    )
    out["delay_rate"] = out["delayed_trips"] / out["trips"]
    out["MMSI"] = out["MMSI"].astype("int64")
    return out


def build_fault_report(
    trips: pd.DataFrame,
    min_trips: int = 5,
    min_delayed: int = 2,
    rate_multiplier: float = 2.0,
) -> FaultReport:
    """Flag vessels whose delay rate is well above the fleet rate."""
    vessels = summarize_vessels(trips)
    total_trips = int(vessels["trips"].sum())
    total_delayed = int(vessels["delayed_trips"].sum())
    fleet_rate = total_delayed / total_trips

    vessels["rate_vs_fleet"] = vessels["delay_rate"] / fleet_rate if fleet_rate > 0 else 0.0
    vessels["flagged"] = (
        (vessels["trips"] >= min_trips)
        & (vessels["delayed_trips"] >= min_delayed)
        & (vessels["rate_vs_fleet"] >= rate_multiplier)
    )
    vessels = vessels.sort_values(
        ["flagged", "delayed_trips", "delay_rate"], ascending=[False, False, False]
    ).reset_index(drop=True)

    flagged_delays = int(vessels.loc[vessels["flagged"], "delayed_trips"].sum())
    return FaultReport(
        vessels=vessels,
        total_trips=total_trips,
        total_delayed=total_delayed,
        fleet_delay_rate=fleet_rate,
        flagged_count=int(vessels["flagged"].sum()),
        flagged_share_of_delays=(flagged_delays / total_delayed) if total_delayed else 0.0,
    )


def write_report(report: FaultReport, out_dir: Path) -> tuple[Path, Path]:
    """Write the full table (CSV) and a short human-readable summary (Markdown)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "vessel_exception_report.csv"
    md_path = out_dir / "vessel_exception_report.md"

    report.vessels.round(3).to_csv(csv_path, index=False)

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Vessel Exception Report",
        "",
        f"Generated: {stamp}",
        "",
        f"- Trips analysed: {report.total_trips}",
        f"- Delayed trips: {report.total_delayed} (fleet delay rate {report.fleet_delay_rate:.1%})",
        f"- Vessels flagged: {report.flagged_count} of {len(report.vessels)}",
        f"- Share of all delayed trips from flagged vessels: {report.flagged_share_of_delays:.0%}",
        "",
        "## Flagged vessels (check these first)",
        "",
    ]
    flagged = report.vessels[report.vessels["flagged"]]
    if flagged.empty:
        lines.append("No vessels flagged this run.")
    else:
        lines += [
            "| Vessel | MMSI | Trips | Delayed | Delay rate | x Fleet rate | Extra delay (min) |",
            "|---|---|---|---|---|---|---|",
        ]
        for _, r in flagged.iterrows():
            lines.append(
                f"| {r.VesselName} | {r.MMSI} | {r.trips} | {r.delayed_trips} | "
                f"{r.delay_rate:.1%} | {r.rate_vs_fleet:.1f} | {r.extra_delay_min:.0f} |"
            )
    md_path.write_text("\n".join(lines) + "\n")
    return csv_path, md_path


def main() -> None:
    p = argparse.ArgumentParser(description="Build the vessel exception report.")
    p.add_argument("--input", default="ferry_trips_final.csv")
    p.add_argument("--out", default="reports")
    p.add_argument("--min-trips", type=int, default=5)
    p.add_argument("--min-delayed", type=int, default=2)
    p.add_argument("--rate-multiplier", type=float, default=2.0)
    a = p.parse_args()

    report = build_fault_report(
        pd.read_csv(a.input), a.min_trips, a.min_delayed, a.rate_multiplier
    )
    csv_path, md_path = write_report(report, Path(a.out))
    print(md_path.read_text())
    print(f"Wrote {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
