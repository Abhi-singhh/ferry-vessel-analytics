# BC Coastal Ferry Traffic — AIS Delay Detection

![AIS Validation Tests](https://github.com/Abhi-singhh/ferry-vessel-analytics/actions/workflows/ais-ci.yml/badge.svg)

![Dashboard](dashboard_screenshot.png)

End-to-end analytics pipeline analyzing vessel traffic in the Vancouver–Victoria–Puget Sound
corridor using public AIS (Automatic Identification System) data, built as portfolio prep for
data science co-op applications (BC Ferries).

## Pipeline
1. **Ingestion**: 12.47M raw AIS pings (Jan 2023, NOAA Marine Cadastre)
2. **Cleaning**: duplicate detection (distance-based, not naive), sentinel value handling
   (Heading=511, COG=360, SOG=102.3 — all AIS "not available" markers), timestamp/geo validation
3. **Trip reconstruction**: grouped raw pings into 25,847 discrete trips using a 1-hour gap
   threshold; filtered out single-ping noise (18.7% of raw "trips" were not real trips)
4. **Route-baseline delay detection**: isolated ferry-class vessels (VesselType 60), computed
   per-route median duration, flagged delays using both a relative (1.5x median) and absolute
   (10+ min) threshold to avoid false positives on short routes
5. **Dashboard**: Tableau workbook visualizing delay counts by route, a geographic route map,
   and a table of flagged delayed trips

## Result
10 of 406 trips (2.5%) on 18 statistically stable ferry routes flagged as delayed.

## Files
- `ferry_analysis.ipynb` — full cleaning + analysis pipeline
- `ferry_trips_final.csv` — cleaned, analysis-ready trip-level dataset
- `ferry_delay_dashboard.twbx` — Tableau packaged workbook
- `dashboard_screenshot.png` — dashboard preview

## Data source
NOAA Marine Cadastre AccessAIS (public vessel traffic data)

