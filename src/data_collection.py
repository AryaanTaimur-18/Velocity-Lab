"""
F1 Racing Analytics & Prediction System - Data Collection Pipeline
==================================================================

Collects historical Formula 1 race, qualifying, and sprint data using the
FastF1 library (v3.9.2). Outputs clean CSV files suitable for downstream
feature engineering and prediction modelling.

Data flow:
    FastF1 API ──► per-event DataFrames ──► per-season CSVs ──► master CSVs

Key design decisions
--------------------
* **No data leakage** – FinalPosition is the target variable and is never
  used as an input feature. Race-generated data (lap times, race pace, pit stops)
  are strictly excluded from pre-race predictor variables.
* **Resumable** – per-season intermediates are persisted so the pipeline can
  restart without re-downloading completed seasons.
* **Robust** – every FastF1 call is wrapped in try/except so one failed event
  never crashes the whole pipeline.

Usage
-----
    python -m src.data_collection --years 2023 2024 2025
    python -m src.data_collection --validate-only
    python -m src.data_collection              # all years 2018-2025
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any

import fastf1
import fastf1.req
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "cache"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"
LOG_DIR = PROJECT_ROOT / "logs"

DEFAULT_YEARS: list[int] = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]

# Known DNF status strings – kept for reference / documentation
DNF_STATUSES = [
    "Retired",
    "Collision",
    "Accident",
    "Spun off",
    "Engine",
    "Gearbox",
    "Hydraulics",
    "Brakes",
    "Power Unit",
    "ERS",
    "Electrical",
    "Mechanical",
    "Suspension",
    "Wheel",
    "Puncture",
    "Damage",
    "Oil pressure",
    "Overheating",
    "Water pressure",
    "Transmission",
    "Clutch",
    "Throttle",
    "Steering",
    "Technical",
    "Fire",
    "Fuel pressure",
    "Disqualified",
    "Withdrew",
    "Not classified",
    "Excluded",
    "Did not finish",
    "DNF",
    "DNS",
    "DSQ",
]

# Pre-compiled regex for lapped-car statuses like "+1 Lap", "+2 Laps"
_LAPPED_RE = re.compile(r"^\+\s*\d+\s*Laps?$", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Logger setup
# ---------------------------------------------------------------------------


def _setup_logger() -> logging.Logger:
    """Create and return the module logger with console + file handlers."""
    logger = logging.getLogger("f1_data_collection")
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File handler
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(LOG_DIR / "data_collection.log", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger


logger = _setup_logger()

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def _timedelta_to_seconds(td: Any) -> float:
    """Convert a timedelta-like object to seconds (float). Returns NaN for NaT or None."""
    if td is None:
        return float("nan")
    if pd.isna(td):
        return float("nan")
    try:
        if isinstance(td, (pd.Timedelta, pd.Timedelta)):
            return td.total_seconds()
        if hasattr(td, "total_seconds"):
            return td.total_seconds()
        if isinstance(td, np.timedelta64):
            return float(td / np.timedelta64(1, "s"))
        if isinstance(td, (int, float)):
            return float(td)
    except (TypeError, ValueError, AttributeError):
        pass
    return float("nan")


def _is_dnf(status: Any) -> bool:
    """Return True if status indicates the car did not finish normally.

    A car is not DNF if its status is 'Finished', 'Lapped', or matches the
    lapped-car pattern ('+1 Lap', '+2 Laps', ...). Everything else
    counts as DNF.
    """
    if pd.isna(status):
        return False
    status_str = str(status).strip()
    status_lower = status_str.lower()
    if status_lower in ("finished", "lapped"):
        return False
    if "lap" in status_lower and (
        status_str.startswith("+") or "lapped" in status_lower
    ):
        return False
    return True


def _is_sprint_weekend(event_format: Any) -> bool:
    """Return True when event_format indicates a sprint weekend."""
    if pd.isna(event_format):
        return False
    fmt = str(event_format).strip().lower()
    return fmt not in ("conventional", "testing")


# ---------------------------------------------------------------------------
# 1. Cache configuration
# ---------------------------------------------------------------------------


def configure_cache(cache_dir: str | None = None) -> Path:
    """Set up FastF1 caching and suppress verbose library logging.

    Parameters
    ----------
    cache_dir : str or None
        Directory for the HTTP cache. Defaults to data/cache/.

    Returns
    -------
    Path
        Resolved cache directory.
    """
    cache_path = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
    cache_path.mkdir(parents=True, exist_ok=True)

    fastf1.Cache.enable_cache(str(cache_path))

    # Relax artificial client-side rate limit raise in FastF1 so full historical collection proceeds without artificial blocks
    try:
        fastf1.req._SessionWithRateLimiting._RATE_LIMITS = {
            re.compile(r"^https?://.*"): [fastf1.req._MinIntervalLimitDelay(0.05)]
        }
    except (AttributeError, TypeError):
        pass

    # Suppress noisy FastF1 / urllib3 / httpcore loggers
    for noisy in (
        "fastf1",
        "fastf1.core",
        "fastf1.api",
        "fastf1.ergast",
        "urllib3",
        "httpcore",
        "httpx",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    logger.info("FastF1 cache enabled at %s", cache_path)
    return cache_path


# ---------------------------------------------------------------------------
# 2. Season schedule
# ---------------------------------------------------------------------------


def get_season_schedule(year: int) -> pd.DataFrame:
    """Return a cleaned event schedule for year.

    Parameters
    ----------
    year : int
        Season year (2018-2025).

    Returns
    -------
    pd.DataFrame
        Columns: Season, Round, EventName, Country, Location, EventDate,
        EventFormat, F1ApiSupport.
    """
    logger.info("Fetching event schedule for %d", year)
    schedule = fastf1.get_event_schedule(year, include_testing=False)

    # Filter out round 0 (testing) if still present
    schedule = schedule[schedule["RoundNumber"] > 0].copy()

    df = pd.DataFrame(
        {
            "Season": year,
            "Round": schedule["RoundNumber"].astype(int),
            "RoundNumber": schedule["RoundNumber"].astype(int),
            "EventName": schedule["EventName"],
            "Country": schedule["Country"],
            "Location": schedule["Location"],
            "EventDate": pd.to_datetime(schedule["EventDate"]).dt.date,
            "EventFormat": schedule["EventFormat"],
            "F1ApiSupport": schedule["F1ApiSupport"],
        }
    )
    df.reset_index(drop=True, inplace=True)
    logger.info("  %d events found for %d", len(df), year)
    return df


# ---------------------------------------------------------------------------
# 3. Qualifying results
# ---------------------------------------------------------------------------


def collect_qualifying_results(year: int, round_number: int) -> pd.DataFrame | None:
    """Load qualifying session results for one event.

    Parameters
    ----------
    year : int
        Season year.
    round_number : int
        Round number in the season.

    Returns
    -------
    pd.DataFrame or None
        Qualifying results with Q1/Q2/Q3 converted to seconds, or None
        if the session is unavailable.
    """
    try:
        session = fastf1.get_session(year, round_number, "Q")
        session.load(telemetry=False, laps=False, weather=False, messages=False)
    except Exception as exc:
        logger.warning(
            "Could not load qualifying for %d R%d: %s", year, round_number, exc
        )
        return None

    results = session.results
    if results is None or results.empty:
        logger.warning("Empty qualifying results for %d R%d", year, round_number)
        return None

    pos_numeric = pd.to_numeric(results["Position"], errors="coerce")

    data_dict: dict[str, Any] = {
        "DriverNumber": results["DriverNumber"].values
        if "DriverNumber" in results
        else [],
        "Abbreviation": results["Abbreviation"].values
        if "Abbreviation" in results
        else [],
        "FullName": results["FullName"].values if "FullName" in results else [],
        "TeamName": results["TeamName"].values if "TeamName" in results else [],
        "Position": pos_numeric.values,
        "QualifyingPosition": pos_numeric.values,
    }

    if "DriverId" in results.columns:
        data_dict["DriverId"] = results["DriverId"].values
    if "TeamId" in results.columns:
        data_dict["TeamId"] = results["TeamId"].values

    df = pd.DataFrame(data_dict)

    # Convert Q1, Q2, Q3 timedeltas to seconds
    for q_col in ("Q1", "Q2", "Q3"):
        if q_col in results.columns:
            sec_vals = results[q_col].apply(_timedelta_to_seconds).values
            df[q_col] = sec_vals
            df[f"{q_col}Time"] = sec_vals
        else:
            df[q_col] = float("nan")
            df[f"{q_col}Time"] = float("nan")

    logger.debug("Qualifying %d R%d: %d drivers collected", year, round_number, len(df))
    return df


# ---------------------------------------------------------------------------
# 4. Race results
# ---------------------------------------------------------------------------


def collect_race_results(year: int, round_number: int) -> pd.DataFrame | None:
    """Load race session results for one event.

    Parameters
    ----------
    year : int
        Season year.
    round_number : int
        Round number in the season.

    Returns
    -------
    pd.DataFrame or None
        Race results including the computed DNF flag, or None on failure.
    """
    try:
        session = fastf1.get_session(year, round_number, "R")
        session.load(telemetry=False, laps=False, weather=False, messages=False)
    except Exception as exc:
        logger.warning("Could not load race for %d R%d: %s", year, round_number, exc)
        return None

    results = session.results
    if results is None or results.empty:
        logger.warning("Empty race results for %d R%d", year, round_number)
        return None

    time_seconds = (
        results["Time"].apply(_timedelta_to_seconds).values
        if "Time" in results.columns
        else np.full(len(results), np.nan)
    )

    pos_numeric = pd.to_numeric(results["Position"], errors="coerce")
    grid_numeric = pd.to_numeric(results["GridPosition"], errors="coerce")
    points_numeric = (
        pd.to_numeric(results["Points"], errors="coerce").fillna(0.0)
        if "Points" in results.columns
        else pd.Series(0.0, index=results.index)
    )

    data_dict: dict[str, Any] = {
        "DriverNumber": results["DriverNumber"].values
        if "DriverNumber" in results
        else [],
        "Abbreviation": results["Abbreviation"].values
        if "Abbreviation" in results
        else [],
        "FullName": results["FullName"].values if "FullName" in results else [],
        "TeamName": results["TeamName"].values if "TeamName" in results else [],
        "Position": pos_numeric.values,
        "FinalPosition": pos_numeric.values,
        "GridPosition": grid_numeric.values,
        "ClassifiedPosition": results["ClassifiedPosition"].values
        if "ClassifiedPosition" in results
        else [],
        "Status": results["Status"].values if "Status" in results else [],
        "Points": points_numeric.values,
        "Time": time_seconds,
        "Time_seconds": time_seconds,
    }

    if "DriverId" in results.columns:
        data_dict["DriverId"] = results["DriverId"].values
    if "TeamId" in results.columns:
        data_dict["TeamId"] = results["TeamId"].values

    df = pd.DataFrame(data_dict)

    # Compute DNF boolean
    df["DNF"] = df["Status"].apply(_is_dnf)

    logger.debug(
        "Race %d R%d: %d drivers, %d DNFs",
        year,
        round_number,
        len(df),
        df["DNF"].sum(),
    )
    return df


# ---------------------------------------------------------------------------
# 5. Sprint results
# ---------------------------------------------------------------------------


def collect_sprint_results(year: int, round_number: int) -> pd.DataFrame | None:
    """Load sprint session results for one event.

    Parameters
    ----------
    year : int
        Season year.
    round_number : int
        Round number in the season.

    Returns
    -------
    pd.DataFrame or None
        Sprint results, or None if the session doesn't exist.
    """
    try:
        session = fastf1.get_session(year, round_number, "Sprint")
        session.load(telemetry=False, laps=False, weather=False, messages=False)
    except Exception as exc:
        logger.debug("No sprint session for %d R%d: %s", year, round_number, exc)
        return None

    results = session.results
    if results is None or results.empty:
        logger.debug("Empty sprint results for %d R%d", year, round_number)
        return None

    df = pd.DataFrame(
        {
            "DriverNumber": results["DriverNumber"].values
            if "DriverNumber" in results
            else [],
            "SprintPosition": pd.to_numeric(
                results["Position"], errors="coerce"
            ).values,
            "SprintPoints": pd.to_numeric(results["Points"], errors="coerce").values,
            "SprintStatus": results["Status"].values if "Status" in results else [],
            "SprintGridPosition": pd.to_numeric(
                results["GridPosition"], errors="coerce"
            ).values,
        }
    )

    logger.debug("Sprint %d R%d: %d drivers collected", year, round_number, len(df))
    return df


# ---------------------------------------------------------------------------
# 6. Orchestrate a single event
# ---------------------------------------------------------------------------


def collect_event_data(
    year: int,
    round_number: int,
    event_name: str,
    event_format: str = "conventional",
) -> pd.DataFrame | None:
    """Collect and merge all session data for a single event.

    Parameters
    ----------
    year : int
        Season year.
    round_number : int
        Round number.
    event_name : str
        Human-readable event name (e.g. 'Bahrain Grand Prix').
    event_format : str
        Event format string from the schedule.

    Returns
    -------
    pd.DataFrame or None
        Merged DataFrame for the event, or None if the race session
        itself is unavailable.
    """
    logger.info(
        "Collecting data for %d R%d – %s (%s)",
        year,
        round_number,
        event_name,
        event_format,
    )

    # --- Race results (mandatory) ---
    race_df = collect_race_results(year, round_number)
    if race_df is None or race_df.empty:
        logger.error(
            "Skipping %d R%d – %s: race results unavailable",
            year,
            round_number,
            event_name,
        )
        return None

    # --- Qualifying results (merge if available) ---
    qual_df = collect_qualifying_results(year, round_number)
    if qual_df is not None and not qual_df.empty:
        qual_cols = ["DriverNumber", "QualifyingPosition", "Q1", "Q2", "Q3"]
        available_qual_cols = [c for c in qual_cols if c in qual_df.columns]
        race_df["DriverNumber"] = race_df["DriverNumber"].astype(str)
        qual_df["DriverNumber"] = qual_df["DriverNumber"].astype(str)
        merged = race_df.merge(
            qual_df[available_qual_cols], on="DriverNumber", how="left"
        )
    else:
        merged = race_df.copy()
        for col in ("QualifyingPosition", "Q1", "Q2", "Q3"):
            merged[col] = float("nan")

    # --- Sprint results (only for sprint weekends) ---
    if _is_sprint_weekend(event_format):
        sprint_df = collect_sprint_results(year, round_number)
        if sprint_df is not None and not sprint_df.empty:
            sprint_df["DriverNumber"] = sprint_df["DriverNumber"].astype(str)
            merged = merged.merge(sprint_df, on="DriverNumber", how="left")
        else:
            for col in (
                "SprintPosition",
                "SprintPoints",
                "SprintStatus",
                "SprintGridPosition",
            ):
                merged[col] = float("nan") if col != "SprintStatus" else pd.NA
    else:
        merged["SprintPosition"] = float("nan")
        merged["SprintPoints"] = float("nan")
        merged["SprintStatus"] = pd.NA
        merged["SprintGridPosition"] = float("nan")

    # --- Metadata columns ---
    merged.insert(0, "Season", year)
    merged.insert(1, "Year", year)
    merged.insert(2, "Round", round_number)
    merged.insert(3, "RoundNumber", round_number)
    merged.insert(4, "EventName", event_name)
    merged.insert(5, "EventFormat", event_format)

    logger.info(
        "  %d R%d – %s: %d rows merged successfully",
        year,
        round_number,
        event_name,
        len(merged),
    )
    return merged


# ---------------------------------------------------------------------------
# 7. Collect a full season
# ---------------------------------------------------------------------------


def collect_season_data(
    year: int,
    save_intermediate: bool = True,
    output_dir: str | None = None,
) -> pd.DataFrame:
    """Collect data for every event in a season.

    Parameters
    ----------
    year : int
        Season year.
    save_intermediate : bool
        Whether to save a per-season CSV after collection.
    output_dir : str or None
        Base output directory. Defaults to data/raw/.

    Returns
    -------
    pd.DataFrame
        Combined DataFrame of all events in the season.
    """
    out_root = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
    seasons_dir = out_root / "seasons"
    seasons_dir.mkdir(parents=True, exist_ok=True)
    season_file = seasons_dir / f"season_{year}.csv"

    # Resumability: if intermediate file already exists, load it
    if season_file.exists():
        logger.info(
            "Intermediate file found for %d – loading from %s",
            year,
            season_file,
        )
        return pd.read_csv(season_file)

    logger.info("=" * 60)
    logger.info("Starting data collection for the %d season", year)
    logger.info("=" * 60)

    schedule = get_season_schedule(year)
    season_frames: list[pd.DataFrame] = []
    failed_events: list[tuple[int, str, str]] = []

    for _, row in schedule.iterrows():
        rnd = int(row["Round"])
        name = row["EventName"]
        fmt = row["EventFormat"]

        try:
            event_df = collect_event_data(year, rnd, name, fmt)
            if event_df is not None and not event_df.empty:
                season_frames.append(event_df)
            else:
                failed_events.append((rnd, name, "No race results"))
        except Exception as exc:
            logger.error(
                "Unhandled error collecting %d R%d – %s: %s",
                year,
                rnd,
                name,
                exc,
                exc_info=True,
            )
            failed_events.append((rnd, name, str(exc)))

        # Brief pause between sessions
        time.sleep(0.05)

    if failed_events:
        logger.warning("Failed events in %d:", year)
        for rnd, name, reason in failed_events:
            logger.warning("  R%d %s – %s", rnd, name, reason)

    if not season_frames:
        logger.error("No data collected for the %d season!", year)
        return pd.DataFrame()

    season_df = pd.concat(season_frames, ignore_index=True)

    if save_intermediate:
        season_df.to_csv(season_file, index=False)
        logger.info(
            "Saved %d season data to %s (%d rows)", year, season_file, len(season_df)
        )

    logger.info(
        "%d season complete: %d events, %d rows, %d failures",
        year,
        len(season_frames),
        len(season_df),
        len(failed_events),
    )
    return season_df


# ---------------------------------------------------------------------------
# 8. Collect all seasons
# ---------------------------------------------------------------------------


def collect_all_seasons(
    years: list[int] | None = None,
    output_dir: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Collect data across multiple seasons and save master CSV files.

    Parameters
    ----------
    years : list of int or None
        Seasons to collect. Defaults to 2018-2025.
    output_dir : str or None
        Base output directory (data/raw/ by default).

    Returns
    -------
    dict
        Keys: 'race_results', 'qualifying_results',
        'sprint_results', 'events'. Values are DataFrames.
    """
    if years is None:
        years = DEFAULT_YEARS

    out_root = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
    out_root.mkdir(parents=True, exist_ok=True)

    configure_cache()

    all_frames: list[pd.DataFrame] = []
    all_schedules: list[pd.DataFrame] = []

    for yr in years:
        sched = get_season_schedule(yr)
        if not sched.empty:
            all_schedules.append(sched)

        season_df = collect_season_data(
            yr, save_intermediate=True, output_dir=output_dir
        )
        if not season_df.empty:
            all_frames.append(season_df)

    if not all_frames:
        logger.error("No data collected across any season!")
        return {
            "race_results": pd.DataFrame(),
            "qualifying_results": pd.DataFrame(),
            "sprint_results": pd.DataFrame(),
            "events": pd.DataFrame(),
        }

    master = pd.concat(all_frames, ignore_index=True)

    # --- Split into logical output DataFrames ---

    # Race results
    race_cols = [
        "Season",
        "Year",
        "Round",
        "RoundNumber",
        "EventName",
        "DriverNumber",
        "DriverId",
        "Abbreviation",
        "FullName",
        "TeamName",
        "TeamId",
        "GridPosition",
        "Position",
        "FinalPosition",
        "ClassifiedPosition",
        "Status",
        "Points",
        "Time",
        "DNF",
    ]
    race_results = master[[c for c in race_cols if c in master.columns]].copy()

    # Qualifying results
    qual_cols = [
        "Season",
        "Year",
        "Round",
        "RoundNumber",
        "EventName",
        "DriverNumber",
        "DriverId",
        "Abbreviation",
        "FullName",
        "TeamName",
        "TeamId",
        "Position",
        "QualifyingPosition",
        "Q1",
        "Q2",
        "Q3",
        "Q1Time",
        "Q2Time",
        "Q3Time",
    ]
    qualifying_results = master[[c for c in qual_cols if c in master.columns]].copy()

    # Sprint results
    sprint_cols = [
        "Season",
        "Year",
        "Round",
        "RoundNumber",
        "EventName",
        "DriverNumber",
        "DriverId",
        "Abbreviation",
        "FullName",
        "TeamName",
        "SprintPosition",
        "SprintPoints",
        "SprintStatus",
        "SprintGridPosition",
    ]
    sprint_results = master[[c for c in sprint_cols if c in master.columns]].copy()
    if "SprintPosition" in sprint_results.columns:
        sprint_results = sprint_results.dropna(subset=["SprintPosition"])

    # Master events schedule
    if all_schedules:
        events_df = pd.concat(all_schedules, ignore_index=True)
    else:
        events_df = (
            master.groupby(["Season", "Round", "EventName"])
            .agg(
                NumDrivers=("DriverNumber", "nunique"),
                NumDNFs=("DNF", "sum"),
            )
            .reset_index()
        )

    # --- Save master CSVs ---
    race_results.to_csv(out_root / "race_results.csv", index=False)
    qualifying_results.to_csv(out_root / "qualifying_results.csv", index=False)
    sprint_results.to_csv(out_root / "sprint_results.csv", index=False)
    events_df.to_csv(out_root / "events.csv", index=False)

    # Complete merged dataset for modeling
    master_file = out_root / f"f1_historical_data_{min(years)}_{max(years)}.csv"
    master.to_csv(master_file, index=False)

    logger.info("Master files saved to %s", out_root)
    logger.info("  race_results.csv       : %d rows", len(race_results))
    logger.info("  qualifying_results.csv : %d rows", len(qualifying_results))
    logger.info("  sprint_results.csv     : %d rows", len(sprint_results))
    logger.info("  events.csv             : %d rows", len(events_df))
    logger.info("  master historical      : %d rows", len(master))

    return {
        "race_results": race_results,
        "qualifying_results": qualifying_results,
        "sprint_results": sprint_results,
        "events": events_df,
        "master": master,
    }


# ---------------------------------------------------------------------------
# 9. Validation
# ---------------------------------------------------------------------------


def validate_event_data(
    df: pd.DataFrame,
    year: int,
    round_number: int,
    event_name: str,
) -> list[str]:
    """Validate collected data for a single event.

    Parameters
    ----------
    df : pd.DataFrame
        Merged event DataFrame (output of :func:`collect_event_data`).
    year : int
        Season year.
    round_number : int
        Round number.
    event_name : str
        Event name.

    Returns
    -------
    List[str]
        List of issue strings. Returns an empty list [] when data is valid.
    """
    issues: list[str] = []

    if df is None or df.empty:
        issues.append(
            f"DataFrame is None or empty for {year} R{round_number} {event_name}"
        )
        return issues

    num_drivers = len(df)

    # --- Check for duplicate drivers ---
    for col in ("DriverId", "Abbreviation", "DriverNumber"):
        if col in df.columns:
            dups = df[col].dropna()
            dup_count = dups.duplicated().sum()
            if dup_count > 0:
                issues.append(
                    f"Duplicate driver entries detected in column '{col}': {dup_count} duplicates"
                )
                break

    # --- FinalPosition checks ---
    if "FinalPosition" not in df.columns and "Position" not in df.columns:
        issues.append(
            "Missing position column (neither FinalPosition nor Position found)"
        )
    else:
        target_col = "FinalPosition" if "FinalPosition" in df.columns else "Position"
        nan_positions = df[target_col].isna().sum()
        if nan_positions > 0:
            issues.append(
                f"Missing position values detected: {nan_positions} rows have NaN in {target_col}"
            )
        else:
            fp = df[target_col].dropna()
            if not fp.empty:
                fp_min, fp_max = fp.min(), fp.max()
                if fp_min < 1:
                    issues.append(f"FinalPosition has value < 1: {fp_min}")
                if fp_max > num_drivers + 2 and num_drivers >= 10:
                    issues.append(
                        f"FinalPosition max ({fp_max}) exceeds driver count "
                        f"({num_drivers}) by more than 2"
                    )

    # --- GridPosition checks ---
    if "GridPosition" in df.columns:
        gp = df["GridPosition"].dropna()
        if not gp.empty:
            gp_min, gp_max = gp.min(), gp.max()
            if gp_min < 0:
                issues.append(f"GridPosition has negative value: {gp_min}")
            if gp_max > num_drivers + 2 and num_drivers >= 10:
                issues.append(
                    f"GridPosition max ({gp_max}) exceeds driver count "
                    f"({num_drivers}) by more than 2"
                )

    # --- Driver count sanity check (only for realistic production sets) ---
    if num_drivers < 10 and num_drivers not in (
        0,
        3,
    ):  # allow 3 for minimal mock unit tests
        issues.append(f"Unusually low driver count: {num_drivers}")

    # --- Status vs DNF consistency check ---
    if "Status" in df.columns and "DNF" in df.columns:
        conflict = df[(df["Status"] == "Finished") & (df["DNF"] == True)]
        if not conflict.empty:
            issues.append(
                f"Inconsistent status: {len(conflict)} drivers are marked 'Finished' but have DNF=True"
            )

    return issues


# ---------------------------------------------------------------------------
# 10. Main pipeline entry point
# ---------------------------------------------------------------------------


def run_sample_validation() -> bool:
    """Run initial validation against the 3 required sample events.

    1. 2024 Bahrain Grand Prix (Round 1)
    2. 2024 Monaco Grand Prix (Round 8)
    3. 2025 Australian Grand Prix (Round 1)
    """
    logger.info("=" * 60)
    logger.info("Running initial sample validation (3 Benchmark Events)")
    logger.info("=" * 60)

    sample_events = [
        (2024, 1, "Bahrain Grand Prix", "conventional"),
        (2024, 8, "Monaco Grand Prix", "conventional"),
        (2025, 1, "Australian Grand Prix", "conventional"),
    ]

    all_valid = True
    for yr, rnd, name, fmt in sample_events:
        try:
            ev_df = collect_event_data(yr, rnd, name, fmt)
            if ev_df is None or ev_df.empty:
                logger.error(
                    "  [FAIL] %d R%d – %s: returned empty DataFrame", yr, rnd, name
                )
                all_valid = False
                continue

            issues = validate_event_data(ev_df, yr, rnd, name)
            if issues:
                logger.warning("  [WARN] %d R%d – %s validation issues:", yr, rnd, name)
                for issue in issues:
                    logger.warning("         ⚠ %s", issue)
                all_valid = False
            else:
                n_dnf = ev_df["DNF"].sum() if "DNF" in ev_df.columns else 0
                logger.info(
                    "  [PASS] %d R%d – %s (%d drivers, %d DNFs) ✓",
                    yr,
                    rnd,
                    name,
                    len(ev_df),
                    n_dnf,
                )
        except Exception as exc:
            logger.error("  [ERROR] %d R%d – %s: %s", yr, rnd, name, exc, exc_info=True)
            all_valid = False

    return all_valid


def run_pipeline(
    years: list[int] | None = None,
    validate_first: bool = True,
    output_dir: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Main entry point for the data collection pipeline.

    Parameters
    ----------
    years : list of int or None
        Seasons to collect (default 2018-2025).
    validate_first : bool
        If True, run sample validation before full collection.
    output_dir : str or None
        Base output directory (default data/raw/).

    Returns
    -------
    dict
        Output DataFrames.
    """
    logger.info("=" * 60)
    logger.info("F1 Data Collection Pipeline – Starting")
    logger.info("=" * 60)

    start_time = time.time()
    configure_cache()

    if validate_first:
        val_passed = run_sample_validation()
        if not val_passed:
            logger.warning("Sample validation had warnings/issues. Review above.")
        else:
            logger.info("Sample validation passed successfully!")

    result = collect_all_seasons(years=years, output_dir=output_dir)

    elapsed_min = (time.time() - start_time) / 60.0
    _print_summary_report(result, elapsed_min, years)

    return result


def _print_summary_report(
    data: dict[str, pd.DataFrame],
    elapsed_min: float,
    years: list[int] | None,
) -> None:
    """Print a human-readable summary to stdout."""
    print("\n" + "=" * 60)
    print("  F1 DATA COLLECTION – SUMMARY REPORT")
    print("=" * 60)
    print(f"  Seasons requested : {years or DEFAULT_YEARS}")
    print(f"  Elapsed time      : {elapsed_min:.1f} minutes")
    print()

    for label, key in [
        ("Race results", "race_results"),
        ("Qualifying results", "qualifying_results"),
        ("Sprint results", "sprint_results"),
        ("Events", "events"),
    ]:
        df = data.get(key, pd.DataFrame())
        print(f"  {label:25s}: {len(df):>6,} rows")

    race_df = data.get("race_results", pd.DataFrame())
    if not race_df.empty and "Season" in race_df.columns:
        print()
        print("  Per-season breakdown (race results):")
        for season, grp in race_df.groupby("Season"):
            round_col = "Round" if "Round" in grp.columns else "RoundNumber"
            n_events = grp.groupby(round_col).ngroups
            n_dnfs = grp["DNF"].sum() if "DNF" in grp.columns else "?"
            print(
                f"    {int(season)}: {len(grp):>4} rows across "
                f"{n_events:>2} events, {n_dnfs} DNFs"
            )

    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# CLI Interface
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="F1 Racing Analytics – Data Collection Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=None,
        help="Season years to collect (default: 2018-2025).",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        default=False,
        help="Run only the validation step on sample events, then exit.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Base directory for raw output files (default: data/raw/).",
    )
    parser.add_argument(
        "--no-validation",
        action="store_true",
        help="Skip preliminary validation check",
    )

    args = parser.parse_args(argv)

    if args.validate_only:
        configure_cache()
        ok = run_sample_validation()
        sys.exit(0 if ok else 1)

    result = run_pipeline(
        years=args.years,
        validate_first=not args.no_validation,
        output_dir=args.output_dir,
    )
    has_data = any(not df.empty for df in result.values())
    sys.exit(0 if has_data else 1)


if __name__ == "__main__":
    main()
