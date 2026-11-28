# %% [markdown]
# # 01 – F1 Data Collection Pipeline
#
# This notebook demonstrates the data collection pipeline built on top of
# **FastF1 3.9.2**.  It fetches season schedules, qualifying results, race
# results, and sprint results, then stores them as CSV files under `data/raw/`.
#
# Run cells interactively in VS Code (Python Interactive Window) or execute
# the entire script end-to-end.

# %%  Imports and FastF1 setup
import sys
import os
import warnings

import pandas as pd
import numpy as np

# Ensure project root is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_collection import (
    configure_cache,
    get_season_schedule,
    collect_event_data,
    validate_event_data,
    run_pipeline,
)

warnings.filterwarnings('ignore', category=FutureWarning)

# Configure the FastF1 disk cache (speeds up repeated loads)
CACHE_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'cache')
configure_cache(CACHE_DIR)
print(f"FastF1 cache directory: {os.path.abspath(CACHE_DIR)}")

# %% Load and display the 2024 season schedule
schedule_2024 = get_season_schedule(2024)
print(f"2024 season: {len(schedule_2024)} events")
print()
print(schedule_2024[['RoundNumber', 'EventName', 'Country',
                      'Location', 'EventFormat', 'EventDate']].to_string(index=False))

# %% Collect sample event data – 2024 Bahrain GP (Round 1)
SAMPLE_YEAR = 2024
SAMPLE_ROUND = 1

# Find the event metadata from the schedule
event_row = schedule_2024[schedule_2024['RoundNumber'] == SAMPLE_ROUND].iloc[0]
event_name = event_row['EventName']
event_format = event_row['EventFormat']

print(f"Collecting data for: {event_name} ({event_format})")
event_df = collect_event_data(SAMPLE_YEAR, SAMPLE_ROUND, event_name, event_format)
print(f"Rows collected: {len(event_df)}")
print(event_df.head())

# %% Inspect race results structure
race_cols = [c for c in event_df.columns if 'Race' in c or c in
             ('FinalPosition', 'GridPosition', 'Status', 'DNF', 'Points')]
print("Race-related columns:")
print(event_df[race_cols].head(10).to_string())

# %% Inspect qualifying results structure
qual_cols = [c for c in event_df.columns if c.startswith('Q') or 'Qualifying' in c]
print("Qualifying-related columns:")
if qual_cols:
    print(event_df[qual_cols].head(10).to_string())
else:
    print("(No qualifying columns found – they may be merged differently)")

# %% Validate collected data
issues = validate_event_data(event_df, SAMPLE_YEAR, SAMPLE_ROUND, event_name)
if issues:
    print("⚠️  Validation issues found:")
    for issue in issues:
        print(f"  • {issue}")
else:
    print("✅  Data passed all validation checks.")

# %% Load saved datasets from data/raw/
RAW_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')
saved_files = []
if os.path.isdir(RAW_DIR):
    saved_files = [f for f in os.listdir(RAW_DIR) if f.endswith('.csv')]
    print(f"Found {len(saved_files)} saved CSV files in data/raw/:")
    for f in sorted(saved_files):
        fpath = os.path.join(RAW_DIR, f)
        size_kb = os.path.getsize(fpath) / 1024
        print(f"  {f:45s}  {size_kb:8.1f} KB")
else:
    print("No data/raw/ directory yet. Run the full pipeline first.")

# %% Basic dataset statistics and summary
if saved_files:
    # Load the first CSV as an example
    sample_path = os.path.join(RAW_DIR, sorted(saved_files)[0])
    sample_df = pd.read_csv(sample_path)
    print(f"\nSample file: {os.path.basename(sample_path)}")
    print(f"  Shape : {sample_df.shape}")
    print(f"  Columns: {list(sample_df.columns)}")
    print()
    print(sample_df.describe(include='all').transpose()
          .to_string(max_cols=8))
else:
    print("No saved datasets to summarise.")

# %% Data quality checks
def run_quality_checks(df: pd.DataFrame, label: str = "dataset"):
    """Run basic quality checks and print a report."""
    print(f"\n{'='*60}")
    print(f" Quality Report: {label}")
    print(f"{'='*60}")

    n_rows = len(df)
    print(f"Total rows       : {n_rows}")

    # Missing values per column
    missing = df.isnull().sum()
    missing_pct = (missing / n_rows * 100).round(1)
    cols_with_missing = missing[missing > 0]
    if len(cols_with_missing):
        print("\nColumns with missing values:")
        for col in cols_with_missing.index:
            print(f"  {col:35s}  {missing[col]:4d}  ({missing_pct[col]:.1f}%)")
    else:
        print("\nNo missing values ✅")

    # Duplicate rows
    n_dupes = df.duplicated().sum()
    print(f"\nDuplicate rows   : {n_dupes}")

    # DNF rate (if column exists)
    if 'DNF' in df.columns:
        dnf_rate = df['DNF'].mean() * 100
        print(f"DNF rate         : {dnf_rate:.1f}%")

    # Position range
    for col in ('FinalPosition', 'GridPosition', 'QualifyingPosition'):
        if col in df.columns:
            valid = df[col].dropna()
            if len(valid):
                print(f"{col:22s} range: {valid.min():.0f} – {valid.max():.0f}")

    print()


if saved_files:
    for fname in sorted(saved_files)[:3]:  # check first 3 files
        fpath = os.path.join(RAW_DIR, fname)
        run_quality_checks(pd.read_csv(fpath), label=fname)
else:
    # Run checks on the sample we just collected
    run_quality_checks(event_df, label=f"{event_name} ({SAMPLE_YEAR})")

# %% Full pipeline run (uncomment to execute)
# Uncomment the lines below to run the full collection pipeline for a
# range of seasons. This will take several minutes per season due to
# API rate limits.
#
# YEARS = range(2019, 2025)
# for year in YEARS:
#     print(f"\n{'='*60}")
#     print(f" Collecting season {year}")
#     print(f"{'='*60}")
#     run_pipeline(year, output_dir=os.path.join('..', 'data', 'raw'))
#
# print("\n✅ Pipeline complete.")
