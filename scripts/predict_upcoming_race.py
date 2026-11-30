#!/usr/bin/env python3
"""
CLI Tool: Predict Future / Upcoming F1 Race Finishing Position.
Allows user to input driver, constructor, starting grid, qualifying rank, and pre-race features
to predict expected finishing position, status, confidence intervals, and podium probability.

Usage example:
    python scripts/predict_upcoming_race.py --driver leclerc --team Ferrari --grid 4 --qualifying 4 --event "Monaco Grand Prix"
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd

from app.utils.future_predictor import (
    build_future_race_input,
    predict_future_race,
)


def load_dataset_references() -> pd.DataFrame:
    """Load reference historical feature datasets for baseline profiling."""
    data_dir = PROJECT_ROOT / "data" / "processed"
    files = ["train_features.csv", "val_features.csv", "test_features.csv"]
    dfs = []
    for f in files:
        p = data_dir / f
        if p.exists():
            dfs.append(pd.read_csv(p))
    if dfs:
        return pd.concat(dfs, ignore_index=True)
    return pd.DataFrame()


def parse_args():
    parser = argparse.ArgumentParser(
        description="F1 Upcoming Race Pre-Race Finishing Position Predictor"
    )
    parser.add_argument(
        "--driver",
        type=str,
        default="leclerc",
        help="Driver ID (e.g. leclerc, hamilton, max_verstappen, norris, piastri, russell)",
    )
    parser.add_argument(
        "--team",
        type=str,
        default="Ferrari",
        help="Constructor name (e.g. Ferrari, McLaren, Red Bull Racing, Mercedes, Aston Martin)",
    )
    parser.add_argument(
        "--grid",
        type=float,
        default=4.0,
        help="Starting grid position (1-20)",
    )
    parser.add_argument(
        "--qualifying",
        type=float,
        default=4.0,
        help="Qualifying position (1-20)",
    )
    parser.add_argument(
        "--event",
        type=str,
        default="Monaco Grand Prix",
        help="Grand Prix event name",
    )
    parser.add_argument(
        "--driver-form",
        type=float,
        default=None,
        help="Override: Driver rolling recent form (recent avg finish)",
    )
    parser.add_argument(
        "--team-form",
        type=float,
        default=None,
        help="Override: Constructor rolling recent form (10-race avg finish)",
    )
    parser.add_argument(
        "--teammate-delta",
        type=float,
        default=0.0,
        help="Starting grid delta relative to teammate (negative = qualified ahead of teammate)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    model_path = PROJECT_ROOT / "models" / "final_model" / "final_pipeline.pkl"
    if not model_path.exists():
        print(f"Error: Production model artifact not found at {model_path}")
        sys.exit(1)

    print("=" * 70)
    print("🏎️  F1 RACING PRE-RACE PREDICTION SYSTEM — UPCOMING RACE INFERENCE")
    print("=" * 70)

    # 1. Load production pipeline
    payload = joblib.load(model_path)
    pipeline = payload["pipeline"]
    model_name = payload.get("metadata", {}).get("model_name", "Ridge_Production_Final")
    print(f"Loaded Production Pipeline: {model_name}")

    # 2. Load historical feature references for baseline retrieval
    ref_df = load_dataset_references()

    driver_overrides = {}
    if args.driver_form is not None:
        driver_overrides["DriverRecentForm3"] = args.driver_form
        driver_overrides["DriverRecentForm5"] = args.driver_form

    team_overrides = {}
    if args.team_form is not None:
        team_overrides["ConstructorRecentForm5"] = args.team_form
        team_overrides["ConstructorRecentForm10"] = args.team_form

    additional_overrides = {
        "TeammateGridDelta": float(args.teammate_delta),
    }

    # 3. Build complete 46-feature input matrix
    df_input = build_future_race_input(
        driver_id=args.driver.lower().replace(" ", "_"),
        constructor=args.team,
        grid_position=args.grid,
        qualifying_position=args.qualifying,
        event_name=args.event,
        driver_history_override=driver_overrides if driver_overrides else None,
        constructor_history_override=team_overrides if team_overrides else None,
        additional_features_override=additional_overrides,
        reference_df=ref_df,
    )

    # 4. Generate predictions
    res = predict_future_race(pipeline, df_input)

    # 5. Display formatted report
    print("\n--- INPUT DRIVER & EVENT DETAILS ---")
    print(f"  Driver:               {res['Driver']} ({res['DriverId']})")
    print(f"  Constructor:          {res['Constructor']}")
    print(f"  Grand Prix Event:     {res['EventName']}")
    print(f"  Starting Grid:        P{res['GridPosition']:.0f}")
    print(f"  Qualifying Rank:      P{res['QualifyingPosition']:.0f}")
    print(f"  Teammate Grid Delta:  {args.teammate_delta:+.1f} positions")

    print("\n--- HISTORICAL BASELINE INPUT SIGNALS ---")
    print(
        f"  Driver Career Avg Finish:    P{df_input['DriverCareerAvgFinish'].iloc[0]:.2f}"
    )
    print(
        f"  Driver Recent Form (5 GPs):  P{df_input['DriverRecentForm5'].iloc[0]:.2f}"
    )
    print(
        f"  Driver Career Podium Rate:   {df_input['DriverCareerPodiumRate'].iloc[0] * 100:.1f}%"
    )
    print(
        f"  Team Recent Form (10 GPs):   P{df_input['ConstructorRecentForm10'].iloc[0]:.2f}"
    )
    print(
        f"  Team Career Win Rate:        {df_input['ConstructorCareerWinRate'].iloc[0] * 100:.1f}%"
    )
    print(
        f"  Qualifying Pace Ratio:       {df_input['QualifyingPaceRatio'].iloc[0]:.4f}"
    )

    print("\n" + "=" * 70)
    print("🔮 PREDICTED OUTCOME (PRE-RACE EXPECTED)")
    print("=" * 70)
    print(
        f"  Predicted Finishing Position:  P{res['PredictedPosition']:.2f}  (Rounded: P{res['RoundedPosition']})"
    )
    net_str = (
        f"+{res['NetDelta']:.2f} spots"
        if res["NetDelta"] > 0
        else f"{res['NetDelta']:.2f} spots"
    )
    print(f"  Expected Grid Delta:           {net_str}")
    print(f"  Expected Race Status:          {res['ExpectedStatus']}")
    print(
        f"  80% Confidence Interval:       P{res['CI_80'][0]:.1f} to P{res['CI_80'][1]:.1f}"
    )
    print(
        f"  90% Confidence Interval:       P{res['CI_90'][0]:.1f} to P{res['CI_90'][1]:.1f}"
    )
    print(f"  Podium Probability (Top 3):    {res['PodiumProbability']}%")
    print(f"  Points Probability (Top 10):   {res['PointsProbability']}%")
    print(f"  Win Probability (P1):          {res['WinProbability']}%")
    print(
        f"  Empirical DNF Risk:            {res['DNFRiskPercent']}% ({res['DNFBucket']})"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()
