"""
Comprehensive unit tests for the F1 data collection module.

All tests run offline - network access is mocked where needed.
"""

import math
import os
import sys
from datetime import timedelta
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# Ensure project root is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.data_collection import (
    _is_dnf,
    _timedelta_to_seconds,
    collect_qualifying_results,
    collect_race_results,
    configure_cache,
    validate_event_data,
)

# ---------------------------------------------------------------------------
# Helper: build a minimal mock session.results DataFrame
# ---------------------------------------------------------------------------


def _make_race_results(**overrides):
    """Return a DataFrame mimicking session.results for a race."""
    defaults = {
        "DriverNumber": ["1", "11", "44"],
        "Abbreviation": ["VER", "PER", "HAM"],
        "DriverId": ["max_verstappen", "perez", "hamilton"],
        "TeamName": ["Red Bull Racing", "Red Bull Racing", "Mercedes"],
        "TeamId": ["red_bull", "red_bull", "mercedes"],
        "FirstName": ["Max", "Sergio", "Lewis"],
        "LastName": ["Verstappen", "Perez", "Hamilton"],
        "FullName": ["Max Verstappen", "Sergio Perez", "Lewis Hamilton"],
        "CountryCode": ["NED", "MEX", "GBR"],
        "Position": [1.0, 2.0, 3.0],
        "ClassifiedPosition": ["1", "2", "3"],
        "GridPosition": [1.0, 3.0, 2.0],
        "Q1": [pd.NaT, pd.NaT, pd.NaT],
        "Q2": [pd.NaT, pd.NaT, pd.NaT],
        "Q3": [pd.NaT, pd.NaT, pd.NaT],
        "Time": [
            timedelta(hours=1, minutes=30, seconds=10.123),
            timedelta(hours=1, minutes=30, seconds=15.456),
            timedelta(hours=1, minutes=30, seconds=20.789),
        ],
        "Status": ["Finished", "Finished", "Finished"],
        "Points": [25.0, 18.0, 15.0],
        "Laps": [57, 57, 57],
    }
    defaults.update(overrides)
    return pd.DataFrame(defaults)


def _make_qualifying_results(**overrides):
    """Return a DataFrame mimicking session.results for qualifying."""
    defaults = {
        "DriverNumber": ["1", "11", "44"],
        "Abbreviation": ["VER", "PER", "HAM"],
        "DriverId": ["max_verstappen", "perez", "hamilton"],
        "TeamName": ["Red Bull Racing", "Red Bull Racing", "Mercedes"],
        "TeamId": ["red_bull", "red_bull", "mercedes"],
        "FirstName": ["Max", "Sergio", "Lewis"],
        "LastName": ["Verstappen", "Perez", "Hamilton"],
        "FullName": ["Max Verstappen", "Sergio Perez", "Lewis Hamilton"],
        "CountryCode": ["NED", "MEX", "GBR"],
        "Position": [1.0, 2.0, 3.0],
        "ClassifiedPosition": ["1", "2", "3"],
        "GridPosition": [0.0, 0.0, 0.0],
        "Q1": [
            timedelta(minutes=1, seconds=30, milliseconds=123),
            timedelta(minutes=1, seconds=30, milliseconds=456),
            timedelta(minutes=1, seconds=30, milliseconds=789),
        ],
        "Q2": [
            timedelta(minutes=1, seconds=29, milliseconds=500),
            timedelta(minutes=1, seconds=29, milliseconds=800),
            timedelta(minutes=1, seconds=30, milliseconds=100),
        ],
        "Q3": [
            timedelta(minutes=1, seconds=29, milliseconds=100),
            timedelta(minutes=1, seconds=29, milliseconds=300),
            timedelta(minutes=1, seconds=29, milliseconds=600),
        ],
        "Time": [pd.NaT, pd.NaT, pd.NaT],
        "Status": ["Finished", "Finished", "Finished"],
        "Points": [0.0, 0.0, 0.0],
        "Laps": [0, 0, 0],
    }
    defaults.update(overrides)
    return pd.DataFrame(defaults)


def _mock_session(results_df):
    """Create a mock Session whose .results returns *results_df*."""
    session = MagicMock()
    session.results = results_df
    session.event = MagicMock()
    session.event.__getitem__ = lambda self, key: {
        "EventName": "Bahrain Grand Prix",
        "EventFormat": "conventional",
        "RoundNumber": 1,
        "Country": "Bahrain",
        "Location": "Sakhir",
    }.get(key, "")
    return session


# ===================================================================
# 1. _timedelta_to_seconds
# ===================================================================


class TestTimedeltaToSeconds:
    """Tests for the timedelta → float seconds helper."""

    def test_positive_timedelta(self):
        td = timedelta(minutes=1, seconds=30, milliseconds=500)
        result = _timedelta_to_seconds(td)
        assert result == pytest.approx(90.5, abs=1e-6)

    def test_zero_timedelta(self):
        td = timedelta(0)
        result = _timedelta_to_seconds(td)
        assert result == pytest.approx(0.0)

    def test_large_timedelta(self):
        td = timedelta(hours=1, minutes=30, seconds=10, milliseconds=123)
        result = _timedelta_to_seconds(td)
        assert result == pytest.approx(5410.123, abs=1e-3)

    def test_nat_returns_nan(self):
        result = _timedelta_to_seconds(pd.NaT)
        assert result is None or (isinstance(result, float) and math.isnan(result))

    def test_none_returns_nan(self):
        result = _timedelta_to_seconds(None)
        assert result is None or (isinstance(result, float) and math.isnan(result))

    def test_numpy_timedelta(self):
        td = np.timedelta64(90500, "ms")  # 90.5 seconds
        result = _timedelta_to_seconds(pd.Timedelta(td))
        assert result == pytest.approx(90.5, abs=1e-3)


# ===================================================================
# 2-4. _is_dnf
# ===================================================================


class TestIsDnf:
    """Tests for DNF detection."""

    # 2. Finished → False
    def test_is_dnf_finished(self):
        assert _is_dnf("Finished") is False

    # 3. Lapped cars → False
    def test_is_dnf_lapped(self):
        assert _is_dnf("Lapped") is False

    def test_is_dnf_plus_one_lap(self):
        assert _is_dnf("+1 Lap") is False

    def test_is_dnf_plus_two_laps(self):
        assert _is_dnf("+2 Laps") is False

    def test_is_dnf_plus_n_laps(self):
        assert _is_dnf("+5 Laps") is False

    # 4. Genuine DNFs → True
    def test_is_dnf_retired(self):
        assert _is_dnf("Retired") is True

    def test_is_dnf_collision(self):
        assert _is_dnf("Collision") is True

    def test_is_dnf_engine(self):
        assert _is_dnf("Engine") is True

    def test_is_dnf_power_unit(self):
        assert _is_dnf("Power Unit") is True

    def test_is_dnf_gearbox(self):
        assert _is_dnf("Gearbox") is True

    def test_is_dnf_brakes(self):
        assert _is_dnf("Brakes") is True

    def test_is_dnf_accident(self):
        assert _is_dnf("Accident") is True

    def test_is_dnf_spun_off(self):
        assert _is_dnf("Spun off") is True


# ===================================================================
# 5-7. validate_event_data
# ===================================================================


class TestValidateEventData:
    """Tests for the validation helper."""

    @staticmethod
    def _valid_df():
        """Minimal valid event DataFrame."""
        return pd.DataFrame(
            {
                "Year": [2024, 2024, 2024],
                "RoundNumber": [1, 1, 1],
                "EventName": ["Bahrain Grand Prix"] * 3,
                "DriverId": ["max_verstappen", "perez", "hamilton"],
                "Abbreviation": ["VER", "PER", "HAM"],
                "TeamId": ["red_bull", "red_bull", "mercedes"],
                "GridPosition": [1.0, 3.0, 2.0],
                "FinalPosition": [1.0, 2.0, 3.0],
                "QualifyingPosition": [1.0, 3.0, 2.0],
                "Status": ["Finished", "Finished", "Finished"],
                "DNF": [False, False, False],
                "Points": [25.0, 18.0, 15.0],
            }
        )

    # 5. Valid data passes
    def test_validate_event_data_valid(self):
        df = self._valid_df()
        issues = validate_event_data(df, 2024, 1, "Bahrain Grand Prix")
        # Should return an empty list (or falsy) when data is valid
        assert not issues, f"Unexpected issues: {issues}"

    # 6. Duplicate driver entries detected
    def test_validate_event_data_duplicates(self):
        df = self._valid_df()
        # Duplicate the first row
        df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
        issues = validate_event_data(df, 2024, 1, "Bahrain Grand Prix")
        assert issues  # Should be non-empty
        joined = " ".join(str(i).lower() for i in issues)
        assert "duplicate" in joined

    # 7. Missing positions detected
    def test_validate_event_data_missing_positions(self):
        df = self._valid_df()
        df.loc[0, "FinalPosition"] = np.nan
        issues = validate_event_data(df, 2024, 1, "Bahrain Grand Prix")
        assert issues  # Should be non-empty
        joined = " ".join(str(i).lower() for i in issues)
        assert "position" in joined or "missing" in joined or "nan" in joined


# ===================================================================
# 8. configure_cache
# ===================================================================


class TestConfigureCache:
    """Tests for cache directory setup."""

    def test_configure_cache_creates_directory(self, tmp_path):
        cache_dir = str(tmp_path / "f1_cache")
        with patch("src.data_collection.fastf1") as mock_ff1:
            configure_cache(cache_dir)
            assert os.path.isdir(cache_dir)
            # Verify that fastf1 cache was enabled
            mock_ff1.Cache.enable_cache.assert_called_once_with(cache_dir)

    def test_configure_cache_existing_directory(self, tmp_path):
        cache_dir = str(tmp_path / "f1_cache")
        os.makedirs(cache_dir)
        with patch("src.data_collection.fastf1") as mock_ff1:
            configure_cache(cache_dir)
            assert os.path.isdir(cache_dir)
            mock_ff1.Cache.enable_cache.assert_called_once_with(cache_dir)


# ===================================================================
# 9. collect_race_results (mock-based)
# ===================================================================


class TestCollectRaceResults:
    """Mock-based tests verifying field extraction from race results."""

    @patch("src.data_collection.fastf1")
    def test_collect_race_results_fields(self, mock_ff1):
        results_df = _make_race_results()
        session = _mock_session(results_df)
        mock_ff1.get_session.return_value = session

        df = collect_race_results(2024, 1)

        # Should have called get_session with correct args
        mock_ff1.get_session.assert_called_once_with(2024, 1, "R")
        session.load.assert_called_once()

        # Verify extracted fields
        assert len(df) == 3
        assert list(df["Abbreviation"]) == ["VER", "PER", "HAM"]
        assert list(df["Position"]) == [1.0, 2.0, 3.0]
        assert list(df["GridPosition"]) == [1.0, 3.0, 2.0]
        assert list(df["Status"]) == ["Finished", "Finished", "Finished"]

    @patch("src.data_collection.fastf1")
    def test_collect_race_results_dnf_driver(self, mock_ff1):
        results_df = _make_race_results(
            Status=["Finished", "Retired", "Finished"],
            Position=[1.0, np.nan, 2.0],
            ClassifiedPosition=["1", "R", "2"],
        )
        session = _mock_session(results_df)
        mock_ff1.get_session.return_value = session

        df = collect_race_results(2024, 1)

        assert len(df) == 3
        # Retired driver should be identifiable
        assert df.iloc[1]["Status"] == "Retired"

    @patch("src.data_collection.fastf1")
    def test_collect_race_results_time_conversion(self, mock_ff1):
        results_df = _make_race_results()
        session = _mock_session(results_df)
        mock_ff1.get_session.return_value = session

        df = collect_race_results(2024, 1)

        # Time column should exist (possibly converted to seconds)
        assert (
            "Time" in df.columns
            or "RaceTime" in df.columns
            or "Time_seconds" in df.columns
        )


# ===================================================================
# 10. collect_qualifying_results (mock-based)
# ===================================================================


class TestCollectQualifyingResults:
    """Mock-based tests verifying field extraction from qualifying results."""

    @patch("src.data_collection.fastf1")
    def test_collect_qualifying_results_fields(self, mock_ff1):
        results_df = _make_qualifying_results()
        session = _mock_session(results_df)
        mock_ff1.get_session.return_value = session

        df = collect_qualifying_results(2024, 1)

        mock_ff1.get_session.assert_called_once_with(2024, 1, "Q")
        session.load.assert_called_once()

        assert len(df) == 3
        assert list(df["Abbreviation"]) == ["VER", "PER", "HAM"]
        assert list(df["Position"]) == [1.0, 2.0, 3.0]

    @patch("src.data_collection.fastf1")
    def test_collect_qualifying_results_q_times(self, mock_ff1):
        results_df = _make_qualifying_results()
        session = _mock_session(results_df)
        mock_ff1.get_session.return_value = session

        df = collect_qualifying_results(2024, 1)

        # Q1/Q2/Q3 should be present (raw or converted to seconds)
        q_cols = [c for c in df.columns if c.startswith("Q")]
        assert len(q_cols) >= 3, f"Expected Q1/Q2/Q3 columns, got: {q_cols}"

    @patch("src.data_collection.fastf1")
    def test_collect_qualifying_results_position_extraction(self, mock_ff1):
        results_df = _make_qualifying_results(
            Position=[1.0, 5.0, 10.0],
        )
        session = _mock_session(results_df)
        mock_ff1.get_session.return_value = session

        df = collect_qualifying_results(2024, 1)

        assert list(df["Position"]) == [1.0, 5.0, 10.0]


# ===================================================================
# Run with: pytest tests/data_collection/ -v
# ===================================================================
