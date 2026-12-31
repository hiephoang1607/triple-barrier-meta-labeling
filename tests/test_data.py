import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import adjust_ohlc, clean_bar_data, validate_bar_data


def test_adjust_ohlc():
    dates = pd.date_range("2020-08-25", periods=3, freq="D")
    raw_data = {
        "Open": [500.0, 504.0, 127.0],
        "High": [510.0, 515.0, 130.0],
        "Low": [495.0, 498.0, 125.0],
        "Close": [500.0, 500.0, 128.0],
        "Adj Close": [125.0, 125.0, 128.0],
        "Volume": [1000, 1200, 4500],
    }
    df = pd.DataFrame(raw_data, index=dates)
    adj_df = adjust_ohlc(df)

    assert adj_df.loc["2020-08-25", "Open"] == pytest.approx(125.0)
    assert adj_df.loc["2020-08-25", "Close"] == pytest.approx(125.0)


def test_clean_bar_data_nan_and_timezone():
    dates = pd.to_datetime(
        ["2023-01-03", "2023-01-04", "2023-01-04", "2023-01-05"]
    )
    raw_data = {
        "Open": [100.0, np.nan, 102.0, 103.0],
        "High": [105.0, 106.0, 106.0, 108.0],
        "Low": [99.0, 101.0, 101.0, 102.0],
        "Close": [104.0, 105.0, 105.0, 107.0],
        "Volume": [1000, 1500, 1500, 2000],
    }
    df = pd.DataFrame(raw_data, index=dates)

    cleaned_df = clean_bar_data(df, tz="America/New_York")

    assert str(cleaned_df.index.tz) == "America/New_York"
    assert len(cleaned_df) == 3
    assert not cleaned_df.isna().any().any()
    assert validate_bar_data(cleaned_df)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))