from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.volatility import (
    compare_volatilities,
    get_daily_vol_afml,
    get_yang_zhang_vol,
)


@pytest.fixture
def sample_ohlcv_df():
    """Tạo dữ liệu OHLCV giả lập 50 ngày."""
    np.random.seed(42)
    dates = pd.date_range("2023-01-01", periods=50, freq="D")
    close = 100 + np.cumsum(np.random.normal(0, 1, 50))
    open_p = close + np.random.normal(0, 0.5, 50)
    high = np.maximum(open_p, close) + np.abs(np.random.normal(0, 0.5, 50))
    low = np.minimum(open_p, close) - np.abs(np.random.normal(0, 0.5, 50))

    df = pd.DataFrame(
        {"Open": open_p, "High": high, "Low": low, "Close": close}, index=dates
    )
    return df


def test_yang_zhang_calculation_and_shift(sample_ohlcv_df):
    vol_yz_shifted = get_yang_zhang_vol(
        sample_ohlcv_df, window=10, shift_periods=1
    )
    vol_yz_unshifted = get_yang_zhang_vol(
        sample_ohlcv_df, window=10, shift_periods=0
    )

    # 1. Kiểm tra shift(1)
    assert vol_yz_shifted.iloc[11] == pytest.approx(vol_yz_unshifted.iloc[10])

    # 2. Volatility luôn >= 0
    valid_vols = vol_yz_shifted.dropna()
    assert (valid_vols >= 0).all()

    # 3. Mốc thời gian đầu tiên phải là NaN do window và shift
    assert vol_yz_shifted.iloc[0:10].isna().all()


def test_volatility_comparison(sample_ohlcv_df):
    vol_yz = get_yang_zhang_vol(sample_ohlcv_df, window=10, shift_periods=1)
    vol_ewm = get_daily_vol_afml(
        sample_ohlcv_df["Close"], lookback=10, shift_periods=1
    )

    metrics = compare_volatilities(vol_yz, vol_ewm)

    assert "pearson_correlation" in metrics
    assert "mean_ratio_yz_to_ewm" in metrics
    # Mối tương quan giữa 2 chuỗi Volatility phải là dương
    assert metrics["pearson_correlation"] > 0

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))