from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.features import (
    align_event_features,
    find_min_ffd_d,
    frac_diff_ffd,
    generate_all_features,
    get_weights_ffd,
    validate_features,
)

from src.features import build_calendar_and_regime_features

def _random_bars(n: int = 160, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Lưu như dữ liệu thật: 00:00 UTC -> 19:00/20:00 New York ngày hôm trước
    idx = pd.bdate_range("2021-01-04", periods=n, tz="UTC").tz_convert("America/New_York")
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, n)))
    open_ = close * np.exp(rng.normal(0.0, 0.01, n))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.012, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.012, n)))
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close,
         "vol_yang_zhang": np.full(n, 0.02)},
        index=idx,
    )

def test_calendar_features_use_trading_date():
    bars = _random_bars(10)
    cal = build_calendar_and_regime_features(bars)
    true_dow = bars.index.tz_convert("UTC").day_of_week.to_numpy()
    assert (true_dow <= 4).all()
    np.testing.assert_allclose(cal["cal_dow_sin"].to_numpy(), np.sin(2 * np.pi * true_dow / 5.0))


def _make_synthetic_market(n_bars: int = 260, seed: int = 42):
    """Tạo dữ liệu giả lập chuẩn OHLCV + SPY + VIX có múi giờ America/New_York."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_bars, tz="America/New_York")

    ret_aapl = rng.normal(0.0005, 0.018, size=n_bars)
    close = 120.0 * np.exp(np.cumsum(ret_aapl))
    open_p = close * np.exp(rng.normal(0.0, 0.004, size=n_bars))
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.0, 0.007, size=n_bars)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.0, 0.007, size=n_bars)))
    volume = rng.integers(40_000_000, 120_000_000, size=n_bars).astype(float)

    df_bars = pd.DataFrame(
        {
            "Open": open_p,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
            "vol_yang_zhang": pd.Series(ret_aapl).rolling(20).std().bfill().to_numpy(),
            "vol_ewm_afml": pd.Series(ret_aapl).ewm(span=50).std().bfill().to_numpy(),
        },
        index=dates,
    )

    ret_spy = 0.7 * ret_aapl + rng.normal(0.0003, 0.01, size=n_bars)
    spy_close = pd.Series(370.0 * np.exp(np.cumsum(ret_spy)), index=dates, name="SPY")
    vix_close = pd.Series(
        np.clip(20.0 - 150.0 * ret_spy + rng.normal(0.0, 1.0, size=n_bars), 11.0, 65.0),
        index=dates,
        name="VIX",
    )
    return df_bars, spy_close, vix_close


def test_fracdiff_ffd_stationarity_and_weights():
    """Kiểm tra trọng số FFD và khả năng tìm d_min giúp bước ngẫu nhiên đạt tính dừng."""
    w = get_weights_ffd(d=0.4, thres=1e-4)
    assert w[-1] == pytest.approx(1.0)
    assert len(w) > 5

    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2020-01-01", periods=300, tz="America/New_York")
    # Tạo chuỗi non-stationary random walk
    log_p = pd.Series(np.cumsum(rng.normal(0.001, 0.02, size=300)) + 4.5, index=dates)

    d_opt, meta = find_min_ffd_d(log_p, p_val_thres=0.05, thres=1e-4)
    assert 0.05 <= d_opt <= 1.0
    assert meta["selected"]["p_value"] < 0.05

    fd_series = frac_diff_ffd(log_p, d=d_opt, thres=1e-4).dropna()
    expected_length = len(log_p) - meta["selected"]["window_width"] + 1
    assert len(fd_series) == expected_length
    assert len(fd_series) > 30


def test_generate_500_plus_features_and_validate():
    """Kiểm định sinh đủ >= 500 đặc trưng và căn chỉnh sạch NaN tại tập sự kiện t0."""
    df_bars, spy_close, vix_close = _make_synthetic_market(n_bars=260, seed=42)
    feat_cfg = {
        "windows": [5, 10, 20, 50, 100],
        "fracdiff": {"calibration_end_date": None},
    }

    features_all, summary_meta = generate_all_features(
        df_bars=df_bars,
        spy_close=spy_close,
        vix_close=vix_close,
        feat_cfg=feat_cfg,
    )

    total_feats = summary_meta["feature_counts_by_group"]["total_features"]
    assert total_feats >= 500
    assert features_all.shape[1] == total_feats
    assert str(features_all.index.tz) == "America/New_York"

    # Tạo bảng nhãn sự kiện giả lập sau warmup (từ bar 130 trở đi)
    evt_idx = df_bars.index[130::5]
    weighted_labels_df = pd.DataFrame(
        {
            "t1": df_bars.index[135::5][: len(evt_idx)],
            "trgt": 0.015,
            "ret": 0.02,
            "bin": 1,
            "sample_weight": 1.0,
        },
        index=evt_idx,
    )

    event_dataset = align_event_features(
        features_all=features_all,
        weighted_labels_df=weighted_labels_df,
        max_warmup_bars=120,
    )
    feature_cols = list(features_all.columns)
    assert validate_features(features_all, event_dataset, feature_cols, min_feature_count=500)


def test_features_strict_causality_no_lookahead():
    """Kiểm định nhân quả nghiêm ngặt: thay đổi dữ liệu sau t* KHÔNG làm đổi bất kỳ

    feature nào tại thời điểm <= t*.
    """
    df_bars, spy_close, vix_close = _make_synthetic_market(n_bars=220, seed=101)
    # Cố định d_grid=[0.4] để kiểm tra thuần túy tính nhân quả của phép biến đổi
    feat_cfg = {
        "windows": [5, 10, 20, 50, 100],
        "fracdiff": {"d_grid": [0.4], "calibration_end_date": None},
    }

    feats_orig, _ = generate_all_features(df_bars, spy_close, vix_close, feat_cfg)

    cutoff_pos = 160
    cutoff_ts = df_bars.index[cutoff_pos]

    # Biến đổi mạnh giá và khối lượng ở tương lai (> cutoff_ts)
    df_mod = df_bars.copy()
    df_mod.iloc[cutoff_pos + 1 :, df_mod.columns.get_indexer(["Open", "High", "Low", "Close"])] *= 4.5
    df_mod.iloc[cutoff_pos + 1 :, df_mod.columns.get_loc("Volume")] *= 10.0

    spy_mod = spy_close.copy()
    spy_mod.iloc[cutoff_pos + 1 :] *= 0.4
    vix_mod = vix_close.copy()
    vix_mod.iloc[cutoff_pos + 1 :] *= 3.0

    feats_mod, _ = generate_all_features(df_mod, spy_mod, vix_mod, feat_cfg)

    before_orig = feats_orig.loc[:cutoff_ts]
    before_mod = feats_mod.loc[:cutoff_ts]

    pd.testing.assert_frame_equal(before_orig, before_mod, rtol=1e-10, atol=1e-10)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))