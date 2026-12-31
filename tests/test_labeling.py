from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.labeling import (
    add_vertical_barrier,
    evaluate_cusum_sampling,
    evaluate_triple_barrier_labels,
    get_bins,
    get_cusum_events_df,
    get_events,
    get_t_events_cusum,
)

from src.backtest import BacktestConfig, run_event_driven_backtest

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


@pytest.mark.parametrize("side_val", [1, -1])
def test_next_open_labels_match_backtest_exits(side_val):
    bars = _random_bars()
    t_events = bars.index[5:120:7]
    t1_v = add_vertical_barrier(bars.index, t_events, num_trading_days=10)
    side = pd.Series(float(side_val), index=t_events)
    ev = get_events(
        close=bars["Close"], t_events=t_events, pt_sl=[2.0, 1.0],
        trgt=bars["vol_yang_zhang"], t1=t1_v, side=side,
        ohlc=bars[["Open", "High", "Low", "Close"]], execution="next_open",
    )
    bins = get_bins(ev, bars["Close"])
    cfg = BacktestConfig(max_concurrent_positions=1, commission_bps=0.0, slippage_bps=0.0,
                         pt_mult=2.0, sl_mult=1.0, vertical_days=10)
    for t0 in ev.index:
        sig = pd.DataFrame({"bet_signal": [float(side_val)], "bet_size": [1.0]}, index=[t0])
        _, trades = run_event_driven_backtest(bars, sig, cfg)
        assert len(trades) == 1
        tr = trades.iloc[0]
        assert tr["exit_time"] == ev.loc[t0, "t1"]
        assert tr["exit_reason"].split("_")[0] == ev.loc[t0, "barrier_type"]
        assert tr["gross_ret"] == pytest.approx(bins.loc[t0, "ret"], rel=1e-9, abs=1e-12)



def test_cusum_static_threshold_exact_logic():
    """Kiểm tra tính chính xác toán học của Symmetric CUSUM theo AFML Snippet 2.4."""
    dates = pd.date_range("2023-01-01", periods=5, freq="D", tz="America/New_York")
    # Biến động giá: 0, +1.0, +1.5 (tổng +2.5 > 2.0 -> trigger), -1.0, -2.5 (tổng -3.5 < -2.0 -> trigger)
    close = pd.Series([100.0, 101.0, 102.5, 101.5, 99.0], index=dates)

    events_df = get_cusum_events_df(
        close=close,
        threshold=2.0,
        use_log_returns=False,
    )

    assert len(events_df) == 2
    assert list(events_df.index) == [dates[2], dates[4]]
    assert list(events_df["cusum_trigger_side"]) == [1, -1]
    assert str(events_df.index.tz) == "America/New_York"


def test_cusum_dynamic_volatility_threshold():
    """Kiểm tra bộ lọc CUSUM với ngưỡng động h_t = k * σ_t."""
    dates = pd.date_range("2023-01-01", periods=6, freq="D", tz="America/New_York")
    # Tạo 2 giai đoạn có cùng mức tăng ~2%, nhưng volatility khác nhau
    # Phiên 0-2: vol thấp (0.01) -> mức tăng 2% vượt ngưỡng
    # Phiên 3-5: vol cao (0.05) -> mức tăng 2% nằm trong nhiễu, không kích hoạt
    close = pd.Series(
        [100.0, 101.2, 102.5, 102.5, 103.8, 105.0],
        index=dates,
    )
    vol = pd.Series([np.nan, 0.01, 0.01, 0.05, 0.05, 0.05], index=dates)

    t_events = get_t_events_cusum(
        close=close,
        threshold=1.5 * vol,
        use_log_returns=True,
    )

    # Chỉ kích hoạt ở giai đoạn vol thấp (ngày 2023-01-03), không kích hoạt ở giai đoạn vol cao
    assert dates[2] in t_events
    assert dates[4] not in t_events
    assert dates[5] not in t_events


def test_cusum_no_lookahead_bias():
    """Đảm bảo thay đổi dữ liệu tương lai sau t không làm thay đổi danh sách sự kiện <= t."""
    np.random.seed(123)
    dates = pd.date_range("2023-01-01", periods=40, freq="D", tz="America/New_York")
    returns = np.random.normal(0, 0.015, size=40)
    close_orig = pd.Series(100 * np.exp(np.cumsum(returns)), index=dates)
    vol = pd.Series(0.015, index=dates)

    cutoff = dates[20]
    events_orig = get_t_events_cusum(close_orig, threshold=vol)
    events_orig_before = events_orig[events_orig <= cutoff]

    # Thay đổi mạnh toàn bộ giá sau thời điểm cutoff
    close_modified = close_orig.copy()
    close_modified.loc[close_modified.index > cutoff] *= 3.0

    events_mod = get_t_events_cusum(close_modified, threshold=vol)
    events_mod_before = events_mod[events_mod <= cutoff]

    assert events_orig_before.equals(events_mod_before)


def test_evaluate_cusum_sampling():
    dates = pd.date_range("2023-01-01", periods=30, freq="D", tz="America/New_York")
    close = pd.Series(100 + np.sin(np.arange(30)) * 3, index=dates)
    vol = pd.Series(0.012, index=dates)
    df = pd.DataFrame({"Close": close, "vol_yang_zhang": vol})

    events_df = get_cusum_events_df(close, threshold=vol, use_log_returns=True)
    stats = evaluate_cusum_sampling(df, events_df, vol_col="vol_yang_zhang")

    assert stats["num_events"] == len(events_df)
    assert 0 < stats["sampling_ratio_pct"] <= 100
    assert stats["up_triggers"] + stats["down_triggers"] == stats["num_events"]


def test_vertical_barrier_trading_days():
    """Kiểm tra đường rào dọc = t0 + 20 ngày giao dịch và loại bỏ tail chưa đủ horizon."""
    # Dùng Business days ('B') để mô phỏng ngày giao dịch bỏ qua cuối tuần
    dates = pd.bdate_range("2023-01-02", periods=30, tz="America/New_York")
    t_events = pd.DatetimeIndex([dates[0], dates[9], dates[15]])

    t1 = add_vertical_barrier(dates, t_events, num_trading_days=20)

    assert t1.loc[dates[0]] == dates[20]
    assert t1.loc[dates[9]] == dates[29]
    # dates[15] + 20 = index 35 >= 30 -> phải là NaT
    assert pd.isna(t1.loc[dates[15]])


def test_triple_barrier_ternary_labels_and_path_dependency():
    """Kiểm tra gán nhãn {-1, 0, 1} khi side=None, tỷ lệ PT:SL = 2:1 và tính phụ thuộc đường đi."""
    dates = pd.bdate_range("2023-01-02", periods=15, tz="America/New_York")
    # trgt = 0.02 -> PT = +4% (104.0), SL = -2% (98.0), vertical = 5 phiên
    prices = np.full(15, 100.0)

    # Sự kiện 1 tại index 0 (vertical = index 5):
    # Chạm PT (+4.5%) tại index 2, sau đó sập mạnh xuống 90.0 tại index 4.
    # Vì PT chạm trước (index 2 < index 4), t1 PHẢI là index 2 và nhãn PHẢI là +1!
    prices[0] = 100.0
    prices[1] = 101.0
    prices[2] = 104.5
    prices[3] = 102.0
    prices[4] = 90.0
    prices[5] = 95.0

    # Sự kiện 2 tại index 6 (vertical = index 11):
    # Chạm SL (-2.5%) tại index 8 -> t1 = index 8, nhãn = -1
    prices[6] = 100.0
    prices[7] = 99.0
    prices[8] = 97.5
    prices[9] = 105.0

    # Sự kiện 3 tại index 10 (vertical = index 14 với num_trading_days=4):
    # Đi ngang trong biên [99.5, 101.0], không chạm PT (+4%) hay SL (-2%) -> Timeout nhãn = 0
    prices[10:15] = [100.0, 100.5, 99.5, 101.0, 100.2]

    close = pd.Series(prices, index=dates)
    trgt = pd.Series(0.02, index=dates)
    t_events = pd.DatetimeIndex([dates[0], dates[6], dates[10]])

    t1_vert = add_vertical_barrier(dates, t_events, num_trading_days=4)
    events = get_events(
        close=close,
        t_events=t_events,
        pt_sl=[2.0, 1.0],  # Tỷ lệ 2:1
        trgt=trgt,
        min_ret=0.001,
        t1=t1_vert,
        side=None,
    )
    bins = get_bins(events, close, vertical_barrier_zero=True)

    # Sự kiện 1: Chạm PT tại dates[2], nhãn +1
    assert bins.loc[dates[0], "t1"] == dates[2]
    assert bins.loc[dates[0], "bin"] == 1
    assert bins.loc[dates[0], "barrier_type"] == "pt"

    # Sự kiện 2: Chạm SL tại dates[8], nhãn -1
    assert bins.loc[dates[6], "t1"] == dates[8]
    assert bins.loc[dates[6], "bin"] == -1
    assert bins.loc[dates[6], "barrier_type"] == "sl"

    # Sự kiện 3: Timeout tại dates[14], nhãn 0
    assert bins.loc[dates[10], "t1"] == dates[14]
    assert bins.loc[dates[10], "bin"] == 0
    assert bins.loc[dates[10], "barrier_type"] == "vertical"


def test_triple_barrier_meta_labeling_binary():
    """Kiểm tra gán nhãn {0, 1} khi có side từ Primary Model (Meta-labeling)."""
    dates = pd.bdate_range("2023-01-02", periods=10, tz="America/New_York")
    # Giá giảm mạnh từ 100 xuống 94 (-6%)
    prices = [100.0, 99.0, 97.0, 94.0, 95.0, 95.0, 95.0, 95.0, 95.0, 95.0]
    close = pd.Series(prices, index=dates)
    trgt = pd.Series(0.02, index=dates)

    # Hai sự kiện tại dates[0] và dates[1]:
    # Với dates[0], side = -1 (Short) -> giá giảm 6% chạm PT (+4% theo chiều Short) -> meta-label = 1
    # Với dates[1], side = +1 (Long) -> giá giảm chạm SL (-2% theo chiều Long) -> meta-label = 0
    t_events = pd.DatetimeIndex([dates[0], dates[1]])
    side = pd.Series([-1.0, 1.0], index=t_events)
    t1_vert = add_vertical_barrier(dates, t_events, num_trading_days=5)

    events = get_events(
        close=close,
        t_events=t_events,
        pt_sl=[2.0, 1.0],
        trgt=trgt,
        t1=t1_vert,
        side=side,
    )
    bins = get_bins(events, close, vertical_barrier_zero=True)

    assert set(bins["bin"].unique()).issubset({0, 1})
    assert bins.loc[dates[0], "bin"] == 1
    assert bins.loc[dates[1], "bin"] == 0


def test_evaluate_labels_warns_when_barrier_too_wide():
    """Kiểm tra cảnh báo khi tỷ lệ timeout (nhãn 0) quá cao do barrier quá rộng."""
    dates = pd.bdate_range("2023-01-02", periods=30, tz="America/New_York")
    # Giá dao động cực nhỏ quanh 100, nhưng barrier đặt khổng lồ (trgt = 0.50 -> PT = 100%)
    close = pd.Series(100.0 + np.sin(np.arange(30)) * 0.2, index=dates)
    trgt = pd.Series(0.50, index=dates)
    t_events = pd.DatetimeIndex([dates[0], dates[3], dates[6]])

    t1_vert = add_vertical_barrier(dates, t_events, num_trading_days=10)
    events = get_events(close, t_events, pt_sl=[2.0, 1.0], trgt=trgt, t1=t1_vert)
    bins = get_bins(events, close, vertical_barrier_zero=True)

    stats = evaluate_triple_barrier_labels(bins, dates, timeout_warn_threshold=0.50)

    assert stats["timeout_pct"] == 100.0
    assert stats["is_barrier_too_wide"] is True

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))