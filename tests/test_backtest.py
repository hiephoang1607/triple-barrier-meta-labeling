from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest import (
    BacktestConfig,
    compute_buy_and_hold_series,
    compute_deflated_sharpe_ratio,
    compute_drawdown_and_tuw,
    compute_hhi,
    compute_probabilistic_sharpe_ratio,
    evaluate_backtest_performance,
    run_event_driven_backtest,
)


def _make_sample_bars(n: int = 10) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=n, tz="America/New_York")
    return pd.DataFrame(
        {
            "Open": np.full(n, 100.0),
            "High": np.full(n, 101.0),
            "Low": np.full(n, 99.0),
            "Close": np.full(n, 100.0),
            "vol_yang_zhang": np.full(n, 0.02),  # 2% daily vol
        },
        index=dates,
    )


def test_entry_at_next_bar_open_and_conservative_sl_before_pt():
    """
    Kiểm tra 2 quy tắc cốt lõi:
    1. Tín hiệu tại Close[t0] khớp lệnh tại Open[t0 + 1] (không nhìn trước).
    2. Nếu cả SL và PT cùng nằm trong biên [Low, High] của cùng 1 thanh giá,
       hệ thống bắt buộc giả định chạm SL trước (bảo thủ).
    """
    bars = _make_sample_bars(6)
    # Tín hiệu tại dates[0] (Close = 100) -> vào lệnh Long tại Open[dates[1]] = 105.0
    bars.loc[bars.index[1], "Open"] = 105.0
    bars.loc[bars.index[1], "High"] = 106.0
    bars.loc[bars.index[1], "Low"] = 104.0
    bars.loc[bars.index[1], "Close"] = 105.0

    # Với vol=0.02, pt_mult=2.0 -> PT = 105 * 1.04 = 109.20
    # Với vol=0.02, sl_mult=1.0 -> SL = 105 * 0.98 = 102.90
    # Tại dates[2], nến giật mạnh quét cả hai rào: High = 112.0 >= PT và Low = 101.0 <= SL
    bars.loc[bars.index[2], "Open"] = 105.0
    bars.loc[bars.index[2], "High"] = 112.0
    bars.loc[bars.index[2], "Low"] = 101.0
    bars.loc[bars.index[2], "Close"] = 108.0

    sigs = pd.DataFrame(
        {"bet_signal": [1.0], "bet_size": [1.0], "meta_prob": [0.75]},
        index=pd.DatetimeIndex([bars.index[0]]),
    )
    cfg = BacktestConfig(
        initial_capital=100_000.0,
        commission_bps=0.0,
        slippage_bps=0.0,
        max_concurrent_positions=1,
        pt_mult=2.0,
        sl_mult=1.0,
        vertical_days=5,
    )

    _, trades = run_event_driven_backtest(bars, sigs, cfg)
    assert len(trades) == 1
    tr = trades.iloc[0]
    assert tr["entry_time"] == bars.index[1]
    assert tr["entry_price"] == pytest.approx(105.0)
    assert tr["exit_time"] == bars.index[2]
    assert tr["exit_reason"] == "sl"
    assert tr["exit_price"] == pytest.approx(105.0 * 0.98)


def test_max_concurrent_positions_and_zero_leverage():
    """
    Kiểm tra giới hạn số vị thế mở đồng thời (max_concurrent_positions=2)
    và ràng buộc không dùng đòn bẩy (max_gross_exposure <= 1.0).
    """
    bars = _make_sample_bars(8)
    # 4 tín hiệu liên tiếp tại dates[0..3], mỗi lệnh giữ tối đa 5 phiên
    sigs = pd.DataFrame(
        {
            "bet_signal": [1.0, 1.0, 1.0, 1.0],
            "bet_size": [1.0, 1.0, 1.0, 1.0],
            "meta_prob": [0.80, 0.80, 0.80, 0.80],
        },
        index=bars.index[:4],
    )
    cfg = BacktestConfig(
        initial_capital=100_000.0,
        commission_bps=2.0,
        slippage_bps=3.0,
        max_concurrent_positions=2,
        max_leverage=1.0,
        pt_mult=5.0,
        sl_mult=5.0,
        vertical_days=5,
    )

    daily, trades = run_event_driven_backtest(bars, sigs, cfg)
    assert (daily["active_positions"] <= 2).all()
    assert (daily["gross_exposure"] <= 1.0 + 1e-6).all()
    # Chỉ tối đa 2 vị thế được mở đồng thời cho đến khi có vị thế đóng
    assert len(trades) == 2


def test_transaction_costs_and_afml_ch14_statistics():
    """
    Kiểm tra khấu trừ chi phí commission + slippage và các chỉ số AFML Chương 14:
    PSR, DSR (giảm khi n_trials tăng), HHI, Max Drawdown và Buy-and-Hold benchmark.
    """
    rng = np.random.default_rng(123)
    n = 252
    dates = pd.bdate_range("2023-01-03", periods=n, tz="America/New_York")
    rets = rng.normal(0.001, 0.012, size=n)
    prices = 150.0 * np.cumprod(1.0 + rets)

    bars = pd.DataFrame(
        {
            "Open": prices * 0.999,
            "High": prices * 1.005,
            "Low": prices * 0.995,
            "Close": prices,
            "vol_yang_zhang": np.full(n, 0.015),
        },
        index=dates,
    )

    # Tạo 10 tín hiệu rải đều trong năm
    sig_dates = dates[np.arange(5, 220, 22)]
    sigs = pd.DataFrame(
        {
            "bet_signal": np.ones(len(sig_dates)),
            "bet_size": np.full(len(sig_dates), 0.75),
            "meta_prob": np.full(len(sig_dates), 0.68),
        },
        index=sig_dates,
    )

    cfg_few_trials = BacktestConfig(n_trials=5, commission_bps=2.0, slippage_bps=3.0)
    cfg_many_trials = BacktestConfig(n_trials=500, commission_bps=2.0, slippage_bps=3.0)

    daily, trades = run_event_driven_backtest(bars, sigs, cfg_few_trials)
    bh = compute_buy_and_hold_series(bars, cfg_few_trials)

    assert not trades.empty
    assert (trades["total_cost"] > 0.0).all()
    assert np.allclose(trades["net_pnl"], trades["gross_pnl"] - trades["total_cost"])

    rep_few = evaluate_backtest_performance(daily, trades, bh, cfg_few_trials)
    rep_many = evaluate_backtest_performance(daily, trades, bh, cfg_many_trials)

    # DSR phải phạt nặng hơn (giá trị thấp hơn) khi thử nghiệm nhiều trials hơn
    assert rep_many["strategy_performance"]["dsr"] <= rep_few["strategy_performance"]["dsr"]
    assert 0.0 <= rep_few["strategy_performance"]["psr"] <= 1.0
    assert 0.0 <= rep_few["strategy_performance"]["max_drawdown"] <= 1.0
    assert "buy_and_hold_benchmark" in rep_few
    assert "relative_vs_buy_and_hold" in rep_few

    # Kiểm tra HHI chuẩn hóa: phân phối đều -> HHI = 0, tập trung 100% vào 1 điểm -> HHI = 1
    assert compute_hhi(pd.Series([1.0, 1.0, 1.0, 1.0])) == pytest.approx(0.0)
    assert compute_hhi(pd.Series([100.0, 0.0, 0.0, 0.0])) == pytest.approx(1.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))