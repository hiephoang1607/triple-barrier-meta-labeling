from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest import BacktestConfig, run_event_driven_backtest
from src.sizing_backtest import backtest_sizing, fixed_size_signals, sizing_config

VOL = "vol_yang_zhang"


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load((PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def bars():
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2019-01-01", periods=600, tz="America/New_York")
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, len(idx))))
    open_ = close * np.exp(rng.normal(0, 0.003, len(idx)))
    return pd.DataFrame(
        {"Open": open_, "High": np.maximum(open_, close) * 1.005,
         "Low": np.minimum(open_, close) * 0.995, "Close": close, VOL: 0.015},
        index=idx,
    )


@pytest.fixture(scope="module")
def paths(bars):
    t0 = bars.index[10:560:3]
    raw = np.random.default_rng(6).choice([-1.0, 0.0, 1.0], len(t0))
    # bet_signal cố ý khác raw_bet_signal: baseline không được dùng size đã tính trước đó
    return pd.DataFrame(
        {"path_id": 0, "raw_bet_signal": raw, "bet_signal": raw * 0.4, "bet_size": np.abs(raw) * 0.4},
        index=t0,
    )


def flat_bars(n: int = 40) -> pd.DataFrame:
    """Giá đứng yên, không chạm rào nào."""
    idx = pd.bdate_range("2020-01-01", periods=n, tz="America/New_York")
    return pd.DataFrame({"Open": 100.0, "High": 100.1, "Low": 99.9, "Close": 100.0, VOL: 0.05}, index=idx)


def test_each_trade_uses_one_percent_of_current_equity(paths, bars, cfg):
    config = sizing_config(cfg, 0.01)
    daily, trades = run_event_driven_backtest(bars, fixed_size_signals(paths), config)
    assert len(trades) == int(paths["raw_bet_signal"].ne(0).sum())
    # Vốn lúc mở cửa gần bằng vốn cuối phiên trước, vì tổng vị thế chỉ vài phần trăm
    prev_equity = daily["equity"].shift(1).loc[trades["entry_time"]].to_numpy()
    np.testing.assert_allclose(trades["entry_notional"] / prev_equity, 0.01, rtol=2e-3)


def test_raising_the_cap_does_not_change_trade_size(paths, bars, cfg):
    sig, c12 = fixed_size_signals(paths), sizing_config(cfg, 0.01)
    a, _ = run_event_driven_backtest(bars, sig, c12)
    b, _ = run_event_driven_backtest(bars, sig, replace(c12, max_concurrent_positions=50))
    pd.testing.assert_frame_equal(a, b)


def test_never_more_than_twelve_open_bets(cfg):
    bars = flat_bars()
    sig = pd.DataFrame({"bet_signal": 1.0, "bet_size": 1.0}, index=bars.index[:18])
    daily, trades = run_event_driven_backtest(bars, sig, sizing_config(cfg, 0.01))
    assert daily["active_positions"].max() == 12
    assert len(trades) == 12


def test_default_still_splits_capital_by_the_cap():
    """Project 3 và 14 không đặt position_fraction nên phải giữ nguyên cách chia vốn cũ."""
    bars = flat_bars()
    sig = pd.DataFrame({"bet_signal": [1.0], "bet_size": [1.0]}, index=bars.index[:1])
    _, trades = run_event_driven_backtest(bars, sig, BacktestConfig(max_concurrent_positions=3))
    assert trades["entry_notional"].iloc[0] == pytest.approx(100_000 / 3)


@pytest.mark.parametrize("bad", [0.0, -0.01, 1.5])
def test_invalid_fraction_is_rejected(bad):
    with pytest.raises(ValueError):
        BacktestConfig(position_fraction=bad)


def test_table_matches_direct_computation(paths, bars, cfg):
    config = sizing_config(cfg, 0.01)
    sig = fixed_size_signals(paths)
    table, returns = backtest_sizing(sig, bars, config, VOL)
    daily, trades = run_event_driven_backtest(bars, sig, config)
    row, ret, eq = table.loc[0], returns["path_00"], daily["equity"]
    assert row["net_pnl"] == pytest.approx(trades["net_pnl"].sum(), abs=0.01)
    assert row["sharpe"] == pytest.approx(ret.mean() / ret.std() * np.sqrt(252), abs=1e-5)
    assert row["max_drawdown"] == pytest.approx((1 - eq / eq.cummax()).max(), abs=1e-6)
    traded = trades["entry_notional"].sum() + trades["exit_notional"].sum()
    assert row["annual_turnover"] == pytest.approx(traded / eq.mean() / len(eq) * 252, rel=0.01)
    assert (1 + ret).prod() - 1 == pytest.approx(row["total_return"], abs=1e-6)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))