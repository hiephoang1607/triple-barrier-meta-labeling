from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest import run_event_driven_backtest
from src.cpcv_backtest import (
    backtest_paths,
    build_backtest_config,
    dev_bars,
    summarize_paths,
)


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load((PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def bars():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2020-01-01", "2023-03-31", tz="America/New_York")
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, len(idx))))
    open_ = close * np.exp(rng.normal(0, 0.003, len(idx)))
    return pd.DataFrame(
        {
            "Open": open_, "High": np.maximum(open_, close) * 1.005,
            "Low": np.minimum(open_, close) * 0.995, "Close": close, "vol_yang_zhang": 0.015,
        },
        index=idx,
    )


@pytest.fixture(scope="module")
def paths(bars):
    """Path 0 và 1 giống hệt nhau, path 2 ngược chiều, path 3 không vào lệnh nào."""
    t0 = bars.index[20:700:7]
    side = np.random.default_rng(4).choice([-1.0, 1.0], len(t0))
    out = []
    for pid, sig in enumerate([side, side, -side, np.zeros(len(t0))]):
        out.append(
            pd.DataFrame(
                {"path_id": pid, "bet_signal": sig, "bet_size": np.abs(sig), "meta_prob": 0.5},
                index=t0,
            )
        )
    return pd.concat(out)


def test_dev_bars_exclude_locked_oos(bars, cfg):
    dev = dev_bars(bars, cfg)
    assert dev.index.max() < pd.Timestamp("2023-01-01", tz="America/New_York") <= bars.index.max()


def test_one_row_per_path_and_paths_do_not_mix(paths, bars, cfg):
    table = backtest_paths(paths, dev_bars(bars, cfg), cfg)
    assert table.index.tolist() == [0, 1, 2, 3]
    pd.testing.assert_series_equal(table.loc[0], table.loc[1], check_names=False)
    assert table.loc[2, "sharpe"] != table.loc[0, "sharpe"]
    assert table.loc[3, ["sharpe", "net_pnl", "n_trades", "max_drawdown"]].tolist() == [0, 0, 0, 0]


def test_metrics_match_direct_computation(paths, bars, cfg):
    """Tính lại Sharpe, IR, drawdown, PnL từ đường vốn, không qua hàm báo cáo."""
    dev = dev_bars(bars, cfg)
    config = build_backtest_config(cfg)
    row = backtest_paths(paths, dev, cfg).loc[0]
    daily, _ = run_event_driven_backtest(dev, paths[paths["path_id"] == 0], config)
    ret, eq = daily["strategy_ret"], daily["equity"]
    cost = config.one_way_cost_rate
    bh_eq = config.initial_capital / (1 + cost) / dev["Open"].iloc[0] * dev["Close"]
    bh_ret = bh_eq / bh_eq.shift(1).fillna(config.initial_capital) - 1
    active = ret - bh_ret
    assert row["sharpe"] == pytest.approx(ret.mean() / ret.std() * np.sqrt(252), abs=1e-5)
    assert row["information_ratio"] == pytest.approx(
        active.mean() / active.std() * np.sqrt(252), abs=1e-5
    )
    assert row["max_drawdown"] == pytest.approx((1 - eq / eq.cummax()).max(), abs=1e-5)
    assert row["net_pnl"] == pytest.approx(eq.iloc[-1] - config.initial_capital, abs=0.01)


def test_costs_reduce_pnl(paths, bars, cfg):
    dev = dev_bars(bars, cfg)
    free = copy.deepcopy(cfg)
    free["backtest"].update(commission_bps=0.0, slippage_bps=0.0)
    with_cost, no_cost = backtest_paths(paths, dev, cfg), backtest_paths(paths, dev, free)
    assert (with_cost.loc[:2, "net_pnl"] < no_cost.loc[:2, "net_pnl"]).all()
    assert (no_cost["total_costs"] == 0).all()


def test_summary_uses_all_paths(paths, bars, cfg):
    table = backtest_paths(paths, dev_bars(bars, cfg), cfg)
    s = summarize_paths(table)["sharpe"]
    assert s["median"] == pytest.approx(np.median(table["sharpe"]), abs=1e-4)
    assert s["min"] <= s["p05"] <= s["median"] <= s["p95"] <= s["max"]

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))