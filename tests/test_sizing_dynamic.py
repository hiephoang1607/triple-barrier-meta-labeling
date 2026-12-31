from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest import BacktestConfig, run_event_driven_backtest
from src.sizing_backtest import sizing_config
from src.sizing_dynamic import (
    METHODS,
    calibrate_w,
    dynamic_signals,
    dynamic_sizer,
    hit_probability,
    implied_drift,
    make_resize,
    remaining_edge,
    sigmoid_size,
)

VOL = "vol_yang_zhang"


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load((PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def bars():
    rng = np.random.default_rng(8)
    idx = pd.bdate_range("2019-01-01", periods=400, tz="America/New_York")
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, len(idx))))
    open_ = close * np.exp(rng.normal(0, 0.003, len(idx)))
    return pd.DataFrame(
        {"Open": open_, "High": np.maximum(open_, close) * 1.004,
         "Low": np.minimum(open_, close) * 0.996, "Close": close, VOL: 0.02},
        index=idx,
    )


@pytest.fixture(scope="module")
def paths(bars):
    rng, t0 = np.random.default_rng(9), bars.index[5:360:4]
    return pd.DataFrame(
        {"path_id": 0, "raw_bet_signal": rng.choice([-1.0, 0.0, 1.0], len(t0)),
         "meta_prob": rng.uniform(0.45, 0.65, len(t0)), "meta_train_win_rate": 0.4},
        index=t0,
    )


def flat_bars(opens) -> pd.DataFrame:
    idx = pd.bdate_range("2020-01-01", periods=len(opens), tz="America/New_York")
    o = np.asarray(opens, dtype=float)
    return pd.DataFrame({"Open": o, "High": o, "Low": o, "Close": o, VOL: 0.10}, index=idx)


def test_sigmoid_matches_the_book_example():
    w = calibrate_w(10, 0.95)
    assert sigmoid_size(10, w) == pytest.approx(0.95)
    assert int(sigmoid_size(115 - 100, w) * 100) == 97  # Snippet 10.4: f = 115, giá 100, tối đa 100
    assert sigmoid_size(-10, w) == pytest.approx(-0.95)


@pytest.mark.parametrize("p", [0.2, 1 / 3, 0.4, 0.7])
def test_drift_reproduces_the_entry_probability(p):
    drift = implied_drift(p, 2.0, 1.0)
    assert hit_probability(0.0, drift, 2.0, 1.0) == pytest.approx(p, abs=1e-9)
    assert hit_probability(-1.0, drift, 2.0, 1.0) == pytest.approx(0, abs=1e-12)
    assert hit_probability(2.0, drift, 2.0, 1.0) == pytest.approx(1)


def test_hit_probability_matches_simulation():
    drift = implied_drift(0.45, 2.0, 1.0)
    rng, dt = np.random.default_rng(0), 0.002
    y, won = np.full(20_000, 0.8), np.full(20_000, np.nan)
    for _ in range(20_000):
        live = np.isnan(won)
        if not live.any():
            break
        y[live] += drift * dt + np.sqrt(dt) * rng.standard_normal(int(live.sum()))
        won[live & (y >= 2)], won[live & (y <= -1)] = 1, 0
    assert np.nanmean(won) == pytest.approx(hit_probability(0.8, drift, 2.0, 1.0), abs=0.015)


def test_edge_at_entry_and_later():
    p, drift = 0.4, implied_drift(0.4, 2.0, 1.0)
    for method in METHODS:
        assert remaining_edge(method, 0.0, p, drift, 2.0, 1.0) == pytest.approx(3 * p - 1)
    # Dự báo cố định: giá vượt giá dự báo thì hết lợi thế. Dự báo cập nhật: vẫn còn cho tới chốt lời
    assert remaining_edge("dynamic_fixed", 0.5, p, drift, 2.0, 1.0) < 0
    assert remaining_edge("dynamic_update", 0.5, p, drift, 2.0, 1.0) > 0
    assert remaining_edge("dynamic_update", 2.0, p, drift, 2.0, 1.0) == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("method", METHODS)
def test_no_edge_means_no_bet(method, cfg):
    assert dynamic_sizer(cfg, method)(0.0, 1 / 3 - 0.02, implied_drift(1 / 3 - 0.02, 2.0, 1.0)) == 0


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_resizing_books_cash_and_pnl_correctly(side):
    """Vào ở 100, tăng gấp đôi ở 101, giảm về 0 ở 102, vào lại ở 101, đóng ở 100 khi hết hạn."""
    prices = [100, 100, 101, 102, 101, 100]
    bars = flat_bars(prices)
    calls = []

    def resize(signal_time, s, entry, vol, last_close):
        calls.append(last_close)
        return [0.8, 0.0, 0.4, 0.4][len(calls) - 1]

    config = BacktestConfig(commission_bps=0, slippage_bps=10, max_concurrent_positions=1,
                            position_fraction=0.1, pt_mult=2, sl_mult=1, vertical_days=5)
    sig = pd.DataFrame({"bet_signal": [side], "bet_size": [0.4]}, index=bars.index[:1])
    daily, trades = run_event_driven_backtest(bars, sig, config, resize_fn=resize)
    assert calls == [100, 101, 102, 101]  # Luôn là giá đóng cửa phiên trước, không phải phiên đang khớp

    cash, shares, cost_total, cost = 100_000.0, 0.0, 0.0, 0.001
    for price, size in zip(prices[1:5], [0.4, 0.8, 0.0, 0.4]):
        new = side * (cash + shares * price) * 0.1 * size / price
        fee = abs(new - shares) * price * cost
        cash, shares, cost_total = cash - (new - shares) * price - fee, new, cost_total + fee
    # Phiên cuối size không đổi (0,4) nên giữ nguyên số cổ phiếu rồi đóng vì hết hạn
    fee = abs(shares) * prices[5] * cost
    cash, cost_total = cash + shares * prices[5] - fee, cost_total + fee
    assert daily["equity"].iloc[-1] == pytest.approx(cash, abs=1e-6)
    assert trades["net_pnl"].sum() == pytest.approx(cash - 100_000, abs=1e-6)
    assert trades["total_cost"].iloc[0] == pytest.approx(cost_total, abs=1e-6)
    assert trades["n_resizes"].iloc[0] == 3
    assert daily["active_positions"].tolist() == [0, 1, 1, 0, 1, 0]


@pytest.mark.parametrize("method", METHODS)
def test_trade_pnl_adds_up_to_equity(method, paths, bars, cfg):
    sig = dynamic_signals(paths, method, cfg)
    daily, trades = run_event_driven_backtest(
        bars, sig, sizing_config(cfg), resize_fn=make_resize(method, cfg)(sig)
    )
    assert trades["n_resizes"].sum() > 0
    assert trades["net_pnl"].sum() == pytest.approx(daily["equity"].iloc[-1] - 100_000, abs=1e-6)
    np.testing.assert_allclose(trades["net_pnl"], trades["gross_pnl"] - trades["total_cost"])


@pytest.mark.parametrize("method", METHODS)
def test_no_lookahead_in_equity(method, paths, bars, cfg):
    """Đổi giá tương lai không được làm đổi đường vốn của quá khứ."""
    config, cut = sizing_config(cfg), 200
    changed = bars.copy()
    changed.iloc[cut:, :4] *= 1.3
    sig = dynamic_signals(paths, method, cfg)
    a, b = (run_event_driven_backtest(x, sig, config, resize_fn=make_resize(method, cfg)(sig))[0]
            for x in (bars, changed))
    np.testing.assert_array_equal(a["equity"].iloc[:cut], b["equity"].iloc[:cut])

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))