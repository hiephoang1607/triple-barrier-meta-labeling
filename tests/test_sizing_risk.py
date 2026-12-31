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
from src.sizing_methods import all_methods, build_method
from src.sizing_risk import SCENARIOS, scenario_config, with_risk_controls

VOL = "vol_yang_zhang"


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load((PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))


def falling_bars(n: int = 120, drop: float = 0.01) -> pd.DataFrame:
    """Giá mở cửa mỗi phiên thấp hơn phiên trước, mọi lệnh long đều chạm cắt lỗ."""
    idx = pd.bdate_range("2020-01-01", periods=n, tz="America/New_York")
    o = 100 * (1 - drop) ** np.arange(n)
    return pd.DataFrame({"Open": o, "High": o, "Low": o * (1 - drop), "Close": o * (1 - drop), VOL: 0.02}, index=idx)


def long_every_day(bars: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"bet_signal": 1.0, "bet_size": 1.0}, index=bars.index[:-2])


def test_brake_is_linear_between_the_limits():
    c = BacktestConfig(dd_soft_limit=0.10, dd_hard_limit=0.15)
    np.testing.assert_allclose([c.drawdown_brake(d) for d in (0, 0.10, 0.125, 0.15, 0.3)], [1, 1, 0.5, 0, 0], atol=1e-12)
    assert BacktestConfig().drawdown_brake(0.9) == 1.0


@pytest.mark.parametrize("soft,hard", [(0.15, 0.10), (0.1, None), (None, 0.15), (0.1, 1.0)])
def test_invalid_limits_are_rejected(soft, hard):
    with pytest.raises(ValueError):
        BacktestConfig(dd_soft_limit=soft, dd_hard_limit=hard)


def test_brake_caps_a_losing_streak():
    bars = falling_bars()
    base = BacktestConfig(max_concurrent_positions=12, position_fraction=0.2)
    free, _ = run_event_driven_backtest(bars, long_every_day(bars), base)
    safe, trades = run_event_driven_backtest(
        bars, long_every_day(bars), replace(base, dd_soft_limit=0.10, dd_hard_limit=0.15)
    )
    def max_dd(d):
        return (1 - d["equity"] / d["equity"].cummax()).max()
    assert max_dd(free) > 0.30
    assert 0.10 < max_dd(safe) < 0.17
    # Phanh tại Open[t] chỉ dùng drawdown lúc Close[t-1]
    dd = 1 - safe["equity"] / safe["equity"].cummax().clip(lower=base.initial_capital)
    expected = ((0.15 - dd) / 0.05).clip(0, 1).shift(1).fillna(1.0)
    np.testing.assert_allclose(safe["drawdown_brake"], expected, atol=1e-9)
    ratio = trades["entry_notional"] / (safe["equity"].shift(1).loc[trades["entry_time"]].to_numpy() * 0.2)
    brake = safe["drawdown_brake"].loc[trades["entry_time"]].to_numpy()
    assert (brake < 1).any()
    np.testing.assert_allclose(ratio, brake, rtol=1e-6)


def test_no_trade_opens_once_stopped():
    bars = falling_bars()
    config = BacktestConfig(max_concurrent_positions=12, position_fraction=1.0, dd_soft_limit=0.01, dd_hard_limit=0.02)
    daily, trades = run_event_driven_backtest(bars, long_every_day(bars), config)
    stopped = daily.index[daily["drawdown_brake"] == 0]
    assert len(stopped) > 0 and not trades["entry_time"].isin(stopped).any()


def test_small_size_changes_are_ignored():
    idx = pd.bdate_range("2020-01-01", periods=8, tz="America/New_York")
    bars = pd.DataFrame({"Open": 100.0, "High": 100.0, "Low": 100.0, "Close": 100.0, VOL: 0.1}, index=idx)
    sig = pd.DataFrame({"bet_signal": [1.0], "bet_size": [0.50]}, index=idx[:1])
    targets = iter([0.52, 0.55, 0.56, 0.52, 0.40])  # Chỉ 0,56 và 0,40 lệch hơn 0,05 so với size đang giữ
    config = BacktestConfig(max_concurrent_positions=1, position_fraction=0.1, vertical_days=6, min_resize=0.05)
    daily, trades = run_event_driven_backtest(bars, sig, config, resize_fn=lambda *a: next(targets))
    assert trades["n_resizes"].iloc[0] == 2
    # Vào lệnh, hai lần đổi size, và lần đổi cuối trùng phiên hết hạn
    assert daily["traded_notional"].gt(0).tolist() == [False, True, False, False, True, False, True, False]


def test_scenarios_change_only_what_they_say(cfg):
    base = BacktestConfig(max_concurrent_positions=12)
    assert scenario_config(base, "actual_off", cfg) == base
    assert scenario_config(base, "actual_on", cfg) == with_risk_controls(base, cfg)
    assert scenario_config(base, "stress_off", cfg).unit_fraction == pytest.approx(1.0)
    one_percent = replace(base, position_fraction=0.01)
    assert scenario_config(one_percent, "stress_on", cfg).unit_fraction == pytest.approx(0.12)
    assert set(SCENARIOS) == {"actual_off", "actual_on", "stress_off", "stress_on"}


def test_every_method_can_be_built(cfg):
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2015-01-01", periods=160, tz="America/New_York")
    paths = pd.DataFrame(
        {"path_id": 0, "raw_bet_signal": rng.choice([-1.0, 0.0, 1.0], 150), "meta_train_win_rate": 0.4,
         "meta_prob": rng.uniform(0.45, 0.6, 150), "t1": idx[3:153]}, index=idx[:150],
    )
    methods = all_methods(cfg)
    assert len(methods) == len(set(methods)) == 7
    for m in methods:
        built = build_method(paths, m, cfg)
        assert built.signals["bet_size"].between(0, 1).all()
        assert (built.make_resize is not None) == m.startswith("dynamic")
        assert built.config.unit_fraction == pytest.approx(0.01 if m == "fixed" else 1 / 12)
    with pytest.raises(ValueError):
        build_method(paths, "unknown", cfg)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))