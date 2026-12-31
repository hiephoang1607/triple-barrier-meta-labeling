"""Kiểm thử các bước cải tiến 34-39."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.backtest import BacktestConfig, run_event_driven_backtest
from src.calibration_step import breakeven, calibrate, decide_split
from src.cpcv_runner import load_config
from src.fast_backtest import bar_arrays, simulate
from src.fast_forest import as_fast
from src.improve_common import alpha_beta, p_value
from src.improve_eval import best_config, path_sides, ratios
from src.improve_labels import side_labels
from src.pooled_step import PooledPurgedCV, audit_pooled, cross_features, ticker_share
from src.portfolio_backtest import simulate_portfolio
from src.portfolio_step import prob_part, raw_size
from src.trend_check import random_signals

VOL = "vol_yang_zhang"
WEIGHTS = {"time_decay_last_w": 0.5, "min_weight": 0.0}


def make_bars(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, n)))
    open_ = np.concatenate([[100.0], close[:-1]]) * np.exp(rng.normal(0, 0.004, n))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.006, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.006, n)))
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": rng.integers(1e6, 2e6, n).astype(float),
                         VOL: 0.015 + 0.005 * rng.random(n)}, index=pd.bdate_range("2016-01-04", periods=n))


def as_panel(frames: list[pd.DataFrame]) -> dict[str, np.ndarray]:
    out = {k: np.column_stack([f[k] for f in frames]) for k in ("Open", "High", "Low", "Close")}
    return {**out, "vol": np.column_stack([f[VOL] for f in frames])}


@pytest.mark.parametrize("seed", range(4))
def test_fast_backtest_equals_original(seed: int) -> None:
    bars, rng = make_bars(seed=seed), np.random.default_rng(seed)
    c = BacktestConfig()
    signal = pd.Series(np.where(rng.random(len(bars)) < 0.25, rng.choice([-1.0, -0.5, 0.7, 1.0], len(bars)), 0.0), bars.index)
    s = signal[signal != 0]
    daily, trades = run_event_driven_backtest(bars, pd.DataFrame({"bet_signal": s, "bet_size": s.abs(), "side": np.sign(s)}), c, vol_col=VOL)
    r = simulate(bar_arrays(bars, VOL), signal.to_numpy(), c)
    col = "equity" if "equity" in daily else [k for k in daily if "equity" in k.lower()][0]
    np.testing.assert_allclose(r["equity"], daily[col].to_numpy(), rtol=1e-10)
    assert r["n_trades"] == len(trades)


def test_portfolio_with_one_ticker_equals_single_backtest() -> None:
    bars, rng, c = make_bars(seed=7), np.random.default_rng(7), BacktestConfig()
    s = np.where(rng.random(len(bars)) < 0.3, rng.choice([-1.0, 1.0], len(bars)), 0.0)
    a = simulate(bar_arrays(bars, VOL), s, c)
    b = simulate_portfolio(as_panel([bars]), s[:, None], np.ones((len(s), 1)), (c.pt_mult, c.sl_mult), c.vertical_days,
                           c.max_concurrent_positions, c.max_leverage, c.one_way_cost_rate, c.initial_capital)
    np.testing.assert_allclose(a["equity"], b["equity"], rtol=1e-10)
    assert a["n_trades"] == b["n_trades"]


def test_portfolio_limits_priority_and_no_lookahead() -> None:
    frames = [make_bars(seed=i) for i in range(6)]
    panel, rng = as_panel(frames), np.random.default_rng(1)
    size, prio = np.where(rng.random((400, 6)) < 0.5, 2.0, 0.0), rng.random((400, 6))
    r = simulate_portfolio(panel, size, prio, (3.0, 1.5), 20, 4, 1.0, 5e-4, 1e5)
    assert r["max_positions"] <= 4 and r["exposure"] <= 1.0 and r["signals_skipped"] > 0
    changed = {k: v.copy() for k, v in panel.items()}
    for v in changed.values():
        v[300:] *= 1.5
    late = size.copy()
    late[299:] = 0
    q = simulate_portfolio(changed, late, prio, (3.0, 1.5), 20, 4, 1.0, 5e-4, 1e5)
    np.testing.assert_allclose(r["equity"][:300], q["equity"][:300])
    one = np.zeros((400, 6))
    one[50] = 1.0                      # chỉ còn một chỗ: mã ưu tiên cao nhất được vào
    first = np.tile(np.array([0.1, 0.2, 0.9, 0.3, 0.4, 0.5]), (400, 1))
    only = np.zeros((400, 6))
    only[50, 2] = 1.0
    x, y = (simulate_portfolio(panel, s, first, (3.0, 1.5), 20, 1, 1.0, 5e-4, 1e5)["equity"] for s in (one, only))
    np.testing.assert_allclose(x, y)


def test_brake_stops_then_restarts() -> None:
    n = 300
    close = 100 * np.exp(-0.01 * np.arange(n))
    bars = pd.DataFrame({"Open": close, "High": close * 1.001, "Low": close * 0.999, "Close": close, VOL: 0.02}, index=pd.bdate_range("2016-01-04", periods=n))
    args = (as_panel([bars]), np.ones((n, 1)), np.ones((n, 1)), (3.0, 1.5), 20, 2, 1.0, 5e-4, 1e5)
    free, braked = simulate_portfolio(*args), simulate_portfolio(*args, brake=(0.10, 0.15, 20, 0.25))
    never = simulate_portfolio(*args, brake=(0.10, 0.15, 10_000, 0.25))
    assert free["restarts"] == 0 and free["days_braked"] == 0
    assert braked["restarts"] >= 1 and never["restarts"] == 0
    assert never["max_drawdown"] < braked["max_drawdown"] < free["max_drawdown"]


def test_side_labels_match_backtest_of_single_trade() -> None:
    bars, c = make_bars(seed=3), BacktestConfig()
    events = bars.index[[20, 60, 150, 260, 395]]
    for side in (1, -1):
        lab = side_labels(bars, events, side, (2.0, 1.0), 20, c.one_way_cost_rate, WEIGHTS, VOL)
        assert lab["usable"].tolist()[:4] == [True] * 4
        assert (lab["label"] == (lab["net_ret"] > 0)).all()
        for t0 in events[:4]:
            s = np.where(bars.index == t0, float(side), 0.0)
            r = simulate(bar_arrays(bars, VOL), s, BacktestConfig(pt_mult=2.0, sl_mult=1.0))
            pnl = r["equity"][-1] - c.initial_capital
            assert np.sign(pnl) == np.sign(lab.loc[t0, "net_ret"])


def test_labels_ignore_prices_after_cut_and_flag_open_trades() -> None:
    bars = make_bars(seed=5)
    events = bars.index[[100, 399]]
    lab = side_labels(bars, events, 1, (50.0, 50.0), 20, 5e-4, WEIGHTS, VOL)
    assert lab["usable"].tolist() == [True, False]
    assert lab["t1"].max() <= bars.index[-1]


def test_fast_forest_is_identical() -> None:
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(500, 12)))
    y, w = (x[0] + rng.normal(size=500) > 0).astype(int), rng.random(500)
    kw = dict(n_estimators=40, max_depth=5, min_samples_leaf=8, max_features="sqrt", class_weight="balanced_subsample", random_state=1, n_jobs=1)
    a, b = RandomForestClassifier(**kw).fit(x, y, sample_weight=w), as_fast(RandomForestClassifier(**kw)).fit(x, y, sample_weight=w)
    np.testing.assert_array_equal(a.predict_proba(x), b.predict_proba(x))


def test_pooled_purge_covers_all_tickers() -> None:
    rng = np.random.default_rng(2)
    t0 = np.sort(rng.integers(0, 1500, 4000))
    t1 = t0 + rng.integers(1, 21, 4000)
    cv = PooledPurgedCV(6, 2, t0, t1, 5, 1)
    audit = audit_pooled(cv)
    assert audit["passed"] and audit["n_splits"] == 15 and audit["n_paths"] == 5
    assert pd.Series(cv.group_ids).groupby(t0).nunique().max() == 1      # một ngày chỉ thuộc một nhóm
    bad = PooledPurgedCV(6, 2, t0, t1, 5, 1)
    bad.split = lambda: ((np.setdiff1d(np.arange(4000), te), te) for _, te in cv.split())
    assert not audit_pooled(bad)["passed"]                                # bộ kiểm tra phát hiện được lỗi


def test_cross_features_do_not_use_future() -> None:
    bars = {f"T{i}": make_bars(seed=i) for i in range(4)}
    a = cross_features(bars, [5, 20], VOL)
    cut = {k: v.iloc[:200] for k, v in bars.items()}
    b = cross_features(cut, [5, 20], VOL)
    for t in bars:
        pd.testing.assert_frame_equal(a[t].iloc[:200], b[t], check_freq=False)


def test_ticker_share() -> None:
    t = np.repeat(["A", "B"], 200)
    x = pd.DataFrame({"level": np.where(t == "A", 1.0, 5.0), "noise": np.random.default_rng(0).normal(size=400)})
    s = ticker_share(x, t)
    assert s["level"] > 0.99 and s["noise"] < 0.05


def test_path_sides_requires_full_coverage() -> None:
    ev = pd.bdate_range("2020-01-01", periods=4)
    p = pd.DataFrame({"split_id": [0, 0, 1, 1], "group_id": [0, 0, 1, 1], "side": [1, -1, 1, 1], "meta_prob": [0.6, 0.6, 0.4, 0.7], "meta_threshold": 0.5}, index=ev)
    np.testing.assert_array_equal(path_sides(p, np.array([[0, 1]]), ev), [[1, -1, 0, 1]])
    with pytest.raises(ValueError):
        path_sides(p.iloc[:3], np.array([[0, 1]]), ev)


def make_oof(n: int = 1200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.2, 0.8, n)
    y = (rng.random(n) < 0.6 * p).astype(int)              # xác suất gốc cao hơn thực tế
    r = np.where(y == 1, 0.03, -0.015)
    return pd.DataFrame({"meta_prob": p, "label": y, "net_ret": r, "vol": 0.01, "meta_weight": 1.0, "side": 1, "cv_fold": np.arange(n) * 5 // n})


def test_calibration_corrects_bias_and_breakeven() -> None:
    oof, new = make_oof(), make_oof(seed=1)
    for m in ("platt", "isotonic"):
        q = calibrate(m, oof, new["meta_prob"])
        assert abs(q.mean() - new["label"].mean()) < 0.03
        assert np.mean((q - new["label"]) ** 2) < np.mean((new["meta_prob"] - new["label"]) ** 2)
    np.testing.assert_allclose(breakeven(oof, new["side"]), 1 / 3)         # lãi 3%, lỗ 1,5%


def test_decide_split_rules() -> None:
    oof, pred = make_oof(), make_oof(seed=2).assign(meta_threshold=0.55)
    d, thr = decide_split(pred, oof, ["walk_forward", "platt"], load_config()["meta_model"])
    assert (d["keep_walk_forward"] == (d["meta_prob"] >= 0.55)).all() and thr["walk_forward"] == 0.55
    assert (d["keep_platt"] == (d["prob_platt"] > d["breakeven"])).all()


def test_sizes() -> None:
    np.testing.assert_allclose(prob_part(np.array([0.3, 0.5, 1.0]), np.array([0.4, 0.4, 0.4]), 0.01), [0.01, 0.17, 1.0])
    e = pd.DataFrame({"a": [0.1, 0.4], "b": [1.0, 2.0], "norm_prob": 0.1, "norm_risk": 1.0, "norm_prob_risk": 0.1})
    np.testing.assert_allclose(raw_size(e, "prob", 2.0), [1.0, 2.0])
    np.testing.assert_allclose(raw_size(e, "equal", 2.0), 1.0)


def test_alpha_beta_and_ratios() -> None:
    rng = np.random.default_rng(0)
    m = rng.normal(0.0005, 0.01, 2000)
    r = 0.0002 + 0.5 * m + rng.normal(0, 0.004, 2000)
    a = alpha_beta(r, m)
    assert abs(a["beta"] - 0.5) < 0.03
    assert ratios(r, m)[1][0] == pytest.approx(a["appraisal_ratio"], rel=1e-6)


def test_random_signals_and_p_value() -> None:
    kept, rng = np.arange(50) % 3 == 0, np.random.default_rng(0)
    s = random_signals(kept, 10, "random_event", rng.random(50), rng.random(50))
    assert (s != 0).sum() == kept.sum() and (s > 0).sum() == 10
    assert p_value(10.0, np.zeros(99)) == pytest.approx(0.01)


def test_best_config_ignores_configs_that_hardly_trade() -> None:
    s = {"a": {"kept_share": 0.01, "appraisal_ratio": 1.0}, "b": {"kept_share": 0.4, "appraisal_ratio": -0.2}}
    assert best_config(s, ["a", "b"], {"min_kept_share": 0.15, "selection_metric": "appraisal_ratio"}) == "b"


def test_improve_uses_development_period_only() -> None:
    from src.improve_common import ticker_bars
    cfg = load_config()
    last = ticker_bars(cfg, "AAPL").index[-1]
    assert last < pd.Timestamp(cfg["cv"]["oos_start_date"], tz=last.tz)


def test_source_hash_ignores_rounding_noise_but_not_new_prices() -> None:
    from src.improve_train import config_hash, input_frames
    cfg, bars = load_config(), make_bars()
    bars.index = bars.index.tz_localize("UTC")
    ev = pd.DataFrame({"t1": bars.index[[20, 40, 60]], "f": [1.0, 2.0, 3.0]}, index=bars.index[[10, 30, 50]])
    base = config_hash(cfg, {}, input_frames(ev, bars))
    assert config_hash(cfg, {}, input_frames(ev.assign(f=ev["f"] * (1 + 1e-7)), bars)) == base
    assert config_hash(cfg, {}, input_frames(ev, bars.assign(Close=bars["Close"] * 1.01))) != base
    assert config_hash(cfg, {}, input_frames(ev.rename(columns={"f": "g"}), bars)) != base

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))