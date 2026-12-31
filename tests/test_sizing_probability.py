from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy.stats import norm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.sizing_backtest import sizing_config
from src.sizing_probability import probability_signals, raw_sizes


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load((PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))


def make_path(prob, side, hold=1, path_id=0, win_rate=0.5) -> pd.DataFrame:
    """Mỗi phiên một sự kiện, mỗi lệnh mở trong `hold` phiên."""
    idx = pd.bdate_range("2020-01-01", periods=len(prob) + hold, tz="America/New_York")
    return pd.DataFrame(
        {"path_id": path_id, "meta_prob": prob, "raw_bet_signal": np.asarray(side, dtype=float),
         "meta_train_win_rate": win_rate, "t1": idx[hold:]},
        index=idx[: len(prob)],
    )


def test_half_matches_the_book_formula(cfg):
    p = np.array([0.55, 0.60, 0.75])
    size = raw_sizes(make_path(p, [1, -1, 1]), "prob_half", cfg)
    np.testing.assert_allclose(size, 2 * norm.cdf((p - 0.5) / np.sqrt(p * (1 - p))) - 1)


def test_no_edge_means_no_bet(cfg):
    half = raw_sizes(make_path([0.50, 0.49, 0.30], [1, 1, 1]), "prob_half", cfg)
    assert half.tolist() == [0, 0, 0]
    # Tỷ lệ thắng train 50% thì xác suất giữ nguyên, nên mốc 0 đúng bằng 1/3
    even = raw_sizes(make_path([1 / 3 - 0.01, 1 / 3 + 0.01], [1, 1]), "prob_breakeven", cfg)
    assert even.iloc[0] == 0 and even.iloc[1] > 0


def test_breakeven_uses_the_true_win_rate(cfg):
    """Meta cho 0,5 nghĩa là lệnh trung bình, tức xác suất thắng bằng đúng tỷ lệ thắng trên train."""
    size = raw_sizes(make_path([0.5], [1], win_rate=0.4), "prob_breakeven", cfg)
    assert size.iloc[0] == pytest.approx(2 * norm.cdf((0.4 - 1 / 3) / np.sqrt(0.24)) - 1)


def test_trades_skipped_by_meta_stay_skipped(cfg):
    path = make_path([0.9, 0.9, 0.9], [1, 0, -1])
    for method in cfg["sizing"]["prob_methods"]:
        sig = probability_signals(path, method, cfg)
        assert np.sign(sig["bet_signal"]).tolist() == [1, 0, -1]
        assert (sig["bet_size"] == sig["bet_signal"].abs()).all()


def test_open_bets_are_averaged_and_rounded(cfg):
    p = np.array([0.60, 0.80])
    raw = 2 * norm.cdf((p - 0.5) / np.sqrt(p * (1 - p))) - 1
    sig = probability_signals(make_path(p, [1, 1], hold=2), "prob_half", cfg)
    # Lệnh thứ hai mở khi lệnh thứ nhất còn hiệu lực, nên nhận size trung bình của cả hai
    np.testing.assert_allclose(sig["bet_size"], np.round([raw[0], raw.mean()], 2), atol=1e-9)


def test_paths_are_sized_separately(cfg):
    a, b = make_path([0.6, 0.7], [1, 1], hold=2), make_path([0.9, 0.9], [1, 1], hold=2, path_id=1)
    both = probability_signals(pd.concat([a, b]), "prob_half", cfg)
    alone = probability_signals(a, "prob_half", cfg)
    pd.testing.assert_frame_equal(both[both["path_id"] == 0], alone, check_freq=False)


def test_size_does_not_depend_on_later_events(cfg):
    rng = np.random.default_rng(1)
    path = make_path(rng.uniform(0.45, 0.7, 60), rng.choice([-1, 0, 1], 60), hold=5)
    for method in cfg["sizing"]["prob_methods"]:
        full, cut = probability_signals(path, method, cfg), probability_signals(path.iloc[:40], method, cfg)
        pd.testing.assert_frame_equal(full.iloc[:40], cut)


def test_full_size_is_one_twelfth_of_equity(cfg):
    assert sizing_config(cfg).unit_fraction == pytest.approx(1 / 12)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))