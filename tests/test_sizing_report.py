from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cpcv_runner import load_config
from src.sizing_report import (
    _skipped_taken, compare_sharpe, equal_risk_gain, final_checks, load_reports, pooled_win_rate, rank_correlation,
    requirement_table, tercile_table, train_test_correlation,
)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def reports(cfg):
    try:
        return load_reports(cfg)
    except FileNotFoundError as e:
        pytest.skip(str(e))


def two_paths(n=200, seed=0):
    idx = pd.MultiIndex.from_product([[0, 1], range(n)])
    return pd.Series(np.random.default_rng(seed).normal(size=2 * n), index=idx)


def test_rank_correlation_finds_a_real_link_and_nothing_in_noise():
    ret = two_paths()
    assert rank_correlation(np.exp(ret), ret) == pytest.approx(1.0)
    assert abs(rank_correlation(two_paths(seed=1), ret)) < 0.15


def test_rank_correlation_is_measured_inside_each_path():
    """Path có lệnh lớn hơn và lãi hơn không có nghĩa là size đi cùng kết quả trong từng path."""
    ret = two_paths()
    size = two_paths(seed=1)
    shift = pd.Series(np.repeat([0.0, 10.0], 200), index=ret.index)
    assert rank_correlation(size + shift, ret + shift) == pytest.approx(rank_correlation(size, ret))


def test_constant_size_has_no_correlation():
    ret = two_paths()
    assert np.isnan(rank_correlation(pd.Series(1.0, index=ret.index), ret))


def test_terciles_split_trades_by_size():
    size = pd.Series([1, 2, 3, 4, 5, 6])
    ret = pd.Series([-1.0, -1.0, -1.0, 1.0, 1.0, 3.0])
    out = tercile_table(size, ret)
    assert out["win_rate"].tolist() == [0.0, 0.5, 1.0]
    assert out["mean_ret"].tolist() == [-1.0, 0.0, 2.0]


def test_skipped_and_taken_trades_are_separated():
    d = pd.DataFrame({"m": [0, 0, 0.1, 0.2], "net_ret": [1.0, -1.0, 1.0, 1.0]})
    assert _skipped_taken(d, "m") == [0.5, 1.0]
    assert _skipped_taken(d.assign(m=1.0), "m") == [None, 0.75]


def test_saved_results_pass_and_broken_ones_do_not(reports, cfg):
    assert all(final_checks(reports, cfg).values())
    bad = copy.deepcopy(reports)
    bad["dow30"]["period"]["end"] = "2023-01-03"
    bad["risk"]["summary"]["actual_on"]["ef3m"]["max_active_bets"] = 13
    out = list(final_checks(bad, cfg).values())
    assert out == [False, True, True, False]


def test_target_needs_equal_risk_not_just_bigger_bets(reports, cfg):
    """Tăng PnL thô nhờ đặt lệnh lớn hơn không được tính là đạt mục tiêu."""
    status = requirement_table(reports, cfg).set_index("requirement")["status"]
    assert status["PnL tăng 25-40% so với size cố định 1%"] == "Không đạt ở cùng rủi ro"
    better = copy.deepcopy(reports)
    better["compare"]["results"]["ef3m"]["risk"].update(gain=0.3, gain_ci_low=0.1)
    assert requirement_table(better, cfg)["status"].iloc[-1] == "Đạt"
    worse = copy.deepcopy(reports)
    worse["risk"]["summary"]["actual_on"]["ef3m"]["worst_max_drawdown"] = 0.16
    assert "Không đạt" in requirement_table(worse, cfg)["status"].iloc[-2]


def test_train_win_rate_moves_against_test_win_rate():
    """Train là phần còn lại của dữ liệu, nên hai tỷ lệ thắng ngược chiều dù nhãn hoàn toàn ngẫu nhiên."""
    label = np.random.default_rng(0).integers(0, 2, size=600).astype(float)
    split = np.repeat(np.arange(10), 60)
    rate = np.array([label[split != s].mean() for s in split])
    paths = pd.DataFrame({"split_id": split, "raw_bet_signal": 1.0, "meta_label": label, "meta_train_win_rate": rate})
    assert train_test_correlation(paths) == pytest.approx(-1.0)
    pooled = pooled_win_rate(paths)["meta_train_win_rate"]
    assert pooled.nunique() == 1 and pooled.iloc[0] == pytest.approx(label.mean())


def test_sharpe_comparison_ignores_scale_and_counts_each_ticker_once(cfg):
    rng = np.random.default_rng(0)
    base = pd.DataFrame(rng.normal(0, 0.01, (600, 3)), columns=["A|path_00", "A|path_01", "B|path_00"],
                        index=pd.bdate_range("2018-01-01", periods=600))
    same = compare_sharpe(base, 3 * base, cfg)
    assert same["median_sharpe_change"] == 0 and same["n"] == 2
    better = compare_sharpe(base, base + 0.002, cfg)
    assert better["sharpe_change_ci"][0] > 0 and better["n_above_baseline"] == 2


def test_equal_risk_gain_ignores_bet_size(cfg):
    rng = np.random.default_rng(0)
    base = pd.DataFrame(rng.normal(0.001, 0.01, (600, 4)))
    assert equal_risk_gain(base, 5 * base, cfg) == pytest.approx(0.0, abs=1e-9)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))