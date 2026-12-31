from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cscv import CSCVResult, run_cscv
from src.cscv_pipeline import confidence_size, config_grid, path_config_signal


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load((PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))


def test_matches_brute_force():
    """So với cách tính trực tiếp: ghép lại chuỗi ngày rồi tính Sharpe từng tổ hợp."""
    r = np.random.default_rng(0).normal(0.0003, 0.01, size=(203, 7))
    res = run_cscv(r, n_blocks=6)
    blocks = np.array_split(np.arange(203), 6)
    combos = list(combinations(range(6), 3))
    assert len(res.logit) == len(combos) == 20
    for i, c in enumerate(combos):
        tr = np.concatenate([blocks[b] for b in c])
        te = np.concatenate([blocks[b] for b in range(6) if b not in c])
        sr = lambda x: x.mean(axis=0) / x.std(axis=0, ddof=1) * np.sqrt(252)
        best = int(np.argmax(sr(r[tr])))
        rank = int((sr(r[te]) <= sr(r[te])[best]).sum())
        assert res.selected[i] == best
        assert res.sharpe_train[i] == pytest.approx(sr(r[tr])[best])
        assert res.sharpe_test[i] == pytest.approx(sr(r[te])[best])
        assert res.omega[i] == pytest.approx(rank / 8)


def test_sixteen_blocks_give_12870_combinations():
    r = np.random.default_rng(1).normal(size=(400, 24))
    assert len(run_cscv(r, 16).logit) == 12870


def test_pbo_is_zero_when_one_config_is_truly_better():
    r = np.random.default_rng(2).normal(0, 0.01, size=(1600, 10))
    r[:, 4] += 0.004
    res = run_cscv(r, 10)
    assert res.pbo == 0.0 and set(res.selected) == {4}


def test_pbo_is_about_half_for_pure_noise():
    rng = np.random.default_rng(3)
    pbos = [run_cscv(rng.normal(0, 0.01, size=(600, 12)), 8).pbo for _ in range(60)]
    assert 0.4 < np.mean(pbos) < 0.6


def test_pbo_is_high_when_good_periods_reverse():
    """Mọi cấu hình có lợi suất tổng đúng bằng 0: thắng ở train nghĩa là thua ở test."""
    r = np.random.default_rng(4).normal(0, 0.01, size=(800, 12))
    res = run_cscv(r - r.mean(axis=0), 8)
    assert res.pbo > 0.9 and res.prob_loss > 0.9


def test_overfitting_ratio_does_not_reward_negative_test_sharpe():
    def make(train, test):
        k = len(train)
        return CSCVResult(np.zeros(k, int), np.array(train), np.array(test), np.zeros(k), np.zeros(k), 2, 2)

    assert make([1.0, 1.2, 2.0], [1.0, 1.0, 1.0]).overfitting_ratio == pytest.approx(1.2)
    bad = make([1.0, 1.0, 1.0], [-1.0, -2.0, 0.9])
    assert bad.overfitting_ratio == np.inf and bad.summary()["overfitting_ratio"] is None


def test_config_without_trades_has_zero_sharpe_and_bad_input_is_rejected():
    r = np.random.default_rng(5).normal(-0.002, 0.01, size=(320, 3))
    r[:, 1] = 0.0
    res = run_cscv(r, 8)
    assert np.isfinite(res.logit).all() and (res.sharpe_train >= 0).all()
    with pytest.raises(ValueError):
        run_cscv(r, 7)
    r[3, 0] = np.nan
    with pytest.raises(ValueError):
        run_cscv(r, 8)


def test_grid_has_24_unique_configs(cfg):
    grid = config_grid(cfg)
    assert len(grid) == 24 and grid["config"].is_unique


def test_confidence_size_is_zero_at_breakeven_and_increasing():
    # Lớp cân bằng (tỷ lệ thắng 50%) thì xác suất meta chính là tỷ lệ thắng, hòa vốn tại 1/3
    size = confidence_size(np.array([0.2, 1 / 3, 0.4, 0.5, 0.7]), np.full(5, 0.5), 2.0, 1.0)
    assert size[0] == 0.0 and size[1] == pytest.approx(0.0, abs=1e-9)
    assert (np.diff(size[1:]) > 0).all() and size.max() < 1.0


def test_signal_respects_threshold_and_side(cfg):
    t0 = pd.bdate_range("2020-01-01", periods=5, tz="America/New_York")
    path = pd.DataFrame(
        {
            "primary_side": [1, -1, 1, 0, -1], "meta_prob": [0.50, 0.48, 0.46, 0.60, 0.52],
            "meta_train_win_rate": 0.4, "t1": t0 + pd.Timedelta(hours=1),
        },
        index=t0,
    )
    full = path_config_signal(path, 0.47, "filter", cfg)
    assert full["bet_signal"].tolist() == [1.0, -1.0, 0.0, 0.0, -1.0]
    conf = path_config_signal(path, 0.47, "confidence", cfg)
    assert np.sign(conf["bet_signal"]).tolist() == [1.0, -1.0, 0.0, 0.0, -1.0]
    assert conf["bet_size"].iloc[4] > conf["bet_size"].iloc[0] > conf["bet_size"].iloc[1] > 0

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))