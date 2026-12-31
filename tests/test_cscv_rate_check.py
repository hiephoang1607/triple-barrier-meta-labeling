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

from src.cscv_pipeline import path_config_signal
from src.cscv_rate_check import check_original, confidence_signals, rate_scenarios, summarize_scenario


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load((PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))


def _path(n=150, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=4 * n)[np.sort(rng.choice(4 * n - 30, n, replace=False))]
    return pd.DataFrame({
        "primary_side": rng.choice([-1, 0, 1], n, p=[0.4, 0.1, 0.5]),
        "meta_prob": rng.uniform(0.35, 0.65, n),
        "t1": idx + pd.to_timedelta(rng.integers(0, 25, n), unit="D"),
        "split_id": np.repeat(np.arange(10), n // 10),
    }, index=idx)


def test_matrix_signals_match_step_17(cfg):
    """Mỗi cột phải trùng với hàm gốc của Bước 17 khi dùng cùng bộ tỷ lệ."""
    path = _path()
    rates = np.random.default_rng(1).uniform(0.30, 0.45, size=(len(path), 3))
    for threshold in (0.45, 0.51):
        got = confidence_signals(path, threshold, rates, cfg)
        assert (got != 0).any()
        for j in range(3):
            old = path_config_signal(path.assign(meta_train_win_rate=rates[:, j]), threshold, "confidence", cfg)
            np.testing.assert_allclose(got[:, j], old["bet_signal"], atol=1e-12)


def test_scenarios_pool_and_shuffle_rates():
    train = pd.DataFrame({"rf": np.linspace(0.34, 0.41, 40), "xgb": np.linspace(0.41, 0.34, 40)})
    out = rate_scenarios(train, n_placebo=5, seed=42)
    for f in train:
        assert out[f].shape == (40, 6)
        np.testing.assert_allclose(out[f][:, 0], train[f].mean())
        for j in range(1, 6):  # xáo trộn giữ nguyên tập giá trị, chỉ đổi thứ tự
            np.testing.assert_allclose(np.sort(out[f][:, j]), np.sort(train[f]))
            assert not np.allclose(out[f][:, j], train[f])
    # Các loại primary dùng cùng một thứ tự xáo trộn
    np.testing.assert_allclose(out["rf"][:, 1] + out["xgb"][:, 1], 0.75)
    np.testing.assert_array_equal(out["rf"], rate_scenarios(train, 5, 42)["rf"])


def test_check_original_rejects_a_mismatch():
    rows = pd.DataFrame({
        "pbo": [0.4, 0.6], "overfitting_ratio": [2.0, None], "sharpe_train_median": [0.9, 0.8],
        "sharpe_test_median": [0.4, -0.1], "prob_loss": [0.1, 0.6]}, index=pd.Index([0, 1], name="path_id"))
    saved = {"paths": rows.reset_index().to_dict(orient="records")}
    check_original(rows, saved)
    with pytest.raises(ValueError):
        check_original(rows.assign(pbo=[0.4, 0.5]), saved)
    with pytest.raises(ValueError):
        check_original(rows.iloc[:1], saved)
    with pytest.raises(ValueError):  # vô cực ở một bên, hữu hạn ở bên kia
        check_original(rows.assign(overfitting_ratio=[2.0, 3.0]), saved)


def test_summary_treats_missing_ratio_as_infinite():
    rows = pd.DataFrame({"pbo": [0.04, 0.5, 0.9], "overfitting_ratio": [1.5, None, None],
                         "sharpe_train_median": 1.0, "sharpe_test_median": 0.2, "prob_loss": 0.3})
    s = summarize_scenario(rows)
    assert s["overfitting_ratio_median"] is None and s["pbo_median"] == 0.5
    assert s["paths_with_pbo_below_5pct"] == 1 and s["paths_with_pbo_at_least_50pct"] == 2


def test_section_does_not_change_the_24_configs(cfg):
    c = cfg["cscv"]
    assert len(c["model_families"]) * len(c["meta_thresholds"]) * len(c["size_modes"]) == 24
    assert "cscv_rate_check" in cfg and "cscv_rate_check" not in c

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))