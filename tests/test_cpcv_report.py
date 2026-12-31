from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cpcv_report import _load, build_summary, plot_report, sharpe_interval
from src.cpcv_runner import load_config


@pytest.fixture(scope="module")
def loaded():
    try:
        return _load(load_config())
    except FileNotFoundError as e:
        pytest.skip(str(e))


def test_summary_matches_source_files(loaded):
    s, t = build_summary(loaded), loaded["table"]
    assert s["dev_paths"]["sharpe"]["median"] == pytest.approx(t["sharpe"].median(), abs=1e-4)
    assert s["dev_paths"]["information_ratio"]["median"] == pytest.approx(
        t["information_ratio"].median(), abs=1e-4)
    # PBO tính lại từ logit đã lưu
    assert s["cscv"]["pbo"]["median"] == pytest.approx((loaded["logits"] <= 0).mean().median(), abs=1e-4)
    oos = loaded["backtest"]["locked_oos_meta_strategy"]
    assert s["oos_2023_2025"]["sharpe"] == oos["strategy_performance"]["annualized_sharpe"]
    assert oos["period"]["start"] >= "2023-01-01"
    json.dumps(s, allow_nan=False)


def test_missing_ratio_never_counts_as_target_met(loaded):
    r = {**loaded, "cscv": {**loaded["cscv"], "overfitting_ratio_median": None}}
    assert build_summary(r)["targets"]["overfitting_ratio_below_1_05"] is False


def test_histograms_cover_every_path_and_files_are_written(loaded, tmp_path):
    t = loaded["table"]
    assert np.histogram(t["sharpe"], np.arange(-0.1, 0.95, 0.1))[0].sum() == len(t)
    assert np.histogram(t["information_ratio"], np.arange(-0.90, -0.69, 0.025))[0].sum() == len(t)
    files = plot_report(loaded, build_summary(loaded), tmp_path)
    assert len(files) == 4 and all(f.stat().st_size > 10_000 for f in files)


def test_sharpe_interval_shrinks_with_more_years():
    lo, hi = sharpe_interval(0.13, 3.0)
    assert lo < 0 < hi and hi - lo == pytest.approx(2 * 1.96 / np.sqrt(3), rel=1e-3)
    assert np.diff(sharpe_interval(0.13, 11.0)) < hi - lo

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))