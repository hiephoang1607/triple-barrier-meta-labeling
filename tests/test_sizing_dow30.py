from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.sizing_compare import sharpe_from_counts
from src.sizing_dow30 import find_split_dir, load_ticker_paths, median_over_tickers, sharpe_change_ci, ticker_medians


@pytest.fixture()
def cfg(tmp_path):
    c = yaml.safe_load((PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    c["dow30"]["output_dir"] = str(tmp_path)
    c["sizing"]["compare"]["n_bootstrap"] = 200
    return c


def save_ticker(root: Path, ticker: str, tag: str = "abc") -> Path:
    folder = root / ticker / f"cpcv_pilot_{tag}"
    folder.mkdir(parents=True)
    idx = pd.bdate_range("2017-01-02", periods=4, tz="America/New_York")
    pd.DataFrame({"path_id": 0, "split_id": [0, 0, 3, 3]}, index=idx).to_parquet(folder / "path_signals.parquet")
    for s, rate in ((0, 0.35), (3, 0.41)):
        (folder / f"split_{s:04d}.json").write_text(json.dumps({"meta_train_win_rate": rate}), encoding="utf-8")
    return folder


def test_win_rate_comes_from_the_matching_split(cfg, tmp_path):
    save_ticker(tmp_path, "CAT")
    assert load_ticker_paths(cfg, "CAT")["meta_train_win_rate"].tolist() == [0.35, 0.35, 0.41, 0.41]


def test_ambiguous_or_missing_results_are_refused(cfg, tmp_path):
    with pytest.raises(FileNotFoundError):
        find_split_dir(cfg, "CAT")
    save_ticker(tmp_path, "CAT")
    assert find_split_dir(cfg, "CAT").name == "cpcv_pilot_abc"
    save_ticker(tmp_path, "CAT", tag="def")
    with pytest.raises(FileNotFoundError):
        find_split_dir(cfg, "CAT")


def test_sharpe_ignores_days_before_a_ticker_starts():
    rng = np.random.default_rng(0)
    r = rng.normal(0.001, 0.01, (300, 2))
    r[:120, 1] = 0.0
    active = np.ones((300, 2))
    active[:120, 1] = 0
    out = sharpe_from_counts(np.ones((1, 300)), r, 252, active)[0]
    late = r[120:, 1]
    assert out[1] == pytest.approx(late.mean() / late.std(ddof=1) * np.sqrt(252))
    assert out[0] == pytest.approx(r[:, 0].mean() / r[:, 0].std(ddof=1) * np.sqrt(252))


def test_medians_are_paired_by_path():
    idx = pd.MultiIndex.from_product([["fixed", "ef3m"], ["A", "B"], [0, 1, 2]], names=["method", "ticker", "path_id"])
    sharpe = [0, 1, 2, -1, -1, -1, 0.5, 1.5, 2.5, -2, -2, 5]
    cols = ["net_pnl", "max_drawdown", "annual_turnover", "avg_gross_exposure", "n_trades"]
    med = ticker_medians(pd.DataFrame({"sharpe": sharpe, **{c: 0.0 for c in cols}}, index=idx))
    assert med.loc["fixed", "sharpe_change"].tolist() == [0, 0]
    assert med.loc["ef3m", "sharpe_change"].tolist() == [0.5, -1]


def test_each_ticker_counts_once():
    values = np.array([[1.0, 1.0, 1.0, 1.0, 5.0, 9.0]])
    assert median_over_tickers(values, np.array(["A", "A", "A", "A", "B", "C"]))[0] == 5


def test_ci_finds_a_real_gain_and_ignores_scaling(cfg):
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2017-01-02", periods=700, tz="America/New_York")
    cols = [f"{t}|path_{p:02d}" for t in "ABC" for p in range(2)]
    base = pd.DataFrame(rng.normal(0, 1e-3, (700, 6)), index=idx, columns=cols)
    base.iloc[:100, 2:4] = np.nan  # Mã B bắt đầu muộn hơn
    ci = sharpe_change_ci({"fixed": base, "budget": base * 7, "ef3m": base + 2e-4}, cfg)
    assert ci["budget"] == pytest.approx((0, 0), abs=1e-9)
    assert ci["ef3m"][0] > 1

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))