from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cpcv_runner import BASE_DIR, load_config, load_data, run_fingerprint, splitter_for
from src.dow30 import ticker_path
from src.ticker_cpcv import MODE, backtest_window, save_input_key, split_dir, ticker_config
from src.ticker_pipeline import DEV_FILE, VOL_FILE

CFG = load_config()
TICKERS = CFG["dow30"]["trial_tickers"]


@pytest.fixture(scope="module")
def configs():
    if not all(ticker_path(CFG, t, DEV_FILE).exists() for t in TICKERS):
        pytest.skip("Chưa chạy steps/step21_build_dow30_datasets.py")
    return {t: ticker_config(CFG, t) for t in TICKERS}


def test_ticker_config_only_changes_data_paths(configs):
    for t, c in configs.items():
        assert {k: v for k, v in c.items() if k != "data"} == {k: v for k, v in CFG.items() if k != "data"}
        changed = {k for k in c["data"] if c["data"][k] != CFG["data"][k]}
        assert changed == {"event_features_path", "volatility_path"}
        assert all(f"{t}_" in c["data"][k] for k in changed)


def test_each_ticker_has_its_own_result_folder(configs):
    dirs = {split_dir(c, t) for t, c in configs.items()}
    names = {d.name for d in dirs} | {f"cpcv_{MODE}_{run_fingerprint(CFG, MODE)}"}
    assert len(names) == len(TICKERS) + 1  # khác nhau, và khác cả bản AAPL từ 2012


def test_backtest_window_starts_at_first_event_and_stays_in_dev():
    idx = pd.date_range("2022-12-20", "2023-01-10", tz="America/New_York")
    w = backtest_window(pd.DataFrame({"Close": 1.0}, index=idx), idx[4], CFG)
    assert w.index[0] == idx[4] and w.index[-1] < pd.Timestamp("2023-01-01", tz="America/New_York")


def test_saved_predictions_match_each_split(configs):
    """Dự báo đã lưu phải phủ đúng tập test của từng lần chia và chỉ gồm sự kiện dev của mã đó."""
    for t, c in configs.items():
        d = split_dir(c, t)
        splitter = splitter_for(load_data(c), c, MODE)
        n = splitter.get_n_splits()
        if len(list(d.glob("split_*.json"))) < n:
            pytest.skip("Chưa chạy xong steps/step22_run_dow30_cpcv_pilot.py")
        for s in range(n):
            _, te = splitter.split_indices(s)
            pred = pd.read_parquet(d / f"split_{s:04d}.parquet")
            assert pred.index.equals(splitter.t1.index[te]), (t, s)
            assert pred["meta_prob"].between(0, 1).all()


@pytest.mark.parametrize("table_key, report_key, tickers", [
    ("trial_table_path", "trial_report_path", TICKERS),
    ("path_table_path", "cpcv_report_path", CFG["dow30"]["tickers"]),
])
def test_report_matches_table(table_key, report_key, tickers):
    f, r = BASE_DIR / CFG["dow30"][table_key], BASE_DIR / CFG["dow30"][report_key]
    if not r.exists():
        pytest.skip("Chưa chạy steps/step22_run_dow30_cpcv_pilot.py hoặc steps/step23_run_dow30_cpcv.py")
    table, report = pd.read_csv(f), json.loads(r.read_text(encoding="utf-8"))["tickers"]
    assert sorted(report) == sorted(tickers) and len(table) == 5 * len(tickers)
    for t, g in table.groupby("ticker"):
        assert report[t]["summary"]["sharpe"]["median"] == pytest.approx(g["sharpe"].median(), abs=1e-4)
        assert report[t]["overlap_violations"] == 0 and report[t]["period"]["end"] < "2023-01-01"
        assert np.isfinite(g["sharpe"]).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))


def test_rounding_noise_reuses_saved_results(tmp_path):
    """Đặc trưng lệch cỡ 1e-7 sau khi chạy lại Bước 21 thì dùng lại kết quả cũ; đổi giá hoặc tham số thì không."""
    idx = pd.date_range("2017-01-02", periods=60, tz="America/New_York")
    bars = pd.DataFrame({k: np.linspace(10, 20, 60) for k in ("Open", "High", "Low", "Close", "Volume")}, index=idx)
    events = pd.DataFrame({"t1": idx[5:15], "bin": [1, -1] * 5, "f": np.full(10, 1.2345650000001)}, index=idx[:10])
    root = tmp_path / "CAT"
    root.mkdir()
    ev, vol = root / f"CAT_{DEV_FILE}", root / f"CAT_{VOL_FILE}"
    events.to_parquet(ev)
    bars.to_parquet(vol)
    cfg = {**CFG, "dow30": {**CFG["dow30"], "output_dir": str(tmp_path)},
           "data": {**CFG["data"], "event_features_path": str(ev), "volatility_path": str(vol)}}
    first = split_dir(cfg, "CAT")
    first.mkdir()
    save_input_key(cfg, first)
    old_mark = run_fingerprint(cfg, MODE)
    events.assign(f=events["f"] * (1 - 1e-7)).to_parquet(ev)
    assert run_fingerprint(cfg, MODE) != old_mark
    assert split_dir(cfg, "CAT") == first
    changed = {**cfg, "features": {**cfg["features"], "max_warmup_bars": 1}}
    assert split_dir(changed, "CAT") != first
    bars.assign(Close=bars["Close"] * 1.01).to_parquet(vol)
    assert split_dir(cfg, "CAT") != first

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))