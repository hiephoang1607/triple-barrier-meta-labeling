from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cpcv_runner import load_config
from src.dow30 import ticker_path
from src.ticker_pipeline import (
    DEV_FILE, OOS_FILE, build_event_dataset, compare_datasets, load_market_context, split_dev_oos,
)

CFG = load_config()
SAMPLE = "CAT"


@pytest.fixture(scope="module")
def ohlcv():
    f = ticker_path(CFG, SAMPLE)
    if not f.exists():
        pytest.skip("Chưa chạy steps/step20_import_dow30_prices.py")
    return pd.read_parquet(f)


@pytest.fixture(scope="module")
def built(ohlcv):
    return build_event_dataset(ohlcv, CFG)


def make_events(t0, t1):
    tz = "America/New_York"
    return pd.DataFrame({"t1": pd.DatetimeIndex(t1).tz_localize(tz), "bin": 1},
                        index=pd.DatetimeIndex(t0).tz_localize(tz))


def test_split_drops_labels_that_cross_into_oos():
    ev = make_events(["2022-12-01", "2022-12-20", "2023-01-05"], ["2022-12-10", "2023-01-10", "2023-01-20"])
    dev, oos, purged = split_dev_oos(ev, "2023-01-01")
    assert [len(dev), len(oos), purged] == [1, 1, 1] and dev["t1"].max() < oos.index.min()


def test_dev_features_do_not_depend_on_oos_prices(ohlcv, built):
    """Đổi giá từ 2023 trở đi: nhãn, đặc trưng và bậc fracdiff của dev phải giữ nguyên."""
    changed = ohlcv.copy()
    late = changed.index >= pd.Timestamp("2023-01-01", tz="America/New_York")
    walk = np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.03, late.sum())))
    for c in ("Open", "High", "Low", "Close"):
        changed.loc[late, c] *= walk
    _, events, meta = build_event_dataset(changed, CFG)
    a, b = (split_dev_oos(e, CFG["cv"]["oos_start_date"])[0] for e in (built[1], events))
    # Trọng số được chuẩn hóa trên toàn bộ sự kiện (như Bước 5), nên chỉ khác nhau một hệ số tỷ lệ
    weights = ["ret_weight", "time_decay", "sample_weight"]
    pd.testing.assert_frame_equal(a.drop(columns=weights), b.drop(columns=weights))
    assert meta["fracdiff_calibration"] == built[2]["fracdiff_calibration"]


def test_comparison_catches_changed_label_feature_and_event(built):
    ref = built[1]
    assert compare_datasets(ref.copy(), ref)["match"]
    label, feature = ref.copy(), ref.copy()
    label.iloc[3, label.columns.get_loc("bin")] *= -1
    feature["tech_rsi_ewm_5"] = feature["tech_rsi_ewm_5"].to_numpy()[::-1]
    for bad in (label, feature, ref.iloc[1:]):
        assert not compare_datasets(bad, ref)["match"]


def test_missing_context_file_stops_instead_of_using_synthetic_series(ohlcv):
    cfg = {**CFG, "features": {**CFG["features"], "market_context": {
        **CFG["features"]["market_context"], "vix_cache_path": "data/raw/khong_co.parquet"}}}
    with pytest.raises(FileNotFoundError):
        load_market_context(ohlcv.index, cfg)


def test_saved_datasets_are_clean_and_separated():
    if not ticker_path(CFG, SAMPLE, DEV_FILE).exists():
        pytest.skip("Chưa chạy steps/step21_build_dow30_datasets.py")
    columns = None
    for t in CFG["dow30"]["tickers"]:
        dev, oos = (pd.read_parquet(ticker_path(CFG, t, f)) for f in (DEV_FILE, OOS_FILE))
        columns = list(dev.columns) if columns is None else columns
        assert list(dev.columns) == list(oos.columns) == columns, t
        assert dev["t1"].max() < pd.Timestamp("2023-01-01", tz="America/New_York") <= oos.index.min(), t
        assert np.isfinite(dev.select_dtypes("number").to_numpy(float)).all(), t


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
