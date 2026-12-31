from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cpcv_runner import BASE_DIR, load_config
from src.dow30 import compare_with_reference, select_stocks, ticker_path, to_tbl_ohlcv

TZ = "America/New_York"


def make_stock(symbol="AAA", n=40, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame({
        "symbol": symbol, "date": pd.bdate_range("2022-11-15", periods=n),
        "open": close * 0.999, "high": close * 1.01, "low": close * 0.99, "close": close,
        "adj_close": close * np.linspace(0.9, 1.0, n), "volume": np.arange(1, n + 1) * 1000,
    })


def test_select_drops_index_and_sessions_from_end_date():
    daily = pd.concat([make_stock("AAA"), make_stock("DJI", seed=1)])
    out = select_stocks(daily, ["AAA"], "2022-12-30")
    assert set(out["symbol"]) == {"AAA"} and out["date"].max() == pd.Timestamp("2022-12-29")
    with pytest.raises(ValueError, match="BBB"):
        select_stocks(daily, ["AAA", "BBB"], "2022-12-30")


def test_conversion_adjusts_all_prices_and_keeps_session_date():
    s = make_stock()
    out = to_tbl_ohlcv(s, TZ)
    k = (s["adj_close"] / s["close"]).to_numpy()
    for new, old in (("Open", "open"), ("High", "high"), ("Low", "low"), ("Close", "close")):
        np.testing.assert_allclose(out[new], s[old] * k)
    assert out["Volume"].tolist() == s["volume"].tolist()
    assert out.index.tz_convert("UTC").tz_localize(None).tolist() == s["date"].tolist()


@pytest.mark.parametrize("column, value", [("close", np.nan), ("open", 0.0), ("volume", 0)])
def test_bad_source_rows_are_rejected_not_silently_filled(column, value):
    s = make_stock()
    s[column] = s[column].astype(float)
    s.loc[5, column] = value
    with pytest.raises(ValueError):
        to_tbl_ohlcv(s, TZ)


def test_comparison_ignores_common_scale_but_catches_real_differences():
    ref = to_tbl_ohlcv(make_stock(), TZ)
    scaled = ref.copy()
    scaled[["Open", "High", "Low", "Close"]] *= 0.995
    r = compare_with_reference(scaled, ref, 1e-5)
    assert r["match"] and r["price_scale"] == pytest.approx(0.995)

    price = ref.copy()
    price.iloc[7, price.columns.get_loc("Low")] *= 0.999
    volume = ref.copy()
    volume.iloc[7, volume.columns.get_loc("Volume")] += 1
    shifted = ref.copy()
    shifted.index = shifted.index + pd.Timedelta(days=1)
    for bad in (price, volume, ref.drop(ref.index[7]), shifted):
        assert not compare_with_reference(bad, ref, 1e-5)["match"]


def test_saved_files_share_tbl_schema_and_calendar():
    cfg = load_config()
    if not ticker_path(cfg, "AAPL").exists():
        pytest.skip("Chưa chạy steps/step20_import_dow30_prices.py")
    ref = pd.read_parquet(BASE_DIR / cfg["data"]["processed_path"])
    calendar = ref.index[ref.index >= pd.Timestamp("2015-01-01", tz="UTC")]
    assert len(cfg["dow30"]["tickers"]) == 30 and "DJI" not in cfg["dow30"]["tickers"]
    for t in cfg["dow30"]["tickers"]:
        b = pd.read_parquet(ticker_path(cfg, t))
        pd.testing.assert_series_equal(b.dtypes, ref.dtypes)
        assert b.index.dtype == ref.index.dtype and b.index.name == ref.index.name
        assert b.index.equals(calendar), t


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
