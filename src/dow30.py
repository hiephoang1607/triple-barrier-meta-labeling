"""Bước 20 (2.1): đưa giá ngày của 30 cổ phiếu Dow Jones từ Project 1 (EDA) về định dạng TBL.

Giá được điều chỉnh và làm sạch bằng đúng các hàm của Bước 1 (src/data.py), rồi AAPL được đối
chiếu với file AAPL sẵn có của TBL. File của Project 3 không bị ghi đè: mỗi mã có thư mục riêng
trong data/processed/dow30. File này không chạy trực tiếp, hãy chạy steps/step20_import_dow30_prices.py.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.cpcv_runner import BASE_DIR, load_config
from src.data import adjust_ohlc, clean_bar_data, validate_bar_data

PRICES = ["Open", "High", "Low", "Close"]
EDA_TO_TBL = {"open": "Open", "high": "High", "low": "Low", "close": "Close",
              "adj_close": "Adj Close", "volume": "Volume"}
REFERENCE = "AAPL"


def ticker_path(cfg: Dict[str, Any], ticker: str, name: str = "ohlcv_cleaned.parquet") -> Path:
    """Đường dẫn file của một mã, ví dụ data/processed/dow30/CAT/CAT_ohlcv_cleaned.parquet."""
    return BASE_DIR / cfg["dow30"]["output_dir"] / ticker / f"{ticker}_{name}"


def _write_parquet(df: pd.DataFrame, path: Path, **kwargs: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, engine="pyarrow", compression="snappy", **kwargs)
    os.replace(tmp, path)


def select_stocks(daily: pd.DataFrame, tickers: List[str], end_date: str) -> pd.DataFrame:
    """Giữ đúng các mã cần dùng (bỏ chỉ số DJI) và các phiên trước end_date, như Bước 1."""
    out = daily.assign(symbol=daily["symbol"].astype(str), date=pd.to_datetime(daily["date"]))
    out = out[out["symbol"].isin(tickers) & (out["date"] < pd.Timestamp(end_date))]
    missing = sorted(set(tickers) - set(out["symbol"]))
    if missing:
        raise ValueError(f"Dữ liệu EDA thiếu {len(missing)} mã: {', '.join(missing)}")
    return out[["symbol", "date", *EDA_TO_TBL]].sort_values(["symbol", "date"], ignore_index=True)


def load_snapshot(cfg: Dict[str, Any]) -> pd.DataFrame:
    """Đọc bản chụp đã chốt; nếu chưa có thì tạo từ thư mục EDA."""
    c = cfg["dow30"]
    snap, eda = BASE_DIR / c["snapshot_path"], (BASE_DIR / c["eda_daily_path"]).resolve()
    if snap.exists():
        print(f"    -> Dùng bản chụp đã chốt: {snap}")
        return select_stocks(pd.read_parquet(snap), c["tickers"], cfg["data"]["end_date"])
    if not eda.exists():
        raise FileNotFoundError(
            f"Không có bản chụp {snap} và cũng không thấy dữ liệu EDA tại {eda}. "
            "Hãy giải nén lại TBL_day_du.zip, hoặc sửa dow30.eda_daily_path trong configs/config.yaml.")
    source = eda.parent / "data_source.json"
    if source.exists() and json.loads(source.read_text(encoding="utf-8")).get("is_mock"):
        raise RuntimeError("Dữ liệu EDA đang là DỮ LIỆU GIẢ LẬP. Hãy chạy lại download_data.py và "
                           "run_stage1.py của EDA trước.")
    print(f"    -> Tạo bản chụp từ EDA: {eda}")
    daily = select_stocks(pd.read_parquet(eda), c["tickers"], cfg["data"]["end_date"])
    _write_parquet(daily, snap, index=False)
    return daily


def to_tbl_ohlcv(stock: pd.DataFrame, tz: str) -> pd.DataFrame:
    """Đổi bảng giá EDA của một mã sang bảng OHLCV của TBL, qua các hàm của Bước 1."""
    raw = stock.set_index("date")[list(EDA_TO_TBL)].rename(columns=EDA_TO_TBL)
    # clean_bar_data tự lấp ô trống và bỏ ngày trùng mà không báo, nên phải chặn trước ở đây
    if raw.isna().any().any() or raw.index.has_duplicates:
        raise ValueError("Dữ liệu EDA có ô trống hoặc trùng ngày")
    if (raw[[*PRICES, "Adj Close"]] <= 0).any().any() or (raw["Volume"] <= 0).any():
        raise ValueError("Dữ liệu EDA có giá hoặc khối lượng không dương")
    out = clean_bar_data(adjust_ohlc(raw), tz=tz)
    out.index = out.index.as_unit("ms")
    out.index.name, out.columns.name = "Date", "Price"
    validate_bar_data(out)
    return out


def compare_with_reference(new: pd.DataFrame, ref: pd.DataFrame, max_price_diff: float) -> Dict[str, Any]:
    """So bảng AAPL từ EDA với AAPL của TBL trên phần thời gian chung.

    Giá điều chỉnh của Yahoo bị nhân lại với một hằng số mỗi lần có cổ tức mới, nên hai lần tải
    khác ngày có thể lệch nhau đúng một hệ số chung. Hệ số đó được báo riêng (price_scale), còn
    max_price_diff áp cho phần lệch còn lại, là phần làm thay đổi lợi suất.
    """
    a_all, b_all = new.loc[new.index >= ref.index[0]], ref.loc[ref.index >= new.index[0]]
    common = a_all.index.intersection(b_all.index)
    if common.empty:
        raise ValueError("Hai bảng AAPL không có phiên chung")
    a, b = a_all.loc[common], b_all.loc[common]
    scale = float((a["Close"] / b["Close"]).median())
    diff = (a[PRICES] / (b[PRICES] * scale) - 1.0).abs()
    out = {
        "common_sessions": int(len(common)),
        "first_session": str(common[0].tz_convert("UTC").date()),
        "last_session": str(common[-1].tz_convert("UTC").date()),
        "sessions_only_in_eda": int(len(a_all.index.difference(b_all.index))),
        "sessions_only_in_tbl": int(len(b_all.index.difference(a_all.index))),
        "price_scale": scale,
        "max_relative_price_diff": {k: float(v) for k, v in diff.max().items()},
        "volume_mismatches": int((a["Volume"] != b["Volume"]).sum()),
        "tolerance": max_price_diff,
    }
    out["match"] = bool(out["sessions_only_in_eda"] == out["sessions_only_in_tbl"] == 0
                        and out["volume_mismatches"] == 0 and diff.max().max() <= max_price_diff)
    return out


def quality_row(stock: pd.DataFrame, bars: pd.DataFrame, calendar: pd.DatetimeIndex,
                oos_start: pd.Timestamp, extreme_return: float) -> Dict[str, Any]:
    day = bars.index.tz_convert("UTC").tz_localize(None)
    ret = bars["Close"].pct_change()
    # So giá sau làm sạch với giá chỉ mới điều chỉnh: lệch nghĩa là High/Low gốc đã bị sửa
    k = (stock["adj_close"] / stock["close"]).to_numpy()
    fixed = ((np.abs(bars["High"].to_numpy() / (stock["high"].to_numpy() * k) - 1) > 1e-6)
             | (np.abs(bars["Low"].to_numpy() / (stock["low"].to_numpy() * k) - 1) > 1e-6))
    return {
        "sessions": len(bars),
        "first_session": str(day[0].date()),
        "last_session": str(day[-1].date()),
        "dev_sessions": int((day < oos_start).sum()),
        "oos_sessions": int((day >= oos_start).sum()),
        "missing_vs_spy": int(len(calendar.difference(bars.index))),
        "extra_vs_spy": int(len(bars.index.difference(calendar))),
        "high_low_fixed": int(fixed.sum()),
        "extreme_moves": "; ".join(f"{day[i].date()} {ret.iloc[i]:+.1%}"
                                   for i in np.flatnonzero(ret.abs() > extreme_return)),
    }


def run_dow30_import() -> Dict[str, Any]:
    cfg = load_config()
    c, d = cfg["dow30"], cfg["data"]
    ref_file, spy_file = BASE_DIR / d["processed_path"], BASE_DIR / cfg["features"]["market_context"]["spy_cache_path"]
    for f, hint in ((ref_file, "steps/step01_download_data.py"), (spy_file, "steps/step06_build_features.py")):
        if not f.exists():
            raise FileNotFoundError(f"Không tìm thấy {f}. Vui lòng chạy {hint} trước.")

    print("[1/4] Đọc giá ngày đã làm sạch của Project 1 (EDA)")
    daily = load_snapshot(cfg)
    stocks = {t: s for t, s in daily.groupby("symbol", sort=True)}
    print(f"    -> {len(stocks)} cổ phiếu, {len(daily):,} dòng, đã bỏ chỉ số DJI và các phiên từ {d['end_date']}")

    print("[2/4] Điều chỉnh giá và làm sạch bằng các hàm của Bước 1...")
    bars = {t: to_tbl_ohlcv(s, d["timezone"]) for t, s in stocks.items()}

    print(f"[3/4] Đối chiếu {REFERENCE} từ EDA với {REFERENCE} của TBL...")
    check = compare_with_reference(bars[REFERENCE], pd.read_parquet(ref_file), float(c["max_price_diff"]))
    worst = max(check["max_relative_price_diff"].values())
    print(f"    -> {check['common_sessions']} phiên chung ({check['first_session']} đến {check['last_session']}), "
          f"lệch giá lớn nhất {worst:.1e}, {check['volume_mismatches']} phiên lệch khối lượng")
    if not check["match"]:
        raise RuntimeError(f"{REFERENCE} từ EDA KHÔNG khớp với TBL, chưa lưu mã nào. Chi tiết: "
                           f"{json.dumps(check, ensure_ascii=False)}")
    if abs(check["price_scale"] - 1) > float(c["max_price_diff"]):
        print(f"    [LƯU Ý] Hai bảng lệch một hệ số chung {check['price_scale']:.6f} do cổ tức mới; lợi suất không đổi.")
    print("    -> PASS")

    print("[4/4] Kiểm tra từng mã và lưu")
    spy = pd.read_parquet(spy_file).index
    calendar = spy[spy >= min(b.index[0] for b in bars.values())]
    oos_start = pd.Timestamp(cfg["cv"]["oos_start_date"])
    table = pd.DataFrame({t: quality_row(stocks[t], bars[t], calendar, oos_start, float(c["extreme_return"]))
                          for t in bars}).T.rename_axis("ticker")
    for t, b in bars.items():
        _write_parquet(b, ticker_path(cfg, t))
    table_file, report_file = BASE_DIR / c["table_path"], BASE_DIR / c["report_path"]
    table.to_csv(table_file, encoding="utf-8-sig")
    gaps = table.index[(table["missing_vs_spy"] + table["extra_vs_spy"]) > 0].tolist()
    report = {
        "n_tickers": len(bars),
        "tickers": list(bars),
        "first_session": min(table["first_session"]),
        "last_session": max(table["last_session"]),
        "oos_start_date": cfg["cv"]["oos_start_date"],
        "tickers_with_calendar_gaps": gaps,
        "high_low_fixed": int(table["high_low_fixed"].sum()),
        "extreme_moves": {t: v for t, v in table["extreme_moves"].items() if v},
        "aapl_check": check,
        "notes": [
            "Rổ 30 mã là thành phần hiện tại, không phải rổ theo từng thời điểm: có survivorship bias.",
            "Giá từ EDA bắt đầu năm 2015, còn AAPL của TBL bắt đầu năm 2012.",
            f"Các phiên từ {cfg['cv']['oos_start_date']} là OOS đã khóa; bước này chỉ kiểm tra chất lượng dữ liệu.",
        ],
    }
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(table[["sessions", "first_session", "last_session", "dev_sessions", "oos_sessions",
                 "missing_vs_spy", "high_low_fixed"]].to_string())
    if gaps:
        print(f"    [CẢNH BÁO] Các mã lệch lịch giao dịch với SPY: {', '.join(gaps)}")
    for t, v in report["extreme_moves"].items():
        print(f"    [Cần rà] {t}: {v}")
    print(f"    -> Đã lưu {len(bars)} mã vào {BASE_DIR / c['output_dir']}")
    print(f"    -> Bảng kiểm tra: {table_file.name}, báo cáo: {report_file.name}")
    return report
