"""Bước 21 (2.2): chạy các bước 2-6 của TBL cho từng mã Dow 30, tách riêng bộ dev và OOS.

Dùng đúng các hàm và tham số config.yaml của Project 3; các file steps/step01 đến step12 giữ nguyên.
Bước 7 (chọn đặc trưng) KHÔNG chạy sẵn ở đây: CPCV chọn lại đặc trưng bên trong train của từng
lần chia, còn chọn trước trên toàn bộ dev sẽ để nhãn của khối test ảnh hưởng tới mô hình.
File này không chạy trực tiếp, hãy chạy steps/step21_build_dow30_datasets.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.cpcv_pipeline import prepare_cpcv_data
from src.cpcv_runner import BASE_DIR, load_config
from src.dow30 import REFERENCE, _write_parquet, ticker_path
from src.features import (
    align_event_features,
    generate_all_features,
    load_or_fetch_context_series,
    validate_features,
)
from src.labeling import add_vertical_barrier, get_bins, get_cusum_events_df, get_events
from src.volatility import get_daily_vol_afml, get_yang_zhang_vol
from src.weights import compute_sample_weights, validate_sample_weights

VOL_FILE = "ohlcv_volatility.parquet"
DEV_FILE = "event_features_dev.parquet"
OOS_FILE = "event_features_oos.parquet"
META_FILE = "dataset_meta.json"


def add_volatility(bars: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Bước 2: Yang-Zhang (đặt rào) và EWM của AFML, đều dịch một phiên."""
    c, out = cfg["volatility"], bars.copy()
    out["vol_yang_zhang"] = get_yang_zhang_vol(out, window=c["window"], shift_periods=c["shift_periods"])
    out["vol_ewm_afml"] = get_daily_vol_afml(out["Close"], lookback=c["lookback_ewm"],
                                             shift_periods=c["shift_periods"])
    return out


def label_events(bars: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Bước 3 và 4: lấy sự kiện CUSUM rồi gán nhãn triple-barrier 2:1."""
    cu, tb = cfg["cusum"], cfg["triple_barrier"]
    events = get_cusum_events_df(
        close=bars["Close"], threshold=float(cu["threshold_multiplier"]) * bars[cu["vol_col"]],
        use_log_returns=bool(cu["use_log_returns"]), min_threshold=float(cu["min_vol"]))
    t0 = pd.DatetimeIndex(events.index, name="t0")
    barriers = get_events(
        close=bars["Close"], t_events=t0, pt_sl=[float(tb["pt_mult"]), float(tb["sl_mult"])],
        trgt=bars[tb["vol_col"]], min_ret=float(tb["min_ret"]),
        t1=add_vertical_barrier(close_index=bars.index, t_events=t0, num_trading_days=int(tb["vertical_days"])),
        side=None, ohlc=bars[["Open", "High", "Low", "Close"]], execution=str(tb["execution"]))
    return get_bins(events=barriers, close=bars["Close"], vertical_barrier_zero=bool(tb["vertical_barrier_zero"]))


def load_market_context(index: pd.DatetimeIndex, cfg: Dict[str, Any]) -> Dict[str, pd.Series]:
    """SPY và VIX đã lưu của Project 3."""
    m, d = cfg["features"]["market_context"], cfg["data"]
    out = {}
    for name in ("spy", "vix"):
        cache = BASE_DIR / m[f"{name}_cache_path"]
        # Khi không tải được, hàm gốc tự sinh chuỗi SPY/VIX giả. Phải dừng ở đây thay vì dùng chuỗi đó.
        if not cache.exists():
            raise FileNotFoundError(f"Không tìm thấy {cache}. Vui lòng chạy steps/step06_build_features.py trước.")
        out[f"{name}_close"] = load_or_fetch_context_series(
            ticker=m[f"{name}_ticker"], cache_path=cache, start_date=d["start_date"],
            end_date=d["end_date"], tz=d["timezone"], target_index=index)
    return out


def build_event_dataset(ohlcv: pd.DataFrame, cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Bước 2-6 cho một mã: trả về (giá kèm volatility, ma trận sự kiện, thông tin fracdiff và trọng số)."""
    w = cfg["weights"]
    bars = add_volatility(ohlcv, cfg)
    weighted, concurrency, w_stats = compute_sample_weights(
        close=bars["Close"], labels_df=label_events(bars, cfg), clf_last_w=float(w["time_decay_last_w"]),
        normalize=bool(w["normalize_weights"]), min_weight=float(w["min_weight"]))
    validate_sample_weights(weighted, concurrency)
    # Bậc fracdiff được dò lại cho từng mã, chỉ trên dữ liệu tới features.fracdiff.calibration_end_date
    features, meta = generate_all_features(df_bars=bars, feat_cfg=cfg["features"],
                                           **load_market_context(bars.index, cfg))
    events = align_event_features(features, weighted, int(cfg["features"]["max_warmup_bars"]))
    validate_features(features, events, list(features.columns))
    meta["weights"] = w_stats
    return bars, events, meta


def split_dev_oos(events: pd.DataFrame, oos_start_date: str) -> Tuple[pd.DataFrame, pd.DataFrame, int]:
    """Dev: t0 và t1 đều trước OOS. Sự kiện cuối dev có nhãn kết thúc trong OOS bị bỏ khỏi cả hai bộ."""
    cut = pd.Timestamp(oos_start_date)
    if events.index.tz is not None:
        cut = cut.tz_localize(events.index.tz)
    before = events.index < cut
    dev = events[before & (events["t1"] < cut)]
    return dev, events[~before], int(before.sum() - len(dev))


def compare_datasets(new: pd.DataFrame, ref: pd.DataFrame, min_corr: float = 0.99) -> Dict[str, Any]:
    """So hai ma trận sự kiện: sự kiện, cột và nhãn phải trùng hẳn, các cột số phải gần như trùng.

    Không đòi các cột số trùng tuyệt đối, vì file đã lưu của Project 3 được tính từ một lần tải
    Yahoo khác file giá hiện có (giá lệch cỡ 1e-7). Vài đặc trưng so sánh hai số gần bằng nhau,
    như ADX, khuếch đại phần lệch đó. Chạy lại các Bước 2-6 thì hai bên trùng tuyệt đối.
    """
    same = new.index.equals(ref.index) and list(new.columns) == list(ref.columns)
    out: Dict[str, Any] = {"events": len(new), "columns": new.shape[1], "same_events_and_columns": bool(same),
                           "same_labels": False, "min_column_corr": None}
    if same:
        labels = [c for c in ref.columns if c in ("t1", "bin") or not pd.api.types.is_numeric_dtype(ref[c])]
        out["same_labels"] = bool(all((new[c].to_numpy() == ref[c].to_numpy()).all() for c in labels))
        a, b = (x[[c for c in ref.columns if c not in labels]].to_numpy(float) for x in (new, ref))
        exact = np.isclose(a, b, rtol=1e-9, atol=1e-12).all(axis=0)   # gồm cả cột hằng số, không có tương quan
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = [1.0 if e else float(np.corrcoef(a[:, j], b[:, j])[0, 1]) for j, e in enumerate(exact)]
        out["min_column_corr"] = float(np.min(corr))   # NaN lan ra min, nên cột hỏng không lọt qua
        out["exact_numeric_columns"] = int(exact.sum())
    out["match"] = bool(same and out["same_labels"] and out["min_column_corr"] >= min_corr)
    return out


def dataset_row(dev: pd.DataFrame, oos: pd.DataFrame, purged: int, meta: Dict[str, Any], n_groups: int) -> Dict[str, Any]:
    day = dev.index.tz_convert("UTC")
    share = dev["bin"].value_counts(normalize=True)
    # Với OOS chỉ đếm số sự kiện, không xem phân phối nhãn: giai đoạn này đang khóa
    return {
        "dev_events": len(dev), "boundary_purged": purged, "oos_events": len(oos),
        "first_dev_event": str(day[0].date()), "last_dev_event": str(day[-1].date()),
        "events_per_group": len(dev) // n_groups,
        "dev_share_long": round(float(share.get(1, 0.0)), 4),
        "dev_share_short": round(float(share.get(-1, 0.0)), 4),
        "dev_timeouts": int((dev["bin"] == 0).sum()),
        "d_log_close": meta["fracdiff_calibration"]["log_close"]["selected"]["d"],
    }


def _read(path: Path, hint: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy {path}. Vui lòng chạy {hint} trước.")
    return pd.read_parquet(path)


def run_ticker_datasets() -> Dict[str, Any]:
    cfg = load_config()
    c, d = cfg["dow30"], cfg["data"]
    n_groups = int(cfg["cpcv"]["pilot"]["n_groups"])

    print(f"[1/3] Kiểm chứng: chạy lại {REFERENCE} từ 2012 và so với kết quả đã lưu của Project 3")
    saved = _read(BASE_DIR / d["event_features_path"], "steps/step02_compute_volatility.py đến steps/step06_build_features.py")
    _, rebuilt, _ = build_event_dataset(_read(BASE_DIR / d["processed_path"], "steps/step01_download_data.py"), cfg)
    check = compare_datasets(rebuilt, saved)
    if not check["match"]:
        raise RuntimeError(f"Kết quả {REFERENCE} KHÔNG khớp với Project 3, chưa lưu mã nào. Chi tiết: {check}. "
                           "Nếu vừa đổi config.yaml, hãy chạy lại steps/step02_compute_volatility.py đến steps/step06_build_features.py.")
    print(f"    -> PASS: trùng {check['events']} sự kiện và nhãn, {check['columns']} cột, "
          f"tương quan thấp nhất của một cột {check['min_column_corr']:.4f}")

    print(f"[2/3] Tạo volatility, sự kiện, nhãn, trọng số và đặc trưng cho {len(c['tickers'])} mã")
    rows: Dict[str, Dict[str, Any]] = {}
    for i, t in enumerate(c["tickers"], 1):
        bars, events, meta = build_event_dataset(_read(ticker_path(cfg, t), "steps/step20_import_dow30_prices.py"), cfg)
        dev, oos, purged = split_dev_oos(events, cfg["cv"]["oos_start_date"])
        if dev.empty or oos.empty or not dev["t1"].max() < oos.index.min():
            raise RuntimeError(f"{t}: bộ dev hoặc OOS rỗng, hoặc hai bộ chồng lấn thời gian.")
        # Thử nạp đúng như CPCV sẽ nạp ở bước 2.4: phải có đủ nhãn meta cho cả hai chiều lệnh
        if len(prepare_cpcv_data(dev, bars, cfg).events) != len(dev):
            raise RuntimeError(f"{t}: CPCV nạp thiếu sự kiện dev.")
        _write_parquet(bars, ticker_path(cfg, t, VOL_FILE))
        _write_parquet(dev, ticker_path(cfg, t, DEV_FILE))
        _write_parquet(oos, ticker_path(cfg, t, OOS_FILE))
        ticker_path(cfg, t, META_FILE).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        rows[t] = dataset_row(dev, oos, purged, meta, n_groups)
        print(f"    [{i:2d}/{len(c['tickers'])}] {t:<5} dev {len(dev)} | OOS {len(oos)} | "
              f"từ {rows[t]['first_dev_event']} | d* = {rows[t]['d_log_close']}")

    print("[3/3] Tổng hợp")
    table = pd.DataFrame.from_dict(rows, orient="index").rename_axis("ticker")
    small = table.index[table["events_per_group"] < int(c["min_events_per_group"])].tolist()
    report = {
        "n_tickers": len(table),
        "oos_start_date": cfg["cv"]["oos_start_date"],
        "aapl_vs_project3": check,
        "dev_events": {k: int(getattr(table["dev_events"], k)()) for k in ("min", "median", "max", "sum")},
        "oos_events": {k: int(getattr(table["oos_events"], k)()) for k in ("min", "median", "max", "sum")},
        "first_dev_event": {"min": min(table["first_dev_event"]), "max": max(table["first_dev_event"])},
        "tickers_with_small_groups": small,
        "notes": [
            "Chọn đặc trưng (Bước 7) được làm lại trong train của từng lần chia CPCV, không chọn trước trên cả dev.",
            "Đặc trưng fracdiff cần 362-527 phiên khởi động, nên sự kiện đầu tiên muộn hơn đầu dữ liệu (01/2015) hơn hai năm.",
            "Với OOS chỉ đếm số sự kiện, không xem nhãn hay kết quả.",
        ],
    }
    table.to_csv(BASE_DIR / c["dataset_table_path"], encoding="utf-8-sig")
    (BASE_DIR / c["dataset_report_path"]).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    e = report["dev_events"]
    print(f"    -> Sự kiện dev mỗi mã: {e['min']} đến {e['max']}, trung vị {e['median']}; tổng {e['sum']:,}")
    if small:
        print(f"    [CẢNH BÁO] Nhóm CPCV quá ít sự kiện: {', '.join(small)}")
    print(f"    -> Đã lưu vào {BASE_DIR / c['output_dir']}")
    return report
