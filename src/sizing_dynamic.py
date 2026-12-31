"""Bước 28 (13.4): size động theo khoảng cách giữa giá dự báo và giá hiện tại.

    size = x / sqrt(w + x^2),   x = (giá dự báo - giá hiện tại) theo chiều của lệnh

TBL không có giá dự báo, nên suy ra từ xác suất thắng P (đã quy về tỷ lệ thắng thật) và hai rào:
    giá dự báo = P * giá chốt lời + (1 - P) * giá cắt lỗ
Mọi khoảng cách đo bằng sigma lúc vào lệnh, vì giá AAPL thay đổi nhiều lần trong giai đoạn này.

- dynamic_fixed: giữ nguyên giá dự báo từ lúc vào lệnh, đúng như sách. Giá vượt giá dự báo thì về 0
  cổ phiếu, giá quay lại thì mua lại, cho tới khi chạm rào.
- dynamic_update: mỗi phiên tính lại P theo vị trí của giá giữa hai rào. Giả định giá là chuyển động
  Brown có độ trôi, với độ trôi được chọn để P lúc vào lệnh đúng bằng xác suất của meta.

Size mới tính từ giá đóng cửa và khớp tại giá mở cửa phiên sau. Mỗi lệnh đổi size riêng, không lấy
trung bình các lệnh đang mở. File này không chạy trực tiếp, hãy chạy steps/step28_size_dynamic.py.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from src.backtest import ResizeFn
from src.cpcv_backtest import _session_date, dev_bars
from src.cpcv_runner import BASE_DIR, load_config
from src.cscv_pipeline import true_win_prob
from src.sizing_backtest import (
    METHOD_LABELS,
    backtest_sizing,
    compare_to_baseline,
    load_baseline_table,
    load_path_signals,
    print_comparison,
    size_statistics,
    sizing_config,
    summarize_sizing,
)
from src.sizing_probability import attach_train_win_rate

METHODS = ("dynamic_fixed", "dynamic_update")


def calibrate_w(divergence: float, bet_size: float) -> float:
    """w sao cho khoảng cách `divergence` cho đúng size `bet_size` (getW trong Snippet 10.4)."""
    return divergence**2 * (bet_size**-2 - 1)


def sigmoid_size(x: float, w: float) -> float:
    return x / np.sqrt(w + x * x)


def hit_probability(y: float, drift: float, pt: float, sl: float) -> float:
    """Xác suất chạm +pt trước -sl khi giá đang ở y (đơn vị sigma), với độ trôi cho trước."""
    if abs(drift) < 1e-9:
        return (y + sl) / (pt + sl)
    return float(np.expm1(-2 * drift * (y + sl)) / np.expm1(-2 * drift * (pt + sl)))


def implied_drift(win_prob: float, pt: float, sl: float) -> float:
    """Độ trôi để xác suất chạm chốt lời trước, tính từ giá vào lệnh, đúng bằng win_prob."""
    p = float(np.clip(win_prob, 1e-4, 1 - 1e-4))
    return float(brentq(lambda d: hit_probability(0.0, d, pt, sl) - p, -20.0, 20.0, xtol=1e-12))


def remaining_edge(method: str, y: float, win_prob: float, drift: float, pt: float, sl: float) -> float:
    """x: giá dự báo trừ giá hiện tại, theo chiều của lệnh. y là mức lãi hiện tại, đơn vị sigma."""
    y = float(np.clip(y, -sl, pt))
    p = win_prob if method == "dynamic_fixed" else hit_probability(y, drift, pt, sl)
    return p * (pt + sl) - sl - y


def dynamic_sizer(cfg: Dict[str, Any], method: str) -> Callable[[float, float, float], float]:
    """Trả về hàm (y, win_prob, drift) -> size đã làm tròn trong [0, 1]."""
    if method not in METHODS:
        raise ValueError(f"Không có cách đặt size '{method}'.")
    p13, tb = cfg["sizing"], cfg["triple_barrier"]
    pt, sl, step = float(tb["pt_mult"]), float(tb["sl_mult"]), float(p13["size_step"])
    w = calibrate_w(float(p13["dynamic_divergence"]), float(p13["dynamic_bet_size"]))

    def size(y: float, win_prob: float, drift: float) -> float:
        raw = sigmoid_size(remaining_edge(method, y, win_prob, drift, pt, sl), w)
        return float(np.clip(round(raw / step) * step, 0.0, 1.0))

    return size


def dynamic_signals(paths: pd.DataFrame, method: str, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Size lúc vào lệnh, kèm xác suất thắng và độ trôi để tính lại size ở các phiên sau."""
    tb = cfg["triple_barrier"]
    pt, sl = float(tb["pt_mult"]), float(tb["sl_mult"])
    sizer = dynamic_sizer(cfg, method)
    side = np.sign(paths["raw_bet_signal"].to_numpy(dtype=np.float64))
    prob = true_win_prob(paths["meta_prob"], paths["meta_train_win_rate"])
    drift, size = np.zeros(len(paths)), np.zeros(len(paths))
    for i in np.flatnonzero(side):
        drift[i] = implied_drift(prob[i], pt, sl)
        size[i] = sizer(0.0, prob[i], drift[i])
    return paths.assign(bet_signal=side * size, bet_size=size, win_prob=prob, drift=drift)


def make_resize(method: str, cfg: Dict[str, Any]) -> Callable[[pd.DataFrame], ResizeFn]:
    """Hàm đổi size cho backtest_sizing. Chỉ dùng giá đóng cửa phiên trước do bộ mô phỏng đưa vào."""
    sizer = dynamic_sizer(cfg, method)

    def for_path(signals: pd.DataFrame) -> ResizeFn:
        info = {t: (p, d) for t, p, d in zip(signals.index, signals["win_prob"], signals["drift"])}

        def resize(signal_time, side, entry_price, vol, last_close) -> float:
            win_prob, drift = info[signal_time]
            return sizer(side * (last_close / entry_price - 1) / vol, win_prob, drift)

        return resize

    return for_path


def run_dynamic() -> pd.DataFrame:
    cfg = load_config()
    p13, vol_col = cfg["sizing"], str(cfg["triple_barrier"]["vol_col"])
    tables = {"fixed": load_baseline_table(cfg)}

    print("[1/3] Nạp tín hiệu, xác suất meta và baseline 1%")
    paths = attach_train_win_rate(load_path_signals(cfg), cfg)
    bars = dev_bars(pd.read_parquet(BASE_DIR / cfg["data"]["volatility_path"]), cfg)
    config = sizing_config(cfg)
    w = calibrate_w(float(p13["dynamic_divergence"]), float(p13["dynamic_bet_size"]))
    print(f"      -> {paths['path_id'].nunique()} paths, {len(bars)} phiên "
          f"({_session_date(bars.index[0])} -> {_session_date(bars.index[-1])}), "
          f"size 1 = {config.unit_fraction:.2%} vốn, w = {w:.3f}")

    print("[2/3] Backtest từng cách đặt size, đổi size mỗi phiên")
    size_stats: Dict[str, Any] = {}
    for method in p13["dynamic_methods"]:
        signals = dynamic_signals(paths, method, cfg)
        tables[method], returns = backtest_sizing(
            signals, bars, config, vol_col, make_resize=make_resize(method, cfg)
        )
        size_stats[method] = {
            **size_statistics(signals),
            "median_resizes_per_trade": round(
                float((tables[method]["n_resizes"] / tables[method]["n_trades"]).median()), 2),
        }
        file = BASE_DIR / p13["dynamic_returns_path"].format(method=method)
        file.parent.mkdir(parents=True, exist_ok=True)
        returns.to_parquet(file)
    print_comparison(tables, size_stats)
    for m in p13["dynamic_methods"]:
        print(f"{METHOD_LABELS[m]}: trung bình đổi size {size_stats[m]['median_resizes_per_trade']:.1f} lần "
              f"mỗi lệnh, phí trung vị ${tables[m]['total_costs'].median():,.0f}. Size ở trên là lúc vào lệnh.")

    print("\n[3/3] Lưu bảng, lợi suất ngày và báo cáo")
    table = pd.concat({m: tables[m] for m in p13["dynamic_methods"]}, names=["method"])
    table_file, report_file = BASE_DIR / p13["dynamic_table_path"], BASE_DIR / p13["dynamic_report_path"]
    table.to_csv(table_file, encoding="utf-8-sig")  # utf-8-sig để Excel mở đúng
    report = {
        "methods": {m: METHOD_LABELS[m] for m in p13["dynamic_methods"]},
        "full_size_fraction": round(config.unit_fraction, 6),
        "max_concurrent_positions": config.max_concurrent_positions,
        "step_size": float(p13["size_step"]),
        "w": round(w, 6),
        "w_calibration": {"divergence_sigma": float(p13["dynamic_divergence"]),
                          "bet_size": float(p13["dynamic_bet_size"])},
        "one_way_cost_bps": round(config.one_way_cost_rate * 1e4, 4),
        "period": {"start": _session_date(bars.index[0]), "end": _session_date(bars.index[-1]),
                   "trading_days": len(bars)},
        "n_paths": len(tables["fixed"]),
        "entry_size_statistics": size_stats,
        "summary": {m: summarize_sizing(t) for m, t in tables.items()},
        "median_total_costs": {m: round(float(t["total_costs"].median()), 2) for m, t in tables.items()},
        "versus_baseline": compare_to_baseline(tables),
        "notes": [
            "PnL thô phụ thuộc vào lượng vốn dùng, nên chưa kết luận được cách nào tốt hơn từ PnL thô.",
            "Các path dùng chung dữ liệu nên không phải quan sát độc lập.",
            "Đổi size bằng lệnh thị trường tại giá mở cửa phiên sau, không dùng lệnh giới hạn như trong sách.",
            "Chưa có ngưỡng chặn các lần đổi size nhỏ. Phần đó thuộc Bước 29 (kiểm soát turnover).",
        ],
    }
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"      -> {table_file}\n      -> {report_file}")
    for m in p13["dynamic_methods"]:
        print(f"      -> {BASE_DIR / p13['dynamic_returns_path'].format(method=m)}")
    return table
