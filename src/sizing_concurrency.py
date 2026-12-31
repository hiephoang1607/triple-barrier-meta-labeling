"""Bước 27 (13.3): đặt size theo số lệnh long và short đang mở, không dùng xác suất.

Tại mỗi sự kiện t: c_long và c_short là số lệnh meta chọn còn mở, tính cả lệnh vừa phát sinh.
- budget: m = c_long / max(c_long) - c_short / max(c_short).
- ef3m:   khớp hỗn hợp hai phân phối chuẩn F vào c = c_long - c_short, rồi
          m = (F[c] - F[0]) / (1 - F[0]) nếu c >= 0, m = (F[c] - F[0]) / F[0] nếu c < 0.

m là vị thế ròng nên lấy tại lúc vào lệnh, và lệnh mới nhận size = m theo chiều của nó. Nếu vị thế ròng
bằng 0 hoặc ngược chiều thì bỏ lệnh. Mức tối đa và F chỉ học từ các sự kiện đã xảy ra trong cùng path.
File này không chạy trực tiếp, hãy chạy steps/step27_size_budget_ef3m.py.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.cpcv_backtest import _session_date, dev_bars
from src.cpcv_runner import BASE_DIR, load_config
from src.ef3m import fit_ef3m
from src.models import discrete_signal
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


def count_open_bets(side: np.ndarray, t0: pd.DatetimeIndex, t1: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    """Số lệnh long và short còn mở tại từng t0. Lệnh có hiệu lực trong [t0, t1)."""
    start = pd.DatetimeIndex(t0).tz_convert("UTC").as_unit("ns").asi8
    end = pd.DatetimeIndex(t1).tz_convert("UTC").as_unit("ns").asi8
    is_open = (start[None, :] <= start[:, None]) & (start[:, None] < end[None, :])
    return (is_open & (side > 0)).sum(axis=1), (is_open & (side < 0)).sum(axis=1)


def budget_position(c_long: np.ndarray, c_short: np.ndarray) -> np.ndarray:
    """Vị thế ròng theo budgeting. Mức tối đa là mức lớn nhất đã thấy tới thời điểm đó."""
    max_long = np.maximum(np.maximum.accumulate(c_long), 1)
    max_short = np.maximum(np.maximum.accumulate(c_short), 1)
    return c_long / max_long - c_short / max_short


def ef3m_position(
    c: np.ndarray, warmup: np.ndarray, min_events: int, refit_every: int
) -> Tuple[np.ndarray, int]:
    """Vị thế ròng theo EF3M và số lần khớp. `warmup` được dùng tới khi có đủ min_events sự kiện."""
    out, n_fits, mix = np.array(warmup, dtype=np.float64), 0, None
    for i in range(min_events, len(c), refit_every):
        fitted = fit_ef3m(c[:i])  # Chỉ các sự kiện trước i
        if fitted is not None:
            mix, n_fits = fitted, n_fits + 1
        if mix is None:
            continue
        f0 = mix.cdf(0.0)
        for k in range(i, min(i + refit_every, len(c))):
            width = 1 - f0 if c[k] >= 0 else f0
            out[k] = np.clip((mix.cdf(float(c[k])) - f0) / width, -1, 1) if width > 1e-12 else np.sign(c[k])
    return out, n_fits


def concurrency_signals(paths: pd.DataFrame, method: str, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Tín hiệu và size của từng path, tính riêng cho mỗi path. Cột net_position giữ vị thế ròng m."""
    if method not in ("budget", "ef3m"):
        raise ValueError(f"Không có cách đặt size '{method}'.")
    p13, out = cfg["sizing"], []
    for _, path in paths.groupby("path_id"):
        side_all = np.sign(path["raw_bet_signal"].to_numpy(dtype=np.float64))
        kept = side_all != 0
        side, bets = side_all[kept], path[kept]
        size, net = np.zeros(len(path)), np.zeros(len(path))
        if kept.any():
            c_long, c_short = count_open_bets(side, bets.index, bets["t1"])
            m = budget_position(c_long, c_short)
            if method == "ef3m":
                m, _ = ef3m_position(
                    c_long - c_short, m, int(p13["ef3m_min_events"]), int(p13["ef3m_refit_every"])
                )
            net[kept] = m
            size[kept] = discrete_signal(np.clip(side * m, 0.0, 1.0), step_size=float(p13["size_step"]))
        out.append(path.assign(bet_signal=side_all * size, bet_size=size, net_position=net))
    return pd.concat(out)


def run_concurrency() -> pd.DataFrame:
    cfg = load_config()
    p13, vol_col = cfg["sizing"], str(cfg["triple_barrier"]["vol_col"])
    tables = {"fixed": load_baseline_table(cfg)}

    print("[1/3] Nạp tín hiệu và baseline 1%")
    paths = load_path_signals(cfg)
    bars = dev_bars(pd.read_parquet(BASE_DIR / cfg["data"]["volatility_path"]), cfg)
    config = sizing_config(cfg)
    kept = paths[paths["raw_bet_signal"].ne(0)]
    counts = [
        count_open_bets(np.sign(p["raw_bet_signal"].to_numpy()), p.index, p["t1"])
        for _, p in kept.groupby("path_id")
    ]
    max_long, max_short = (int(max(c[k].max() for c in counts)) for k in (0, 1))
    print(f"      -> {paths['path_id'].nunique()} paths, {len(bars)} phiên "
          f"({_session_date(bars.index[0])} -> {_session_date(bars.index[-1])}), "
          f"size 1 = {config.unit_fraction:.2%} vốn")
    print(f"      -> Mở cùng lúc nhiều nhất {max_long} lệnh long, {max_short} lệnh short")

    print("[2/3] Backtest từng cách đặt size")
    size_stats: Dict[str, Any] = {}
    for method in p13["concurrency_methods"]:
        signals = concurrency_signals(paths, method, cfg)
        tables[method], returns = backtest_sizing(signals, bars, config, vol_col)
        size_stats[method] = size_statistics(signals)
        file = BASE_DIR / p13["concurrency_returns_path"].format(method=method)
        file.parent.mkdir(parents=True, exist_ok=True)
        returns.to_parquet(file)
    print_comparison(tables, size_stats)

    print("\n[3/3] Lưu bảng, lợi suất ngày và báo cáo")
    table = pd.concat({m: tables[m] for m in p13["concurrency_methods"]}, names=["method"])
    table_file = BASE_DIR / p13["concurrency_table_path"]
    report_file = BASE_DIR / p13["concurrency_report_path"]
    table.to_csv(table_file, encoding="utf-8-sig")  # utf-8-sig để Excel mở đúng
    report = {
        "methods": {m: METHOD_LABELS[m] for m in p13["concurrency_methods"]},
        "full_size_fraction": round(config.unit_fraction, 6),
        "max_concurrent_positions": config.max_concurrent_positions,
        "step_size": float(p13["size_step"]),
        "ef3m": {"min_events": int(p13["ef3m_min_events"]), "refit_every": int(p13["ef3m_refit_every"])},
        "one_way_cost_bps": round(config.one_way_cost_rate * 1e4, 4),
        "period": {"start": _session_date(bars.index[0]), "end": _session_date(bars.index[-1]),
                   "trading_days": len(bars)},
        "n_paths": len(tables["fixed"]),
        "max_open_long": max_long,
        "max_open_short": max_short,
        "size_statistics": size_stats,
        "summary": {m: summarize_sizing(t) for m, t in tables.items()},
        "versus_baseline": compare_to_baseline(tables),
        "notes": [
            "PnL thô phụ thuộc vào lượng vốn dùng, nên chưa kết luận được cách nào tốt hơn từ PnL thô.",
            "Các path dùng chung dữ liệu nên không phải quan sát độc lập.",
            "Size chốt lúc vào lệnh và không đổi khi số lệnh đang mở thay đổi sau đó.",
            "EF3M dùng size của budgeting cho tới khi path có đủ số sự kiện tối thiểu.",
        ],
    }
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"      -> {table_file}\n      -> {report_file}")
    for m in p13["concurrency_methods"]:
        print(f"      -> {BASE_DIR / p13['concurrency_returns_path'].format(method=m)}")
    return table
