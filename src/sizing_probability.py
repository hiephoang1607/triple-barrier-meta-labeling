"""Bước 26 (13.2): đặt size theo xác suất meta, lấy trung bình các lệnh đang mở.

    z = (p - p0) / sqrt(p (1 - p)),   size = 2 Phi(z) - 1,   size âm thì bỏ lệnh

- prob_half: p0 = 0,5 và p là xác suất meta gốc, đúng công thức trong sách.
- prob_breakeven: p0 = 1/3, điểm hòa vốn khi chốt lời 2 sigma và cắt lỗ 1 sigma. Meta được huấn luyện
  với trọng số cân bằng lớp nên xác suất gốc cao hơn tỷ lệ thắng thật. Bản này quy p về tỷ lệ thắng
  thật trước, dùng tỷ lệ thắng trên train của chính lần chia đó (hàm confidence_size của Bước 17).

Cả hai chỉ xét các lệnh meta đã chọn, cùng tập lệnh với baseline 1%. File này không chạy trực tiếp,
hãy chạy steps/step26_size_by_probability.py.
"""

from __future__ import annotations

import json
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.cpcv_backtest import _session_date, dev_bars
from src.cpcv_runner import BASE_DIR, load_config, run_fingerprint
from src.cscv_pipeline import confidence_size
from src.models import avg_active_signals, compute_bet_size_from_prob, discrete_signal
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


def attach_train_win_rate(paths: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Gắn tỷ lệ thắng của nhãn meta trên train (cột meta_train_win_rate) theo từng lần chia."""
    mode = str(cfg["sizing"]["mode"])
    folder = BASE_DIR / cfg["data"]["cscv_dir"] / f"{mode}_{run_fingerprint(cfg, mode)}"
    rates = {}
    for split_id in sorted(paths["split_id"].unique()):
        file = folder / f"split_{split_id:04d}_ensemble.parquet"
        if not file.exists():
            raise FileNotFoundError(
                f"Không tìm thấy tỷ lệ thắng trên train: {file}. Chạy steps/step17_measure_pbo_cscv.py trước."
            )
        rates[split_id] = float(pd.read_parquet(file, columns=["meta_train_win_rate"]).iloc[0, 0])
    return paths.assign(meta_train_win_rate=paths["split_id"].map(rates))


def raw_sizes(paths: pd.DataFrame, method: str, cfg: Dict[str, Any]) -> pd.Series:
    """Size trong [0, 1] của từng lệnh, trước khi lấy trung bình. Lệnh meta bỏ qua có size 0."""
    side = np.sign(paths["raw_bet_signal"].to_numpy(dtype=np.float64))
    prob = paths["meta_prob"].to_numpy(dtype=np.float64)
    if method == "prob_half":
        size = np.abs(compute_bet_size_from_prob(prob, side, prob_threshold=0.5))
    elif method == "prob_breakeven":
        tb = cfg["triple_barrier"]
        size = confidence_size(
            prob, paths["meta_train_win_rate"].to_numpy(), float(tb["pt_mult"]), float(tb["sl_mult"])
        )
    else:
        raise ValueError(f"Không có cách đặt size '{method}'.")
    return pd.Series(np.where(side != 0, size, 0.0), index=paths.index)


def probability_signals(paths: pd.DataFrame, method: str, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Tín hiệu đã lấy trung bình các lệnh đang mở và làm tròn, tính riêng cho từng path."""
    step = float(cfg["sizing"]["prob_step_size"])
    out = []
    for _, path in paths.groupby("path_id"):
        raw = raw_sizes(path, method, cfg)
        kept = raw.gt(0)
        size = pd.Series(0.0, index=path.index)
        if kept.any():
            size.loc[kept] = avg_active_signals(raw[kept], t1=path.loc[kept, "t1"])
        size = discrete_signal(size, step_size=step)
        out.append(path.assign(bet_signal=np.sign(path["raw_bet_signal"]) * size, bet_size=size))
    return pd.concat(out)


def run_probability() -> pd.DataFrame:
    cfg = load_config()
    p13, vol_col = cfg["sizing"], str(cfg["triple_barrier"]["vol_col"])
    tables = {"fixed": load_baseline_table(cfg)}

    print("[1/3] Nạp tín hiệu, xác suất meta và baseline 1%")
    paths = attach_train_win_rate(load_path_signals(cfg), cfg)
    bars = dev_bars(pd.read_parquet(BASE_DIR / cfg["data"]["volatility_path"]), cfg)
    config = sizing_config(cfg)
    kept = paths["raw_bet_signal"].ne(0)
    print(f"      -> {paths['path_id'].nunique()} paths, {len(bars)} phiên "
          f"({_session_date(bars.index[0])} -> {_session_date(bars.index[-1])}), "
          f"size 1 = {config.unit_fraction:.2%} vốn")
    print(f"      -> Lệnh meta chọn: xác suất meta trung bình {paths.loc[kept, 'meta_prob'].mean():.3f}, "
          f"tỷ lệ thắng thật {paths.loc[kept, 'meta_label'].mean():.3f}")

    print("[2/3] Backtest từng cách đặt size")
    size_stats: Dict[str, Any] = {}
    for method in p13["prob_methods"]:
        raw = raw_sizes(paths, method, cfg)[kept]
        signals = probability_signals(paths, method, cfg)
        tables[method], returns = backtest_sizing(signals, bars, config, vol_col)
        size_stats[method] = {
            **size_statistics(signals), "share_with_negative_edge": round(float(raw.le(0).mean()), 4),
        }
        file = BASE_DIR / p13["prob_returns_path"].format(method=method)
        file.parent.mkdir(parents=True, exist_ok=True)
        returns.to_parquet(file)

    print_comparison(tables, size_stats)

    print("\n[3/3] Lưu bảng, lợi suất ngày và báo cáo")
    table = pd.concat({m: tables[m] for m in p13["prob_methods"]}, names=["method"])
    table_file, report_file = BASE_DIR / p13["prob_table_path"], BASE_DIR / p13["prob_report_path"]
    table.to_csv(table_file, encoding="utf-8-sig")  # utf-8-sig để Excel mở đúng
    report = {
        "methods": {m: METHOD_LABELS[m] for m in p13["prob_methods"]},
        "full_size_fraction": round(config.unit_fraction, 6),
        "max_concurrent_positions": config.max_concurrent_positions,
        "step_size": float(p13["prob_step_size"]),
        "one_way_cost_bps": round(config.one_way_cost_rate * 1e4, 4),
        "period": {"start": _session_date(bars.index[0]), "end": _session_date(bars.index[-1]),
                   "trading_days": len(bars)},
        "n_paths": len(tables["fixed"]),
        "meta_trades": {
            "mean_meta_prob": round(float(paths.loc[kept, "meta_prob"].mean()), 4),
            "actual_win_rate": round(float(paths.loc[kept, "meta_label"].mean()), 4),
        },
        "size_statistics": size_stats,
        "summary": {m: summarize_sizing(t) for m, t in tables.items()},
        "versus_baseline": compare_to_baseline(tables),
        "notes": [
            "PnL thô phụ thuộc vào lượng vốn dùng, nên chưa kết luận được cách nào tốt hơn từ PnL thô.",
            "Các path dùng chung dữ liệu nên không phải quan sát độc lập.",
            "Bước làm tròn 0,01 được chọn từ phân phối size, trước khi xem PnL.",
        ],
    }
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"      -> {table_file}\n      -> {report_file}")
    for m in p13["prob_methods"]:
        print(f"      -> {BASE_DIR / p13['prob_returns_path'].format(method=m)}")
    return table
