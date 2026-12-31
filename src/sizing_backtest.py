"""Project 13: backtest các cách đặt size trên những path CPCV đã lưu, không huấn luyện lại.

Mọi cách đặt size dùng chung tín hiệu, giá, phí và giới hạn số lệnh, chỉ khác bet_size và tỷ lệ
vốn mỗi lệnh. File này không chạy trực tiếp, hãy chạy các Bước 25-32 trong thư mục steps.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.backtest import (
    BacktestConfig,
    ResizeFn,
    compute_buy_and_hold_series,
    evaluate_backtest_performance,
    run_event_driven_backtest,
)
from src.cpcv_backtest import _session_date, build_backtest_config, dev_bars
from src.cpcv_runner import BASE_DIR, load_config, run_fingerprint

METHOD_LABELS = {
    "fixed": "Cố định 1%",
    "prob_half": "Xác suất, p0 = 0,5",
    "prob_breakeven": "Xác suất, p0 hòa vốn",
    "budget": "Budgeting",
    "ef3m": "EF3M",
    "dynamic_fixed": "Động, dự báo cố định",
    "dynamic_update": "Động, dự báo cập nhật",
}
SUMMARY_COLS = (
    "net_pnl", "sharpe", "max_drawdown", "annual_turnover", "avg_gross_exposure", "avg_active_bets",
)


def load_path_signals(cfg: Dict[str, Any]) -> pd.DataFrame:
    """Tín hiệu và xác suất meta của từng path, do Bước 14 hoặc 15 lưu lại."""
    mode = str(cfg["sizing"]["mode"])
    folder = BASE_DIR / cfg["data"]["cpcv_dir"] / f"{mode}_{run_fingerprint(cfg, mode)}"
    file = folder / "path_signals.parquet"
    if not file.exists():
        hint = {"pilot": "steps/step14_run_cpcv_pilot.py"}.get(mode, "steps/step15_run_cpcv_36_paths.py")
        raise FileNotFoundError(
            f"Không tìm thấy tín hiệu path khớp với dữ liệu và cấu hình hiện tại: {file}. "
            f"Vui lòng chạy {hint} trước."
        )
    return pd.read_parquet(file)


def sizing_config(cfg: Dict[str, Any], position_fraction: Optional[float] = None) -> BacktestConfig:
    """Phí và rào giá như Bước 11, riêng giới hạn số lệnh và vốn mỗi lệnh theo Project 13.

    position_fraction = None: lệnh có bet_size = 1 dùng 1/12 vốn, nên 12 lệnh đầy đủ vừa hết vốn.
    """
    return replace(
        build_backtest_config(cfg),
        max_concurrent_positions=int(cfg["sizing"]["max_concurrent_positions"]),
        position_fraction=None if position_fraction is None else float(position_fraction),
    )


def fixed_size_signals(paths: pd.DataFrame) -> pd.DataFrame:
    """Baseline: giữ đúng các lệnh meta đã chọn, mọi lệnh có size bằng nhau."""
    side = np.sign(paths["raw_bet_signal"].astype(float))
    return paths.assign(bet_signal=side, bet_size=side.abs())


def backtest_sizing(
    paths: pd.DataFrame,
    bars: pd.DataFrame,
    config: BacktestConfig,
    vol_col: str,
    make_resize: Optional[Callable[[pd.DataFrame], ResizeFn]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Trả về (bảng mỗi dòng một path, lợi suất ngày mỗi cột một path).

    make_resize nhận tín hiệu của một path và trả về hàm đổi size của lệnh đang mở (size động).
    """
    bh = compute_buy_and_hold_series(bars, config)
    rows, returns = {}, {}
    for pid, signals in paths.groupby("path_id"):
        resize_fn = make_resize(signals) if make_resize is not None else None
        daily, trades = run_event_driven_backtest(
            bars, signals, config, vol_col=vol_col, resize_fn=resize_fn
        )
        rep = evaluate_backtest_performance(daily, trades, bh, config)
        perf, cost = rep["strategy_performance"], rep["turnover_and_costs"]
        n_signals = int(signals["bet_size"].gt(0).sum())
        rows[int(pid)] = {
            "net_pnl": perf["net_dollar_pnl"],
            "total_return": perf["total_return"],
            "sharpe": perf["annualized_sharpe"],
            "max_drawdown": perf["max_drawdown"],
            "volatility": perf["annualized_volatility"],
            "annual_turnover": cost["annualized_turnover"],
            "total_costs": cost["total_transaction_costs"],
            "avg_gross_exposure": float(daily["gross_exposure"].mean()),
            "max_gross_exposure": float(daily["gross_exposure"].max()),
            "avg_active_bets": float(daily["active_positions"].mean()),
            "max_active_bets": int(daily["active_positions"].max()),
            "n_signals": n_signals,
            "n_trades": int(len(trades)),
            "hit_rate": rep["trade_and_hhi_statistics"]["hit_rate"],
        }
        if config.dd_soft_limit is not None:
            rows[int(pid)]["days_braked"] = int(daily["drawdown_brake"].lt(1).sum())
            rows[int(pid)]["days_stopped"] = int(daily["drawdown_brake"].eq(0).sum())
        if make_resize is not None:
            rows[int(pid)]["n_resizes"] = int(trades["n_resizes"].sum()) if len(trades) else 0
        returns[f"path_{int(pid):02d}"] = daily["strategy_ret"]
    table = pd.DataFrame.from_dict(rows, orient="index").rename_axis("path_id")
    return table, pd.DataFrame(returns)


def summarize_sizing(table: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    return {
        col: {
            "median": round(float(table[col].median()), 6),
            "p05": round(float(table[col].quantile(0.05)), 6),
            "p95": round(float(table[col].quantile(0.95)), 6),
        }
        for col in SUMMARY_COLS
    }


def load_baseline_table(cfg: Dict[str, Any]) -> pd.DataFrame:
    file = BASE_DIR / cfg["sizing"]["baseline_table_path"]
    if not file.exists():
        raise FileNotFoundError(f"Không tìm thấy baseline: {file}. Chạy steps/step25_size_fixed_baseline.py trước.")
    return pd.read_csv(file, index_col="path_id", encoding="utf-8-sig")


def size_statistics(signals: pd.DataFrame) -> Dict[str, float]:
    """Thống kê size cuối cùng, so với tập lệnh meta đã chọn."""
    traded = signals["bet_size"].gt(0)
    return {
        "share_of_meta_trades_taken": round(float(traded.sum() / signals["raw_bet_signal"].ne(0).sum()), 4),
        "median_size": round(float(signals.loc[traded, "bet_size"].median()), 4),
        "max_size": round(float(signals["bet_size"].max()), 4),
    }


def compare_to_baseline(tables: Dict[str, pd.DataFrame]) -> Dict[str, Dict[str, float]]:
    """So từng path với baseline (khóa "fixed")."""
    base = tables["fixed"]
    return {
        m: {
            "paths_sharpe_above_baseline": int((t["sharpe"] > base["sharpe"]).sum()),
            "paths_pnl_above_baseline": int((t["net_pnl"] > base["net_pnl"]).sum()),
            "paths_with_loss": int((t["net_pnl"] < 0).sum()),
            "median_sharpe_change": round(float((t["sharpe"] - base["sharpe"]).median()), 4),
        }
        for m, t in tables.items() if m != "fixed"
    }


def print_comparison(tables: Dict[str, pd.DataFrame], size_stats: Dict[str, Dict[str, float]]) -> None:
    print("\n" + "-" * 98)
    print(f"{'Trung vị các path':<22} | {'PnL ($)':>8} | {'Sharpe':>6} | {'Max DD':>7} | "
          f"{'Turnover/năm':>12} | {'Vốn dùng TB':>11} | {'Số lệnh':>7} | {'Path lỗ':>7}")
    print("-" * 98)
    for m, t in tables.items():
        s = summarize_sizing(t)
        print(f"{METHOD_LABELS[m]:<22} | {s['net_pnl']['median']:>8,.0f} | {s['sharpe']['median']:>6.2f} | "
              f"{s['max_drawdown']['median']:>7.2%} | {s['annual_turnover']['median']:>12.2f} | "
              f"{s['avg_gross_exposure']['median']:>11.2%} | {t['n_trades'].median():>7.0f} | "
              f"{int((t['net_pnl'] < 0).sum()):>7}")
    print("-" * 98)
    for m, v in compare_to_baseline(tables).items():
        z = size_stats[m]
        print(f"{METHOD_LABELS[m]}: vào {z['share_of_meta_trades_taken']:.0%} số lệnh meta chọn, "
              f"size trung vị {z['median_size']:.2f}, lớn nhất {z['max_size']:.2f} | "
              f"Sharpe cao hơn baseline ở {v['paths_sharpe_above_baseline']}/{len(tables['fixed'])} path")
    print("PnL thô phụ thuộc vào lượng vốn dùng, nên hãy so bằng Sharpe. So khi dùng cùng lượng vốn: Bước 30.")


def run_baseline() -> pd.DataFrame:
    cfg = load_config()
    p13, vol_col = cfg["sizing"], str(cfg["triple_barrier"]["vol_col"])
    fraction = float(p13["baseline_fraction"])

    print("[1/3] Nạp tín hiệu của từng path")
    paths = load_path_signals(cfg)
    bars = dev_bars(pd.read_parquet(BASE_DIR / cfg["data"]["volatility_path"]), cfg)
    config = sizing_config(cfg, fraction)
    start, end = _session_date(bars.index[0]), _session_date(bars.index[-1])
    print(f"      -> {paths['path_id'].nunique()} paths, {len(bars)} phiên ({start} -> {end})")

    print(f"[2/3] Backtest: mỗi lệnh {fraction:.1%} vốn, tối đa "
          f"{config.max_concurrent_positions} lệnh, phí {config.one_way_cost_rate * 1e4:.0f} bps mỗi chiều")
    table, returns = backtest_sizing(fixed_size_signals(paths), bars, config, vol_col)

    print("\n" + "-" * 78)
    print(f"{'Path':>4} | {'PnL ($)':>8} | {'Sharpe':>6} | {'Max DD':>7} | {'Turnover/năm':>12} | "
          f"{'Vốn dùng TB':>11} | {'Số lệnh':>7}")
    print("-" * 78)
    for pid, r in table.iterrows():
        print(f"{pid:>4} | {r['net_pnl']:>8,.0f} | {r['sharpe']:>6.2f} | {r['max_drawdown']:>7.2%} | "
              f"{r['annual_turnover']:>12.2f} | {r['avg_gross_exposure']:>11.2%} | {int(r['n_trades']):>7}")
    print("-" * 78)
    s = summarize_sizing(table)
    n, n_loss = len(table), int((table["net_pnl"] < 0).sum())
    skipped = int((table["n_signals"] - table["n_trades"]).sum())
    print(f"Trung vị: PnL ${s['net_pnl']['median']:,.0f} | Sharpe {s['sharpe']['median']:.2f} | "
          f"Max DD {s['max_drawdown']['median']:.2%} | turnover {s['annual_turnover']['median']:.2f} lần/năm")
    print(f"PnL phân vị 5-95%: ${s['net_pnl']['p05']:,.0f} đến ${s['net_pnl']['p95']:,.0f} | "
          f"path lỗ: {n_loss}/{n}")
    print(f"Số lệnh mở cuối phiên: trung bình {table['avg_active_bets'].mean():.2f}, "
          f"nhiều nhất {int(table['max_active_bets'].max())} (giới hạn {config.max_concurrent_positions}) | "
          f"tín hiệu không vào lệnh: {skipped}")

    print("\n[3/3] Lưu bảng, lợi suất ngày và báo cáo")
    table_file, returns_file, report_file = (
        BASE_DIR / p13[f"baseline_{k}_path"] for k in ("table", "returns", "report")
    )
    table_file.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_file, encoding="utf-8-sig")  # utf-8-sig để Excel mở đúng
    returns.to_parquet(returns_file)
    report = {
        "method": "fixed",
        "position_fraction": fraction,
        "max_concurrent_positions": config.max_concurrent_positions,
        "one_way_cost_bps": round(config.one_way_cost_rate * 1e4, 4),
        "initial_capital": config.initial_capital,
        "period": {"start": start, "end": end, "trading_days": len(bars)},
        "n_paths": n,
        "summary": s,
        "paths_with_loss": n_loss,
        "max_active_bets": int(table["max_active_bets"].max()),
        "signals_not_traded": skipped,
        "notes": [
            "Mỗi lệnh dùng 1 tỷ lệ cố định của vốn hiện có tại lúc vào lệnh, không phải của vốn ban đầu.",
            "Các path dùng chung dữ liệu nên không phải quan sát độc lập.",
            "Số lệnh đồng thời đếm lúc đóng cửa mỗi phiên.",
        ],
    }
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for f in (table_file, returns_file, report_file):
        print(f"      -> {f}")
    return table
