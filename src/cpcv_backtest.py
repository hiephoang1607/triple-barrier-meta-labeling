"""Bước 16: backtest từng path CPCV và lập bảng kết quả, mỗi dòng một path.

Dùng đúng bộ mô phỏng, chi phí và giai đoạn dev của Bước 11, nên Sharpe của các path so sánh
trực tiếp được với Sharpe của TBL. File này không chạy trực tiếp, hãy chạy steps/step16_backtest_cpcv_paths.py.
"""

from __future__ import annotations

import json
from typing import Any, Dict

import pandas as pd

from src.backtest import (
    BacktestConfig,
    compute_buy_and_hold_series,
    evaluate_backtest_performance,
    run_event_driven_backtest,
)
from src.cpcv_runner import BASE_DIR, load_config, run_fingerprint

SUMMARY_COLS = ("sharpe", "information_ratio", "max_drawdown", "net_pnl", "total_return")


def build_backtest_config(cfg: Dict[str, Any]) -> BacktestConfig:
    """Cùng tham số với Bước 11 (phí, trượt giá, số vị thế, rào giá)."""
    bt, tb = cfg["backtest"], cfg["triple_barrier"]
    return BacktestConfig(
        initial_capital=float(bt["initial_capital"]),
        commission_bps=float(bt["commission_bps"]),
        slippage_bps=float(bt["slippage_bps"]),
        max_concurrent_positions=int(bt["max_concurrent_positions"]),
        max_leverage=float(bt["max_leverage"]),
        pt_mult=float(tb["pt_mult"]),
        sl_mult=float(tb["sl_mult"]),
        vertical_days=int(tb["vertical_days"]),
        use_bet_size=bool(bt["use_bet_size"]),
        annualization_factor=int(bt["annualization_factor"]),
        benchmark_sr=float(bt["benchmark_sr"]),
    )


def dev_bars(bars: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Chỉ giữ giá trước mốc OOS, như phần dev của Bước 11."""
    cutoff = pd.Timestamp(cfg["cv"]["oos_start_date"])
    if bars.index.tz is not None and cutoff.tz is None:
        cutoff = cutoff.tz_localize(bars.index.tz)
    bars = bars.sort_index()
    return bars[bars.index < cutoff]


def _session_date(ts: pd.Timestamp) -> str:
    """Ngày phiên. Dữ liệu TBL lưu 00:00 UTC, xem theo giờ New York sẽ lùi về ngày hôm trước."""
    return str((ts.tz_convert("UTC") if ts.tz is not None else ts).date())


def backtest_signals(
    signals: pd.DataFrame, bars: pd.DataFrame, bh: pd.DataFrame, config: BacktestConfig, vol_col: str
) -> Dict[str, Any]:
    """Backtest một chuỗi tín hiệu và rút các chỉ số chính thành một dòng."""
    daily, trades = run_event_driven_backtest(bars, signals, config, vol_col=vol_col)
    rep = evaluate_backtest_performance(daily, trades, bh, config)
    perf, cost = rep["strategy_performance"], rep["turnover_and_costs"]
    trade, rel = rep["trade_and_hhi_statistics"], rep["relative_vs_buy_and_hold"]
    return {
        "sharpe": perf["annualized_sharpe"],
        "information_ratio": rel["information_ratio"],
        "max_drawdown": perf["max_drawdown"],
        "net_pnl": perf["net_dollar_pnl"],
        "total_return": perf["total_return"],
        "cagr": perf["cagr"],
        "volatility": perf["annualized_volatility"],
        "psr": perf["psr"],
        "n_signals": int(signals["bet_signal"].ne(0).sum()),
        "n_trades": trade["n_trades"],
        "hit_rate": trade["hit_rate"],
        "profit_factor": trade["profit_factor"],
        "annual_turnover": cost["annualized_turnover"],
        "total_costs": cost["total_transaction_costs"],
    }


def backtest_paths(paths: pd.DataFrame, bars: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Bảng kết quả, index là path_id. `bars` phải là giá của giai đoạn dev."""
    config = build_backtest_config(cfg)
    bh = compute_buy_and_hold_series(bars, config)
    vol_col = str(cfg["triple_barrier"]["vol_col"])
    rows = {
        int(pid): backtest_signals(df, bars, bh, config, vol_col)
        for pid, df in paths.groupby("path_id")
    }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("path_id")


def summarize_paths(table: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for col in SUMMARY_COLS:
        s = table[col]
        out[col] = {
            "median": round(float(s.median()), 4),
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std(ddof=1)), 4) if len(s) > 1 else None,
            "p05": round(float(s.quantile(0.05)), 4),
            "p95": round(float(s.quantile(0.95)), 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
        }
    return out


def run_path_backtests(mode: str) -> pd.DataFrame:
    cfg = load_config()
    d = cfg["data"]
    print("[1/4] Nạp tín hiệu của từng path")
    signals_file = (
        BASE_DIR / d["cpcv_dir"] / f"{mode}_{run_fingerprint(cfg, mode)}" / "path_signals.parquet"
    )
    if not signals_file.exists():
        hint = {"pilot": "steps/step14_run_cpcv_pilot.py"}.get(mode, "steps/step15_run_cpcv_36_paths.py")
        raise FileNotFoundError(
            f"Không tìm thấy tín hiệu path khớp với dữ liệu và cấu hình hiện tại: {signals_file}. "
            f"Vui lòng chạy {hint} trước."
        )
    paths = pd.read_parquet(signals_file)
    bars = dev_bars(pd.read_parquet(BASE_DIR / d["volatility_path"]), cfg)
    config = build_backtest_config(cfg)
    print(f"      -> {paths['path_id'].nunique()} paths, {len(bars)} phiên "
          f"({_session_date(bars.index[0])} -> {_session_date(bars.index[-1])}), "
          f"phí {config.commission_bps + config.slippage_bps:.0f} bps mỗi chiều")

    print("[2/4] Backtest từng path")
    table = backtest_paths(paths, bars, cfg)

    print("[3/4] Backtest mốc so sánh (TBL một path, mua và giữ)")
    bh = compute_buy_and_hold_series(bars, config)
    bh_rep = evaluate_backtest_performance(
        *run_event_driven_backtest(bars, paths.iloc[:0], config), bh, config
    )["buy_and_hold_benchmark"]
    tbl_file = BASE_DIR / d["meta_oof_path"]
    tbl = (
        backtest_signals(pd.read_parquet(tbl_file), bars, bh, config, str(cfg["triple_barrier"]["vol_col"]))
        if tbl_file.exists() else None
    )

    summary = summarize_paths(table)
    n = len(table)
    counts = {
        "sharpe_negative": int((table["sharpe"] < 0).sum()),
        "information_ratio_positive": int((table["information_ratio"] > 0).sum()),
        "net_pnl_negative": int((table["net_pnl"] < 0).sum()),
        "sharpe_at_least_tbl": int((table["sharpe"] >= tbl["sharpe"]).sum()) if tbl else None,
        "sharpe_at_least_buy_and_hold": int((table["sharpe"] >= bh_rep["annualized_sharpe"]).sum()),
    }

    print("\n" + "-" * 74)
    print(f"{'Path':>4} | {'Sharpe':>7} | {'IR':>7} | {'Max DD':>7} | {'PnL ($)':>10} | "
          f"{'Lợi suất':>8} | {'Số lệnh':>7}")
    print("-" * 74)
    for pid, r in table.iterrows():
        print(f"{pid:>4} | {r['sharpe']:>7.2f} | {r['information_ratio']:>7.2f} | "
              f"{r['max_drawdown']:>7.1%} | {r['net_pnl']:>10,.0f} | {r['total_return']:>8.1%} | "
              f"{int(r['n_trades']):>7}")
    print("-" * 74)
    s = summary["sharpe"]
    print(f"Sharpe trung vị {s['median']:.2f} | phân vị 5-95%: {s['p05']:.2f} đến {s['p95']:.2f}")
    print(f"Max drawdown trung vị {summary['max_drawdown']['median']:.1%} | "
          f"PnL trung vị ${summary['net_pnl']['median']:,.0f}")
    print(f"Path có Sharpe < 0: {counts['sharpe_negative']}/{n} | "
          f"IR > 0: {counts['information_ratio_positive']}/{n}")
    if tbl:
        print(f"TBL một path: Sharpe {tbl['sharpe']:.2f} | path đạt mức này: "
              f"{counts['sharpe_at_least_tbl']}/{n}")
    print(f"Mua và giữ AAPL: Sharpe {bh_rep['annualized_sharpe']:.2f}")

    print("\n[4/4] Lưu bảng và báo cáo")
    table_file = BASE_DIR / d["cpcv_path_table_path"]
    # utf-8-sig để Excel mở đúng
    table.to_csv(table_file, encoding="utf-8-sig")
    report = {
        "mode": mode,
        "period": {"start": _session_date(bars.index[0]), "end": _session_date(bars.index[-1]),
                   "trading_days": len(bars)},
        "one_way_cost_bps": config.commission_bps + config.slippage_bps,
        "n_paths": n,
        "summary": summary,
        "counts": counts,
        "tbl_single_path": tbl,
        "buy_and_hold": bh_rep,
        "notes": [
            "Các path dùng chung dữ liệu nên không phải quan sát độc lập.",
            "Giai đoạn backtest giống Bước 11, gồm cả phần đầu chưa có sự kiện nào.",
            "Siêu tham số đã được tune trên toàn bộ dev, nên kết quả vẫn có thể lạc quan.",
        ],
    }
    report_file = BASE_DIR / d["cpcv_path_report_path"]
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"      -> Bảng {n} dòng : {table_file}")
    print(f"      -> Báo cáo      : {report_file}")
    return table
