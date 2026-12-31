from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import yaml

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.backtest import (
    BacktestConfig,
    compute_buy_and_hold_series,
    evaluate_backtest_performance,
    run_event_driven_backtest,
)


def _print_summary_report(title: str, report: Dict[str, Any]) -> None:
    sp = report["strategy_performance"]
    tc = report["turnover_and_costs"]
    th = report["trade_and_hhi_statistics"]
    bh = report["buy_and_hold_benchmark"]
    rel = report["relative_vs_buy_and_hold"]

    print(f"\n{'=' * 78}")
    print(f"{title} ({report['period']['start'][:10]} -> {report['period']['end'][:10]})")
    print(f"{'=' * 78}")
    print(f"{'Chỉ số (Metric)':<34} | {'Strategy (Meta)':>18} | {'Buy & Hold AAPL':>18}")
    print(f"{'-' * 78}")
    print(f"{'Final Equity ($)':<34} | {sp['final_equity']:>18,.2f} | {bh['final_equity']:>18,.2f}")
    print(f"{'Total Return':<34} | {sp['total_return']:>17.2%} | {bh['total_return']:>17.2%}")
    print(f"{'CAGR (Lợi suất năm hóa)':<34} | {sp['cagr']:>17.2%} | {bh['cagr']:>17.2%}")
    print(f"{'Annualized Volatility':<34} | {sp['annualized_volatility']:>17.2%} | {bh['annualized_volatility']:>17.2%}")
    print(f"{'Annualized Sharpe Ratio':<34} | {sp['annualized_sharpe']:>18.4f} | {bh['annualized_sharpe']:>18.4f}")
    print(f"{'Probabilistic Sharpe (PSR)':<34} | {sp['psr']:>18.4f} | {bh['psr']:>18.4f}")
    print(f"{'Deflated Sharpe (DSR)':<34} | {sp['dsr']:>18.4f} | {'N/A':>18}")
    print(f"{'Max Drawdown':<34} | {sp['max_drawdown']:>17.2%} | {bh['max_drawdown']:>17.2%}")
    print(f"{'95th-Percentile Drawdown':<34} | {sp['dd_95_percentile']:>17.2%} | {'-':>18}")
    print(f"{'95th-Percentile TuW (Years)':<34} | {sp['tuw_95_percentile_years']:>18.3f} | {'-':>18}")
    print(f"{'-' * 78}")
    print(
        f"Trades: {th['n_trades']} | Hit Rate: {th['hit_rate']:.2%} | "
        f"Profit Factor: {th['profit_factor']} | Avg Hold: {th['avg_holding_bars']} bars"
    )
    print(
        f"Annualized Turnover: {tc['annualized_turnover']:.2f}x | "
        f"Total Costs: ${tc['total_transaction_costs']:,.2f} | "
        f"Max Gross Exposure: {sp['max_gross_exposure']:.2f}x"
    )
    print(
        f"HHI (Trade Win h+ / Loss h- / Timing h[t]): "
        f"{th['hhi_positive_trade_returns']} / {th['hhi_negative_trade_returns']} / {th['hhi_monthly_bet_timing']}"
    )
    print(
        f"Relative vs B&H -> Excess CAGR: {rel['excess_cagr']:+.2%} | "
        f"Beta: {rel['beta_to_aapl']:.3f} | Alpha: {rel['annualized_alpha']:+.2%} | "
        f"Info Ratio: {rel['information_ratio']:.3f}"
    )


def run_step_11() -> None:
    print("=" * 78)
    print("BƯỚC 11: EVENT-DRIVEN BACKTEST, CHI PHÍ GIAO DỊCH & THỐNG KÊ AFML CH. 14")
    print("=" * 78)

    config_path = BASE_DIR / "configs" / "config.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}

    data_cfg = cfg.get("data", {})
    tb_cfg = cfg.get("triple_barrier", {})
    cv_cfg = cfg.get("cv", {})
    prim_cfg = cfg.get("primary_model", {})
    meta_cfg = cfg.get("meta_model", {})
    bt_cfg = cfg.get("backtest", {})

    vol_file = BASE_DIR / data_cfg.get("volatility_path", "data/processed/AAPL_ohlcv_volatility.parquet")
    meta_oos_file = BASE_DIR / data_cfg.get("meta_oos_signals_path", "data/processed/AAPL_meta_oos_signals.parquet")
    meta_oof_file = BASE_DIR / data_cfg.get("meta_oof_path", "data/processed/AAPL_meta_oof.parquet")

    oos_daily_out = BASE_DIR / data_cfg.get("backtest_oos_daily_path", "data/processed/AAPL_backtest_oos_daily.parquet")
    oos_trades_out = BASE_DIR / data_cfg.get("backtest_oos_trades_path", "data/processed/AAPL_backtest_oos_trades.parquet")
    report_out = BASE_DIR / data_cfg.get("backtest_report_path", "data/processed/AAPL_backtest_report.json")

    for req_file, hint in [
        (vol_file, "step02_compute_volatility.py"),
        (meta_oos_file, "step10_meta_labeling_bet_sizing.py"),
    ]:
        if not req_file.exists():
            raise FileNotFoundError(
                f"Không tìm thấy tệp dữ liệu bắt buộc: {req_file}. Vui lòng chạy {hint} trước."
            )

    print("[1/5] Nạp dữ liệu giá OHLCV và tín hiệu giao dịch từ Bước 10")
    df_bars = pd.read_parquet(vol_file).sort_index()
    df_oos_sigs = pd.read_parquet(meta_oos_file).sort_index()

    # Đếm chính xác tổng số trial đã thử trong quá trình nghiên cứu (Step 8 + Step 10) để tính DSR
    # Đếm đúng số cấu hình thực sự được thử (AFML 14.7.3 / Bailey & López de Prado 2014):
    # - RF Bước 8: random search bị chặn bởi min(n_iter, 12) và số tổ hợp của lưới
    # - XGB Bước 8, Meta-XGB Bước 10: min(n_iter, số tổ hợp lưới)
    # - Lưới ngưỡng Meta (mỗi ngưỡng là một chiến lược ứng viên)
    # - extra_trials_count: các phiên bản pipeline đã chạy & xem trên OOS trước đó
    def _grid_size(grids: list) -> int:
        size = 1
        for g in grids:
            size *= max(1, len(g) if isinstance(g, list) else 1)
        return size

    n_iter_prim = int(prim_cfg.get("n_iter_search", 25))
    rf_c = prim_cfg.get("rf", {})
    xgb_c = prim_cfg.get("xgb", {})
    meta_xgb_c = meta_cfg.get("xgb", {})
    family = str(prim_cfg.get("model_family", "ensemble")).lower()
    n_rf_trials = (
        min(n_iter_prim, 12, _grid_size([rf_c.get("max_features_grid", ["sqrt", 1]),
                                        rf_c.get("min_weight_fraction_leaf_grid", [0.03, 0.05, 0.07])]))
        if family in ("rf", "ensemble") else 0
    )
    n_xgb_trials = (
        min(n_iter_prim, _grid_size([xgb_c.get(k, [0]) for k in (
            "max_depth_grid", "learning_rate_grid", "subsample_grid",
            "colsample_bytree_grid", "reg_lambda_grid")]))
        if family in ("xgb", "ensemble") else 0
    )
    n_primary_trials = n_rf_trials + n_xgb_trials
    n_meta_trials = min(
        int(meta_cfg.get("n_iter_search", 20)),
        _grid_size([meta_xgb_c.get(k, [0]) for k in (
            "max_depth_grid", "learning_rate_grid", "subsample_grid",
            "colsample_bytree_grid", "reg_lambda_grid")]),
    )
    n_threshold_trials = int(meta_cfg.get("threshold_grid_size", 91))
    extra_trials = int(bt_cfg.get("extra_trials_count", 0))
    total_trials_counted = max(
        1, n_primary_trials + n_meta_trials + n_threshold_trials + extra_trials
    )
    print(
        f"      -> DSR trials: RF {n_rf_trials} + XGB {n_xgb_trials} + Meta {n_meta_trials} "
        f"+ ngưỡng {n_threshold_trials} + phiên bản trước {extra_trials} = {total_trials_counted}"
    )

    bt_config = BacktestConfig(
        initial_capital=float(bt_cfg.get("initial_capital", 100_000.0)),
        commission_bps=float(bt_cfg.get("commission_bps", 2.0)),
        slippage_bps=float(bt_cfg.get("slippage_bps", 3.0)),
        max_concurrent_positions=int(bt_cfg.get("max_concurrent_positions", 3)),
        max_leverage=float(bt_cfg.get("max_leverage", 1.0)),
        pt_mult=float(tb_cfg.get("pt_mult", 2.0)),
        sl_mult=float(tb_cfg.get("sl_mult", 1.0)),
        vertical_days=int(tb_cfg.get("vertical_days", 20)),
        use_bet_size=bool(bt_cfg.get("use_bet_size", True)),
        annualization_factor=int(bt_cfg.get("annualization_factor", 252)),
        benchmark_sr=float(bt_cfg.get("benchmark_sr", 0.0)),
        n_trials=total_trials_counted,
    )
    print(
        f"      -> Chi phí 1 chiều: {bt_config.commission_bps + bt_config.slippage_bps:.1f} bps | "
        f"Max vị thế đồng thời: {bt_config.max_concurrent_positions} | "
        f"Đòn bẩy tối đa: {bt_config.max_leverage:.1f}x | "
        f"Trials DSR: {bt_config.n_trials}"
    )

    print("[2/5] Chạy Event-Driven Backtest trên Locked Out-of-Sample (2023–2025)")
    oos_start = pd.Timestamp(cv_cfg.get("oos_start_date", "2023-01-01"))
    if df_bars.index.tz is not None and oos_start.tz is None:
        oos_start = oos_start.tz_localize(df_bars.index.tz)

    bars_oos = df_bars[df_bars.index >= oos_start].copy()
    assert len(bars_oos) > 0, "Không có dữ liệu thanh giá trong giai đoạn OOS!"

    oos_daily_df, oos_trades_df = run_event_driven_backtest(
        bars_df=bars_oos,
        signals_df=df_oos_sigs,
        config=bt_config,
        vol_col=str(tb_cfg.get("vol_col", "vol_yang_zhang")),
    )
    oos_bh_df = compute_buy_and_hold_series(bars_oos, config=bt_config)
    oos_daily_df = pd.concat([oos_daily_df, oos_bh_df], axis=1)

    oos_report = evaluate_backtest_performance(
        daily_df=oos_daily_df,
        trades_df=oos_trades_df,
        bh_df=oos_bh_df,
        config=bt_config,
    )
    _print_summary_report("KẾT QUẢ BACKTEST LOCKED OUT-OF-SAMPLE (2023–2025)", oos_report)

    print("\n[3/5] Chạy đối chiếu Primary-Only (không lọc Meta) trên giai đoạn OOS")
    prim_only_sigs = pd.DataFrame(
        {
            "bet_signal": df_oos_sigs["primary_side"].astype(float),
            "bet_size": 1.0,
            "meta_prob": 1.0,
        },
        index=df_oos_sigs.index,
    )
    prim_daily_df, prim_trades_df = run_event_driven_backtest(
        bars_df=bars_oos,
        signals_df=prim_only_sigs,
        config=bt_config,
        vol_col=str(tb_cfg.get("vol_col", "vol_yang_zhang")),
    )
    prim_oos_report = evaluate_backtest_performance(
        daily_df=prim_daily_df,
        trades_df=prim_trades_df,
        bh_df=oos_bh_df,
        config=bt_config,
    )
    print(
        f"      -> [Primary-Only OOS] Sharpe={prim_oos_report['strategy_performance']['annualized_sharpe']} | "
        f"MaxDD={prim_oos_report['strategy_performance']['max_drawdown']:.2%} | "
        f"Trades={prim_oos_report['trade_and_hhi_statistics']['n_trades']} | "
        f"Costs=${prim_oos_report['turnover_and_costs']['total_transaction_costs']:,.2f}"
    )

    dev_oof_report = None
    if meta_oof_file.exists():
        print("[4/5] Chạy đối chiếu trên Development OOF (2012–2022)")
        df_oof_sigs = pd.read_parquet(meta_oof_file).sort_index()
        bars_dev = df_bars[df_bars.index < oos_start].copy()
        dev_daily_df, dev_trades_df = run_event_driven_backtest(
            bars_df=bars_dev,
            signals_df=df_oof_sigs,
            config=bt_config,
            vol_col=str(tb_cfg.get("vol_col", "vol_yang_zhang")),
        )
        dev_bh_df = compute_buy_and_hold_series(bars_dev, config=bt_config)
        dev_oof_report = evaluate_backtest_performance(
            daily_df=dev_daily_df,
            trades_df=dev_trades_df,
            bh_df=dev_bh_df,
            config=bt_config,
        )
        _print_summary_report("KẾT QUẢ ĐỐI CHIẾU DEVELOPMENT OOF (2012–2022)", dev_oof_report)

    print("\n[5/5] Lưu trữ chuỗi Equity hàng ngày, Nhật ký lệnh và Báo cáo JSON")
    oos_daily_out.parent.mkdir(parents=True, exist_ok=True)
    oos_daily_df.to_parquet(oos_daily_out, engine="pyarrow", compression="snappy")
    oos_trades_df.to_parquet(oos_trades_out, engine="pyarrow", compression="snappy")

    full_report = {
        "backtest_config": {
            "initial_capital": bt_config.initial_capital,
            "commission_bps": bt_config.commission_bps,
            "slippage_bps": bt_config.slippage_bps,
            "max_concurrent_positions": bt_config.max_concurrent_positions,
            "max_leverage": bt_config.max_leverage,
            "pt_mult": bt_config.pt_mult,
            "sl_mult": bt_config.sl_mult,
            "vertical_days": bt_config.vertical_days,
            "n_trials_counted": bt_config.n_trials,
        },
        "locked_oos_meta_strategy": oos_report,
        "locked_oos_primary_only": prim_oos_report,
        "development_oof_meta_strategy": dev_oof_report,
    }
    with open(report_out, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)

    print(f"      -> Đã lưu OOS Daily Equity  : {oos_daily_out}")
    print(f"      -> Đã lưu OOS Trades Log    : {oos_trades_out}")
    print(f"      -> Đã lưu Backtest Report   : {report_out}")
    print("HOÀN TẤT BƯỚC 11.")

    # Vẽ biểu đồ vào figures/step11/
    print("[Biểu đồ] Vẽ biểu đồ kết quả Bước 11")
    plot_step_11()


def plot_step_11(base_dir: Path = BASE_DIR) -> list:
    """
    Vẽ biểu đồ (Bước 11: backtest trên giai đoạn kiểm thử khóa).

    Đọc AAPL_backtest_oos_daily.parquet + AAPL_backtest_oos_trades.parquet, lưu vào figures/step11/:
      - 01_duong_von.png        : đường vốn chiến lược (primary + meta) và mua và giữ AAPL.
      - 02_drawdown.png         : drawdown của chiến lược và của mua và giữ.
      - 03_loi_nhuan_theo_nam.png : lợi nhuận kép từng năm của hai chiến lược.
      - 04_loi_suat_lenh_theo_chieu.png : phân phối lợi suất ròng mỗi lệnh, tách mua / bán.
    """
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from src import plotting as pl

    pl.apply_style()
    paths = pl.data_paths(base_dir)
    out_dir = pl.figure_dir(base_dir, 11)
    daily = pl.read_parquet_utc(paths["backtest_oos_daily_path"])
    trades = pd.read_parquet(paths["backtest_oos_trades_path"])
    saved = []

    # (1) Đường vốn (nghìn USD)
    fig, ax = plt.subplots(figsize=(7, 2.7))
    ax.plot(daily.index, daily["equity"] / 1000, color=pl.BLUE, lw=1.5, label="Primary + meta")
    ax.plot(daily.index, daily["bh_equity"] / 1000, color=pl.GREY, lw=1.2, label="Mua và giữ AAPL")
    ax.set_ylabel("Nghìn USD")
    ax.legend(loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    saved.append(pl.save_fig(fig, out_dir, "01_duong_von"))

    # (2) Drawdown = 1 - vốn / đỉnh vốn trước đó
    dd = 1 - daily["equity"] / daily["equity"].cummax()
    dd_bh = 1 - daily["bh_equity"] / daily["bh_equity"].cummax()
    fig, ax = plt.subplots(figsize=(7, 2.3))
    ax.fill_between(daily.index, -dd * 100, 0, color=pl.BLUE, alpha=0.5, lw=0,
                    label=f"Chiến lược (MDD {pl.vn_number(dd.max() * 100, 1)}%)")
    ax.plot(daily.index, -dd_bh * 100, color=pl.GREY, lw=1,
            label=f"Mua và giữ (MDD {pl.vn_number(dd_bh.max() * 100, 1)}%)")
    ax.set_ylabel("Drawdown (%)")
    ax.legend(loc="lower left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    saved.append(pl.save_fig(fig, out_dir, "02_drawdown"))

    # (3) Lợi nhuận kép từng năm: tích (1 + lợi suất ngày) - 1
    yearly = daily.groupby(daily.index.year).agg(
        strat=("strategy_ret", lambda r: ((1 + r).prod() - 1) * 100),
        bh=("bh_ret", lambda r: ((1 + r).prod() - 1) * 100),
    )
    x = np.arange(len(yearly))
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    ax.bar(x - 0.18, yearly["strat"], 0.34, color=pl.BLUE, label="Primary + meta")
    ax.bar(x + 0.18, yearly["bh"], 0.34, color=pl.GREY, label="Mua và giữ")
    for i, (a, b) in enumerate(zip(yearly["strat"], yearly["bh"])):
        ax.text(i - 0.18, a + (1 if a >= 0 else -4), f"{a:+.1f}".replace(".", ","), ha="center", fontsize=7)
        ax.text(i + 0.18, b + (1 if b >= 0 else -4), f"{b:+.1f}".replace(".", ","), ha="center", fontsize=7)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(yearly.index)
    ax.set_ylabel("Lợi nhuận năm (%)")
    ax.legend(loc="upper right")
    saved.append(pl.save_fig(fig, out_dir, "03_loi_nhuan_theo_nam"))

    # (4) Lợi suất ròng mỗi lệnh (đã trừ phí), tách theo chiều
    longs = trades.loc[trades["side"] == 1, "net_ret"] * 100
    shorts = trades.loc[trades["side"] == -1, "net_ret"] * 100
    edge = float(np.ceil(trades["net_ret"].abs().max() * 100))
    bins = np.arange(-edge, edge + 0.25, 0.5)  # ô rộng 0,5 điểm phần trăm
    fig, ax = plt.subplots(figsize=(7, 2.4))
    ax.hist(longs, bins=bins, color=pl.BLUE, histtype="step", lw=1.8,
            label=f"Lệnh mua ({len(longs)}, thắng {pl.vn_number((longs > 0).mean() * 100, 1)}%)")
    ax.hist(shorts, bins=bins, color=pl.ORANGE, histtype="step", lw=1.8,
            label=f"Lệnh bán ({len(shorts)}, thắng {pl.vn_number((shorts > 0).mean() * 100, 1)}%)")
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_xlabel("Lợi suất ròng mỗi lệnh (%)")
    ax.set_ylabel("Số lệnh")
    ax.legend(loc="upper right")
    saved.append(pl.save_fig(fig, out_dir, "04_loi_suat_lenh_theo_chieu"))

    print(f"    -> Đã lưu {len(saved)} biểu đồ vào {out_dir}")
    return saved


if __name__ == "__main__":
    # python step11_backtest_oos.py              -> chạy Bước 11 rồi vẽ biểu đồ
    # python step11_backtest_oos.py --plots-only -> chỉ vẽ lại biểu đồ từ file đầu ra đã có
    if "--plots-only" in sys.argv:
        plot_step_11()
    else:
        run_step_11()
