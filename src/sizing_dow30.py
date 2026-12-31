"""Bước 31 (13.7): lặp lại 7 cách đặt size trên 30 mã Dow Jones, 5 paths mỗi mã.

Dùng tín hiệu đã lưu của Bước 23, cùng tham số và cùng kiểm soát rủi ro với AAPL, không tune cho mã nào.
Backtest bắt đầu từ sự kiện đầu tiên của từng mã, giống Bước 23.

Baseline 1% lỗ ở nhiều mã nên không tính được mức tăng theo %. Thước đo chính là chênh lệch Sharpe so với
baseline trên cùng path. Khoảng tin cậy lấy từ bootstrap theo khối ngày, mọi mã dùng chung các ngày được bốc
vì các cổ phiếu biến động cùng nhau. File này không chạy trực tiếp, hãy chạy steps/step31_size_dow30_tickers.py.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src import plotting as pl
from src.cpcv_backtest import _session_date
from src.cpcv_runner import BASE_DIR, load_config, resolve_jobs
from src.dow30 import ticker_path
from src.sizing_backtest import METHOD_LABELS, backtest_sizing
from src.sizing_compare import block_bootstrap_counts, sharpe_from_counts
from src.sizing_methods import all_methods, build_method
from src.sizing_risk import scenario_config
from src.ticker_cpcv import MODE, backtest_window, split_dir, ticker_config
from src.ticker_pipeline import DEV_FILE, VOL_FILE

REFERENCE = "AAPL"


def find_split_dir(cfg: Dict[str, Any], ticker: str) -> Path:
    """Thư mục kết quả CPCV của một mã.

    File đặc trưng không nằm trong bản zip vì quá nặng. Khi thiếu file đó thì không tính được mã băm, nên
    dùng thư mục duy nhất đang có.
    """
    if ticker_path(cfg, ticker, DEV_FILE).exists():
        folder = split_dir(ticker_config(cfg, ticker), ticker)
        found = [folder] if folder.exists() else []
    else:
        found = sorted(ticker_path(cfg, ticker).parent.glob(f"cpcv_{MODE}_*"))
    if len(found) != 1 or not (found[0] / "path_signals.parquet").exists():
        raise FileNotFoundError(f"{ticker}: không tìm thấy đúng một bộ path đã lưu. Vui lòng chạy steps/step23_run_dow30_cpcv.py.")
    return found[0]


def load_ticker_paths(cfg: Dict[str, Any], ticker: str) -> pd.DataFrame:
    """Tín hiệu từng path, kèm tỷ lệ thắng trên train của từng lần chia."""
    folder = find_split_dir(cfg, ticker)
    paths = pd.read_parquet(folder / "path_signals.parquet")
    rates = {
        int(s): float(json.loads((folder / f"split_{s:04d}.json").read_text(encoding="utf-8"))["meta_train_win_rate"])
        for s in paths["split_id"].unique()
    }
    return paths.assign(meta_train_win_rate=paths["split_id"].map(rates))


def run_ticker(ticker: str) -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]:
    """Tiến trình con: mọi cách đặt size trên các path của một mã."""
    cfg = load_config()
    paths = load_ticker_paths(cfg, ticker)
    bars = backtest_window(pd.read_parquet(ticker_path(cfg, ticker, VOL_FILE)), paths.index.min(), cfg)
    vol_col, out = str(cfg["triple_barrier"]["vol_col"]), {}
    for m in all_methods(cfg):
        signals, config, resize = build_method(paths, m, cfg)
        table, returns = backtest_sizing(
            signals, bars, scenario_config(config, "actual_on", cfg), vol_col, make_resize=resize
        )
        out[m] = table, returns.rename(columns=lambda c: f"{ticker}|{c}")
    return out


def ticker_medians(table: pd.DataFrame) -> pd.DataFrame:
    """Trung vị các path của từng (method, ticker), kèm chênh lệch Sharpe theo cặp path với baseline."""
    base = table.xs("fixed", level="method")["sharpe"]
    diff = table["sharpe"] - base.reindex(table.index.droplevel("method")).to_numpy()
    keep = ["net_pnl", "sharpe", "max_drawdown", "annual_turnover", "avg_gross_exposure", "n_trades"]
    grouped = table.assign(sharpe_change=diff)[[*keep, "sharpe_change"]].groupby(
        level=["method", "ticker"], sort=False)
    return grouped.median()


def median_over_tickers(values: np.ndarray, tickers: np.ndarray) -> np.ndarray:
    """Trung vị theo path trong mỗi mã, rồi trung vị giữa các mã. values: (lượt bốc, path)."""
    per_ticker = [np.median(values[:, tickers == t], axis=1) for t in pd.unique(tickers)]
    return np.median(np.stack(per_ticker, axis=1), axis=1)


def sharpe_change_ci(returns: Dict[str, pd.DataFrame], cfg: Dict[str, Any]) -> Dict[str, Tuple[float, float]]:
    """Khoảng tin cậy 95% của chênh lệch Sharpe trung vị giữa các mã."""
    c, ann = cfg["sizing"]["compare"], float(cfg["backtest"]["annualization_factor"])
    active = returns["fixed"].notna().to_numpy(dtype=np.float64)
    tickers = np.array([col.split("|")[0] for col in returns["fixed"].columns])
    counts = block_bootstrap_counts(
        len(active), int(c["bootstrap_block"]), int(c["n_bootstrap"]), int(c["random_state"])
    )
    boot = {m: sharpe_from_counts(counts, r.fillna(0.0).to_numpy(), ann, active) for m, r in returns.items()}
    out = {}
    for m in returns:
        if m != "fixed":
            low, high = np.quantile(median_over_tickers(boot[m] - boot["fixed"], tickers), [0.025, 0.975])
            out[m] = float(low), float(high)
    return out


def plot_dow30(med: pd.DataFrame, methods: List[str], out_dir: Optional[Path] = None) -> List[Path]:
    pl.apply_style()
    pl.plt.rcParams["axes.axisbelow"] = True
    out_dir = out_dir or pl.figure_dir(BASE_DIR, 31)
    fig, ax = pl.plt.subplots(figsize=(7.8, 4.4))
    y = np.arange(len(methods))[::-1]
    for m, yy in zip(methods, y):
        d = med.loc[m, "sharpe_change"]
        jitter = pd.Series(np.linspace(-0.16, 0.16, len(d))[np.random.default_rng(0).permutation(len(d))], d.index)
        rest = d.drop(REFERENCE, errors="ignore")
        ax.scatter(rest, yy + jitter[rest.index], s=18, color=pl.BLUE, alpha=0.5, linewidth=0,
                   label="Một mã (trung vị 5 path)" if yy == y[0] else None)
        if REFERENCE in d.index:
            ax.scatter(d[REFERENCE], yy, s=42, color=pl.ORANGE, marker="D", edgecolor="white", linewidth=1.0,
                       zorder=5, label=REFERENCE if yy == y[0] else None)
        ax.vlines(d.median(), yy - 0.32, yy + 0.32, color=pl.TEXT, linewidth=2.0, zorder=4,
                  label="Trung vị các mã" if yy == y[0] else None)
        ax.text(1.01, yy, f"{int((d > 0).sum())}/{len(d)}", transform=ax.get_yaxis_transform(), va="center",
                fontsize=8.5, color=pl.TEXT)
    ax.text(1.01, len(methods) - 0.42, "Mã hơn", transform=ax.get_yaxis_transform(), va="bottom", fontsize=8,
            color=pl.TEXT_2)
    ax.axvline(0, color=pl.TEXT_2, linewidth=1.0)
    ax.set_yticks(y, [METHOD_LABELS[m] for m in methods])
    ax.tick_params(axis="y", length=0, labelcolor=pl.TEXT)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(methods) - 0.4)
    ax.set_title("Chênh lệch Sharpe so với baseline 1% trên 30 mã Dow Jones", loc="left", pad=16)
    ax.set_xlabel("Sharpe của cách đặt size trừ Sharpe baseline")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
    return [pl.save_fig(fig, out_dir, "01_chenh_lech_sharpe_30_ma")]


def run_dow30_sizing() -> pd.DataFrame:
    cfg = load_config()
    p13, methods, tickers = cfg["sizing"], all_methods(cfg), list(cfg["dow30"]["tickers"])
    jobs = min(resolve_jobs(cfg), len(tickers))
    print(f"[1/3] Backtest {len(methods)} cách đặt size trên {len(tickers)} mã, {jobs} tiến trình", flush=True)
    results = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, (t, r) in enumerate(zip(tickers, pool.map(run_ticker, tickers)), 1):
            results[t] = r
            if i % 5 == 0 or i == len(tickers):
                print(f"      {i}/{len(tickers)} mã", flush=True)
    table = pd.concat({(m, t): results[t][m][0] for m in methods for t in tickers}, names=["method", "ticker"])
    # Mã nào bắt đầu muộn hơn thì các ngày trước đó để trống
    returns = {m: pd.concat([results[t][m][1] for t in tickers], axis=1).sort_index() for m in methods}

    print("[2/3] So với baseline 1% trên từng mã")
    med, ci = ticker_medians(table), sharpe_change_ci(returns, cfg)
    base_positive = int((med.loc["fixed", "sharpe"] > 0).sum())
    summary: Dict[str, Any] = {}
    for m in methods:
        d, t = med.loc[m], table.loc[m]
        summary[m] = {
            "median_sharpe": round(float(d["sharpe"].median()), 4),
            "median_net_pnl": round(float(d["net_pnl"].median()), 2),
            "tickers_sharpe_positive": int((d["sharpe"] > 0).sum()),
            "worst_max_drawdown": round(float(t["max_drawdown"].max()), 6),
            "max_active_bets": int(t["max_active_bets"].max()),
            "paths_without_trades": int(t["n_trades"].eq(0).sum()),
        }
        if m != "fixed":
            summary[m].update(
                median_sharpe_change=round(float(d["sharpe_change"].median()), 4),
                sharpe_change_ci=[round(v, 4) for v in ci[m]],
                tickers_above_baseline=int((d["sharpe_change"] > 0).sum()),
                reference_sharpe_change=round(float(d.loc[REFERENCE, "sharpe_change"]), 4),
            )
    print("\n" + "-" * 104)
    print(f"{'Trung vị 30 mã':<22} | {'PnL ($)':>8} | {'Sharpe':>6} | {'Mã Sharpe > 0':>13} | "
          f"{'Chênh Sharpe [95%]':^23} | {'Mã hơn baseline':>15}")
    print("-" * 104)
    for m in methods:
        s = summary[m]
        change = "" if m == "fixed" else (f"{s['median_sharpe_change']:+.2f} [{s['sharpe_change_ci'][0]:+.2f}, "
                                          f"{s['sharpe_change_ci'][1]:+.2f}]")
        above = "" if m == "fixed" else f"{s['tickers_above_baseline']}/{len(tickers)}"
        print(f"{METHOD_LABELS[m]:<22} | {s['median_net_pnl']:>8,.0f} | {s['median_sharpe']:>6.2f} | "
              f"{s['tickers_sharpe_positive']:>10}/{len(tickers)} | {change:^23} | {above:>15}")
    print("-" * 104)
    print(f"Baseline 1% có Sharpe trung vị dương ở {base_positive}/{len(tickers)} mã. "
          f"Drawdown tệ nhất của mọi path: {table['max_drawdown'].max():.1%}. "
          f"Số lệnh mở nhiều nhất: {int(table['max_active_bets'].max())}")

    print("\n[3/3] Vẽ biểu đồ, lưu bảng và báo cáo")
    files = plot_dow30(med, [m for m in methods if m != "fixed"])
    table_file, ticker_file, report_file = (
        BASE_DIR / p13[k] for k in ("dow30_table_path", "dow30_ticker_table_path", "dow30_report_path")
    )
    table_file.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_file, encoding="utf-8-sig")  # utf-8-sig để Excel mở đúng
    med.round(6).to_csv(ticker_file, encoding="utf-8-sig")
    for m in methods:
        returns[m].to_parquet(BASE_DIR / p13["dow30_returns_path"].format(method=m))
    index = returns["fixed"].index
    report = {
        "n_tickers": len(tickers),
        "n_paths": int(len(table.loc["fixed"])),
        "period": {"start": _session_date(index[0]), "end": _session_date(index[-1])},
        "baseline_tickers_sharpe_positive": base_positive,
        "reference_ticker": REFERENCE,
        "bootstrap": {k: cfg["sizing"]["compare"][k] for k in ("n_bootstrap", "bootstrap_block", "random_state")},
        "methods": summary,
        "notes": [
            "Mọi tham số lấy từ AAPL và chốt trước, không tune cho mã nào.",
            "Không tính mức tăng PnL theo % vì baseline lỗ ở nhiều mã.",
            "Giao dịch ít hơn cũng làm lỗ ít hơn, nên PnL thô cao hơn baseline chưa chắc là đặt size tốt hơn.",
            "Khoảng tin cậy chưa hiệu chỉnh cho việc so 6 cách cùng lúc.",
            "Rổ 30 mã là thành phần hiện tại nên có survivorship bias.",
            "Chỉ dùng giai đoạn trước 2023, dữ liệu 2023-2025 vẫn khóa.",
        ],
    }
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for f in (table_file, ticker_file, report_file, *files):
        print(f"      -> {f}")
    print(f"      -> {BASE_DIR / p13['dow30_returns_path'].format(method='*')} ({len(methods)} file)")
    return table
