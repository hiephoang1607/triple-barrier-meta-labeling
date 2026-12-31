"""Bước 32 (13.8): kiểm tra cuối và tổng hợp Project 13, không mở dữ liệu 2023-2025.

- Kiểm tra: mọi kết quả đã lưu dừng trước giai đoạn khóa, và cùng một baseline ở các bước.
- Đối chiếu từng yêu cầu của đề với số liệu đã lưu.
- Size có phân biệt được lệnh thắng và lệnh thua không? Lấy các lệnh của baseline 1% (mọi lệnh cùng size), rồi
  xem size mà mỗi cách gán cho chính lệnh đó có đi cùng lợi suất của lệnh không. Ở cùng mức rủi ro, đặt size chỉ
  có thể thêm lợi nhuận khi có mối liên hệ này. Hai cách size động có cùng size lúc vào lệnh.
- Độ nhạy với bước quy xác suất: ba cách dùng tỷ lệ thắng trên train của từng lần chia. Train và test bù nhau,
  nên test có nhiều lệnh thắng thì train có ít, và size bị kéo ngược chiều với kết quả. Thử lại với một tỷ lệ
  thắng chung cho mọi lần chia để xem kết luận có đổi không.

Hai phần sau là chẩn đoán khi đã có kết quả, không thay cho kết quả chính và không dùng để chỉnh tham số. File này không chạy trực tiếp,
hãy chạy steps/step32_report_sizing.py.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src import plotting as pl
from src.backtest import run_event_driven_backtest
from src.cpcv_backtest import dev_bars
from src.cpcv_runner import BASE_DIR, load_config, resolve_jobs
from src.dow30 import ticker_path
from src.sizing_backtest import METHOD_LABELS, backtest_sizing, load_path_signals
from src.sizing_compare import block_bootstrap_counts, pnl_from_counts, sharpe_from_counts
from src.sizing_dow30 import load_ticker_paths, median_over_tickers
from src.sizing_methods import all_methods, build_method
from src.sizing_probability import attach_train_win_rate
from src.sizing_risk import scenario_config
from src.ticker_cpcv import backtest_window
from src.ticker_pipeline import VOL_FILE

TERCILES = ("small", "medium", "large")
RATE_METHODS = ("prob_breakeven", "dynamic_fixed", "dynamic_update")  # Ba cách dùng tỷ lệ thắng trên train
PORTFOLIO = "AAPL_36"  # Các path của Bước 15, để phân biệt với 5 path của AAPL trong rổ Dow 30


def entry_sizes(paths: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Size lúc vào lệnh của mỗi cách, index (path_id, t0). dynamic_update trùng dynamic_fixed nên bỏ qua."""
    out = {}
    for m in all_methods(cfg):
        if m not in ("fixed", "dynamic_update"):
            s = build_method(paths, m, cfg).signals
            out[m] = pd.Series(
                s["bet_size"].to_numpy(), index=pd.MultiIndex.from_arrays([s["path_id"], s.index], names=["path_id", "signal_time"])
            )
    return pd.DataFrame(out)


def baseline_trades(paths: pd.DataFrame, bars: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Mọi lệnh của baseline 1%, index (path_id, t0), cột net_ret là lợi suất sau phí của lệnh."""
    signals, config, _ = build_method(paths, "fixed", cfg)
    vol_col, out = str(cfg["triple_barrier"]["vol_col"]), {}
    for pid, g in signals.groupby("path_id"):
        out[pid] = run_event_driven_backtest(bars, g, config, vol_col=vol_col)[1].set_index("signal_time")
    return pd.concat(out, names=["path_id"])[["side", "net_ret"]].astype(float)


def rank_correlation(size: pd.Series, ret: pd.Series) -> float:
    """Tương quan hạng Spearman trong từng path, lấy trung vị các path. NaN nếu size không đổi."""
    values = []
    for _, idx in ret.groupby(level=0).groups.items():
        s, r = size.loc[idx], ret.loc[idx]
        if len(r) > 2 and s.nunique() > 1:
            values.append(s.rank().corr(r.rank()))
    return float(np.median(values)) if values else float("nan")


def tercile_table(size: pd.Series, ret: pd.Series) -> pd.DataFrame:
    """Tỷ lệ thắng và lợi suất trung bình theo ba nhóm size, chia theo hạng (size bằng nhau thì giữ thứ tự gốc)."""
    group = pd.qcut(size.rank(method="first"), 3, labels=list(TERCILES))
    g = ret.groupby(group.to_numpy())
    return pd.DataFrame({"win_rate": g.apply(lambda r: (r > 0).mean()), "mean_ret": g.mean()}).loc[list(TERCILES)]


def _size_outcome(paths: pd.DataFrame, bars: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    trades, sizes = baseline_trades(paths, bars, cfg), entry_sizes(paths, cfg)
    return trades.join(sizes.loc[trades.index])


def pooled_win_rate(paths: pd.DataFrame) -> pd.DataFrame:
    """Thay tỷ lệ thắng của từng lần chia bằng trung bình của mọi lần chia."""
    return paths.assign(meta_train_win_rate=paths.drop_duplicates("split_id")["meta_train_win_rate"].mean())


def train_test_correlation(paths: pd.DataFrame) -> float:
    """Tương quan giữa tỷ lệ thắng trên train và trên các lệnh test được chọn, tính theo lần chia."""
    kept = paths[paths["raw_bet_signal"].ne(0)].groupby("split_id")
    return float(kept["meta_train_win_rate"].first().corr(kept["meta_label"].mean()))


def _load_sample(name: str, cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if name == PORTFOLIO:
        paths = attach_train_win_rate(load_path_signals(cfg), cfg)
        return paths, dev_bars(pd.read_parquet(BASE_DIR / cfg["data"]["volatility_path"]), cfg)
    paths = load_ticker_paths(cfg, name)
    bars = pd.read_parquet(ticker_path(cfg, name, VOL_FILE))
    return paths, backtest_window(bars, paths.index.min(), cfg)


def _run_sample(name: str) -> Dict[str, Any]:
    """Tiến trình con: chẩn đoán trên một mã, hoặc trên 36 path của AAPL."""
    cfg = load_config()
    paths, bars = _load_sample(name, cfg)
    pooled, vol_col, returns = pooled_win_rate(paths), str(cfg["triple_barrier"]["vol_col"]), {}
    for m in RATE_METHODS:
        signals, config, resize = build_method(pooled, m, cfg)
        returns[m] = backtest_sizing(
            signals, bars, scenario_config(config, "actual_on", cfg), vol_col, make_resize=resize
        )[1].rename(columns=lambda c: c if name == PORTFOLIO else f"{name}|{c}")
    trades, sizes = baseline_trades(paths, bars, cfg), entry_sizes(pooled, cfg)
    return {
        "outcome": _size_outcome(paths, bars, cfg),
        "pooled_rank_corr": {
            m: rank_correlation(sizes[m].loc[trades.index], trades["net_ret"]) for m in RATE_METHODS[:2]
        },
        "train_test_corr": train_test_correlation(paths),
        "returns": returns,
    }


def compare_sharpe(base: pd.DataFrame, other: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Chênh lệch Sharpe theo cặp path, trung vị trong từng mã rồi giữa các mã, như Bước 30 và 31."""
    c, ann = cfg["sizing"]["compare"], float(cfg["backtest"]["annualization_factor"])
    other = other.reindex(index=base.index)[base.columns]
    active = base.notna().to_numpy(dtype=np.float64)
    groups = np.array([col.split("|")[0] if "|" in col else PORTFOLIO for col in base.columns])
    counts = np.vstack([np.ones(len(base)), block_bootstrap_counts(
        len(base), int(c["bootstrap_block"]), int(c["n_bootstrap"]), int(c["random_state"]))])
    b, o = (sharpe_from_counts(counts, r.fillna(0.0).to_numpy(), ann, active) for r in (base, other))
    diff = median_over_tickers(o - b, groups)
    unit = pd.Series((o - b)[0]).groupby(groups).median() if len(set(groups)) > 1 else pd.Series((o - b)[0])
    return {
        "median_sharpe_change": round(float(diff[0]), 4),
        "sharpe_change_ci": [round(float(v), 4) for v in np.quantile(diff[1:], [0.025, 0.975])],
        "n_above_baseline": int((unit > 0).sum()),
        "n": int(len(unit)),
    }


def equal_risk_gain(base: pd.DataFrame, other: pd.DataFrame, cfg: Dict[str, Any]) -> float:
    """Mức tăng PnL khi cùng độ biến động, cùng định nghĩa với Bước 30."""
    capital, once = float(cfg["backtest"]["initial_capital"]), np.ones((1, len(base)))
    b = pnl_from_counts(once, base.to_numpy(), capital)
    o = pnl_from_counts(once, (other * (base.std() / other.std())).to_numpy(), capital)
    return float(np.median(o - b) / np.median(b))


def summarize_outcome(data: Dict[str, pd.DataFrame], methods: List[str]) -> pd.DataFrame:
    """Mỗi dòng: một nhóm dữ liệu (AAPL_36 hoặc một mã), một cách đặt size."""
    rows = []
    for name, d in data.items():
        for m in methods:
            t = tercile_table(d[m], d["net_ret"])
            rows.append({
                "sample": name, "method": m, "n_trades": len(d),
                "rank_corr": rank_correlation(d[m], d["net_ret"]),
                **{f"win_rate_{k}": t.loc[k, "win_rate"] for k in TERCILES},
                **{f"mean_ret_{k}": t.loc[k, "mean_ret"] for k in TERCILES},
            })
    return pd.DataFrame(rows).set_index(["sample", "method"])


def _skipped_taken(d: pd.DataFrame, method: str) -> List[Optional[float]]:
    """Tỷ lệ thắng của lệnh có size 0 và lệnh có size dương."""
    groups = (d.loc[d[method].eq(0), "net_ret"], d.loc[d[method].gt(0), "net_ret"])
    return [round(float((g > 0).mean()), 4) if len(g) else None for g in groups]


def load_reports(cfg: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for name in ("baseline", "prob", "concurrency", "dynamic", "risk", "compare", "dow30"):
        file = BASE_DIR / cfg["sizing"][f"{name}_report_path"]
        if not file.exists():
            raise FileNotFoundError(f"Không tìm thấy {file}. Vui lòng chạy các bước 25-31 trước.")
        out[name] = json.loads(file.read_text(encoding="utf-8"))
    return out


def final_checks(reports: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, bool]:
    """Các điều kiện phải đúng trước khi dùng số liệu cho báo cáo."""
    oos = str(cfg["cv"]["oos_start_date"])
    base = reports["baseline"]["summary"]["net_pnl"]["median"]
    cap = int(cfg["sizing"]["max_concurrent_positions"])
    actual = reports["risk"]["summary"]["actual_on"]
    ends = [r["period"]["end"] for r in reports.values()]
    return {
        "Không kết quả nào chạm tới giai đoạn khóa": all(e < oos for e in ends),
        "Baseline giống nhau ở mọi bước trên AAPL": all(abs(v - base) < 0.02 for v in (
            *(reports[k]["summary"]["fixed"]["net_pnl"]["median"] for k in ("prob", "concurrency", "dynamic")),
            actual["fixed"]["median_net_pnl"], reports["compare"]["baseline_median_pnl"],
        )),
        "Đủ 36 path AAPL và 150 path của 30 mã": (
            reports["compare"]["n_paths"], reports["dow30"]["n_paths"], reports["dow30"]["n_tickers"]
        ) == (36, 150, 30),
        "Không quá số lệnh tối đa ở mọi cách": max(
            *(v["max_active_bets"] for s in reports["risk"]["summary"].values() for v in s.values()),
            *(v["max_active_bets"] for v in reports["dow30"]["methods"].values()),
        ) <= cap,
    }


def requirement_table(reports: Dict[str, Any], cfg: Dict[str, Any]) -> pd.DataFrame:
    """Đối chiếu từng yêu cầu của đề với kết quả."""
    p13, methods = cfg["sizing"], [m for m in all_methods(cfg) if m != "fixed"]
    actual, compare = reports["risk"]["summary"]["actual_on"], reports["compare"]
    low = float(p13["compare"]["target_gain"][0])
    n_ok = {v: sum(compare["results"][m][v]["gain"] >= low for m in methods) for v in ("raw", "exposure", "risk")}
    n_clear = sum(compare["results"][m]["risk"]["gain_ci_low"] > 0 for m in methods)
    avg = max(
        v["avg_active_bets"]["median"] for k in ("prob", "concurrency", "dynamic") for v in reports[k]["summary"].values()
    )
    worst = max(max(v["worst_max_drawdown"] for v in actual.values()),
                max(v["worst_max_drawdown"] for v in reports["dow30"]["methods"].values()))
    hard = float(p13["risk"]["dd_hard_limit"])
    n = len(methods)
    rows = [
        ("Concurrent Probability Method", "Hai bản size theo xác suất, lấy trung bình các lệnh đang mở", "Đạt"),
        ("EF3M và budgeting", "Cả hai cách, chỉ học từ quá khứ của từng path", "Đạt"),
        ("Trung bình không quá 12 lệnh cùng mở", f"Trung bình cao nhất {avg:.2f} lệnh", "Đạt"),
        ("Kiểm soát turnover", f"Ngưỡng đổi size {p13['risk']['min_resize']}, chỉ có tác dụng với size động", "Đạt"),
        ("Drawdown không quá 15%", f"Tệ nhất {worst:.1%} ở mức vốn thật", "Đạt" if worst <= hard else "Không đạt"),
        ("PnL tăng 25-40% so với size cố định 1%",
         f"PnL thô {n_ok['raw']}/{n} cách, cùng vốn {n_ok['exposure']}/{n}, cùng rủi ro {n_ok['risk']}/{n}. "
         f"Khoảng tin cậy trên 0 khi cùng rủi ro: {n_clear}/{n}",
         "Đạt" if n_ok["risk"] and n_clear else "Không đạt ở cùng rủi ro"),
    ]
    return pd.DataFrame(rows, columns=["requirement", "result", "status"])


def plot_report(
    risk: pd.DataFrame, returns: Dict[str, pd.DataFrame], outcome: pd.DataFrame, compare: Dict[str, Any],
    methods: List[str], out_dir: Optional[Path] = None,
) -> List[Path]:
    pl.apply_style()
    pl.plt.rcParams["axes.axisbelow"] = True
    out_dir, files = out_dir or pl.figure_dir(BASE_DIR, 32), []
    y = np.arange(len(methods))[::-1]
    jitter = np.linspace(-0.2, 0.2, risk.index.get_level_values("path_id").nunique())
    jitter = jitter[np.random.default_rng(0).permutation(len(jitter))]

    # 1. Sharpe của từng path
    fig, ax = pl.plt.subplots(figsize=(7.4, 4.0))
    actual = risk.loc["actual_on"]
    for m, yy in zip(methods, y):
        d = actual.loc[m, "sharpe"]
        ax.scatter(d, yy + jitter, s=15, color=pl.GREY if m == "fixed" else pl.BLUE, alpha=0.5, linewidth=0)
        ax.vlines(d.median(), yy - 0.33, yy + 0.33, color=pl.TEXT, linewidth=2.0, zorder=4)
        ax.text(1.02, yy, f"{d.median():.2f}", transform=ax.get_yaxis_transform(), va="center", fontsize=8.5,
                color=pl.TEXT)
    ax.text(1.02, len(methods) - 0.45, "Trung vị", transform=ax.get_yaxis_transform(), va="bottom", fontsize=8,
            color=pl.TEXT_2)
    ax.axvline(actual.loc["fixed", "sharpe"].median(), color=pl.TEXT_2, linewidth=1.0, linestyle="--")
    ax.set_yticks(y, [METHOD_LABELS[m] for m in methods])
    ax.tick_params(axis="y", length=0, labelcolor=pl.TEXT)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(methods) - 0.4)
    ax.set_title("Sharpe của 36 path AAPL theo cách đặt size", loc="left", pad=14)
    ax.set_xlabel("Sharpe năm hóa. Vạch đen: trung vị. Đường đứt: trung vị của baseline")
    files.append(pl.save_fig(fig, out_dir, "01_sharpe_theo_path"))

    # 2. Đường vốn khi đưa mọi cách về cùng độ biến động với baseline, trung vị các path
    fig, axes = pl.plt.subplots(2, 3, figsize=(9.2, 4.8), sharex=True, sharey=True)
    base = returns["fixed"]
    base_curve = 100 * ((1 + base).cumprod().median(axis=1) - 1)
    for ax, m in zip(axes.flat, [m for m in methods if m != "fixed"]):
        r = returns[m] * (base.std() / returns[m].std())
        ax.plot(base_curve, color=pl.GREY, linewidth=1.2, label="Cố định 1%")
        ax.plot(100 * ((1 + r).cumprod().median(axis=1) - 1), color=pl.BLUE, linewidth=1.5, label="Cách đang xét")
        ax.set_title(METHOD_LABELS[m], loc="left", fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("Lãi lũy kế (%)")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout()
    files.append(pl.save_fig(fig, out_dir, "02_duong_von_cung_rui_ro"))

    # 3. Size và kết quả của lệnh: tương quan hạng trên AAPL và trên từng mã
    fig, ax = pl.plt.subplots(figsize=(7.4, 3.4))
    order = list(outcome.index.get_level_values("method").unique())
    corr = outcome["rank_corr"].unstack("method")
    yy = np.arange(len(order))[::-1]
    spread = np.linspace(-0.2, 0.2, len(corr) - 1)[np.random.default_rng(0).permutation(len(corr) - 1)]
    for k, m in zip(yy, order):
        first, d = k == yy[0], corr[m].drop(PORTFOLIO)
        ax.scatter(d, k + spread, s=18, color=pl.BLUE, alpha=0.5, linewidth=0,
                   label="Một mã Dow Jones (5 path)" if first else None)
        ax.vlines(d.median(), k - 0.32, k + 0.32, color=pl.TEXT, linewidth=2.0, zorder=4,
                  label="Trung vị 30 mã" if first else None)
        ax.scatter(corr.loc[PORTFOLIO, m], k, s=42, color=pl.ORANGE, marker="D", edgecolor="white", zorder=5,
                   label="AAPL, 36 path" if first else None)
    ax.axvline(0, color=pl.TEXT_2, linewidth=1.0)
    ax.set_xlim(-0.5, 0.5)
    ax.set_yticks(yy, [METHOD_LABELS[m] if m != "dynamic_fixed" else "Động (cả hai bản)" for m in order])
    ax.tick_params(axis="y", length=0, labelcolor=pl.TEXT)
    ax.grid(axis="y", visible=False)
    ax.set_title("Size lúc vào lệnh có đi cùng lợi suất của lệnh không?", loc="left")
    ax.set_xlabel("Tương quan hạng giữa size và lợi suất lệnh (0 = không liên quan)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    files.append(pl.save_fig(fig, out_dir, "03_size_va_ket_qua_lenh"))

    # 4. PBO theo path và tỷ lệ được chọn trên train
    pbo = compare["pbo"]
    fig, axes = pl.plt.subplots(1, 2, figsize=(9.2, 3.5), width_ratios=(1.15, 1))
    axes[0].hist(100 * np.array(pbo["pbo_by_path"]), bins=np.arange(0, 101, 10), color=pl.BLUE, edgecolor="white",
                 linewidth=1.5)
    axes[0].axvline(100 * pbo["pbo_median"], color=pl.TEXT, linewidth=1.8)
    axes[0].set_title(f"PBO của 36 path, trung vị {100 * pbo['pbo_median']:.0f}%", loc="left")
    axes[0].set_xlabel("PBO (%)")
    axes[0].set_ylabel("Số path")
    axes[0].grid(axis="x", visible=False)
    share = 100 * pd.Series(pbo["selected_share"]).sort_values()
    bars = axes[1].barh([METHOD_LABELS[m] for m in share.index], share, color=pl.BLUE, height=0.6)
    axes[1].bar_label(bars, fmt="%.0f%%", padding=3, fontsize=8.5, color=pl.TEXT)
    axes[1].set_title("Tỷ lệ được chọn là tốt nhất trên train", loc="left")
    axes[1].tick_params(axis="y", length=0, labelcolor=pl.TEXT)
    axes[1].set_xticks([])
    axes[1].grid(visible=False)
    axes[1].spines["bottom"].set_visible(False)
    fig.tight_layout()
    files.append(pl.save_fig(fig, out_dir, "04_pbo_chon_cach_dat_size"))
    return files


def run_sizing_report() -> pd.DataFrame:
    cfg = load_config()
    p13, methods, tickers = cfg["sizing"], all_methods(cfg), list(cfg["dow30"]["tickers"])
    print("[1/4] Kiểm tra kết quả đã lưu của Bước 25-31")
    reports = load_reports(cfg)
    checks = final_checks(reports, cfg)
    for name, ok in checks.items():
        print(f"      {'ĐẠT ' if ok else 'LỖI '} {name}")
    if not all(checks.values()):
        raise RuntimeError("Kết quả đã lưu không nhất quán. Vui lòng chạy lại các bước 25-31.")

    print("[2/4] Đối chiếu yêu cầu của đề")
    req = requirement_table(reports, cfg)
    for r in req.itertuples():
        print(f"      {r.status:<24} | {r.requirement}: {r.result}")

    jobs = min(resolve_jobs(cfg), len(tickers))
    print(f"[3/4] Size có phân biệt được lệnh thắng và thua không? AAPL và 30 mã, {jobs} tiến trình", flush=True)
    names = [PORTFOLIO, *tickers]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        samples = dict(zip(names, pool.map(_run_sample, names)))
    data = {k: v["outcome"] for k, v in samples.items()}
    sized = [m for m in methods if m not in ("fixed", "dynamic_update")]
    outcome = summarize_outcome(data, sized)
    pooled = summarize_outcome({"dow30": pd.concat(
        {i: d for i, d in enumerate(data[t] for t in tickers)}).droplevel(1)}, sized).loc["dow30"]
    print("-" * 98)
    print(f"{'Cách đặt size':<22} | {'Tương quan hạng size - lợi suất':^34} | {'AAPL: tỷ lệ thắng theo nhóm size':^34}")
    print(f"{'':<22} | {'AAPL 36 path':>14} {'trung vị 30 mã':>19} | {'nhỏ':>10} {'vừa':>11} {'lớn':>11}")
    print("-" * 98)
    summary = {}
    for m in sized:
        a, d = outcome.loc[(PORTFOLIO, m)], outcome["rank_corr"].xs(m, level="method").drop(PORTFOLIO)
        summary[m] = {
            "rank_corr_aapl": round(float(a["rank_corr"]), 4),
            "rank_corr_median_ticker": round(float(d.median()), 4),
            "tickers_positive": int((d > 0).sum()),
            "aapl_win_rate": [round(float(a[f"win_rate_{k}"]), 4) for k in TERCILES],
            "aapl_mean_ret_bps": [round(1e4 * float(a[f"mean_ret_{k}"]), 1) for k in TERCILES],
            # prob_half bỏ phần lớn lệnh, nên so lệnh được vào với lệnh bị bỏ rõ hơn là chia ba nhóm
            "aapl_win_rate_skipped_taken": _skipped_taken(data[PORTFOLIO], m),
            "dow30_win_rate_skipped_taken": _skipped_taken(pd.concat([data[t] for t in tickers]), m),
            "dow30_win_rate": [round(float(pooled.loc[m, f"win_rate_{k}"]), 4) for k in TERCILES],
            "dow30_mean_ret_bps": [round(1e4 * float(pooled.loc[m, f"mean_ret_{k}"]), 1) for k in TERCILES],
        }
        w = summary[m]["aapl_win_rate"]
        print(f"{METHOD_LABELS[m]:<22} | {a['rank_corr']:>14.3f} {d.median():>19.3f} | "
              f"{w[0]:>10.1%} {w[1]:>11.1%} {w[2]:>11.1%}")
    print("-" * 98)
    print("Tương quan gần 0: size lớn hơn hầu như không rơi vào lệnh tốt hơn.")

    base = {
        "aapl": pd.read_parquet(BASE_DIR / p13["risk_returns_path"].format(method="fixed")),
        "dow30": pd.read_parquet(BASE_DIR / p13["dow30_returns_path"].format(method="fixed")),
    }
    sensitivity: Dict[str, Any] = {
        "train_test_corr_aapl": round(samples[PORTFOLIO]["train_test_corr"], 4),
        "train_test_corr_median_ticker": round(float(np.median([samples[t]["train_test_corr"] for t in tickers])), 4),
        "methods": {},
    }
    original = {"aapl": reports["compare"]["results"], "dow30": reports["dow30"]["methods"]}
    print("\nThử lại với một tỷ lệ thắng chung cho mọi lần chia (chẩn đoán, không thay kết quả chính)")
    print(f"Tương quan tỷ lệ thắng train - test: AAPL {sensitivity['train_test_corr_aapl']:.2f}, "
          f"trung vị 30 mã {sensitivity['train_test_corr_median_ticker']:.2f}")
    for m in RATE_METHODS:
        new = {
            "aapl": samples[PORTFOLIO]["returns"][m],
            "dow30": pd.concat([samples[t]["returns"][m] for t in tickers], axis=1, sort=True),
        }
        row = {k: compare_sharpe(base[k], new[k], cfg) for k in base}
        row["aapl"]["equal_risk_gain"] = round(equal_risk_gain(base["aapl"], new["aapl"], cfg), 4)
        row["aapl"]["original_sharpe_change"] = original["aapl"][m]["risk"]["sharpe_change"]
        row["dow30"]["original_sharpe_change"] = original["dow30"][m]["median_sharpe_change"]
        if m != "dynamic_update":
            row["aapl"]["rank_corr"] = round(samples[PORTFOLIO]["pooled_rank_corr"][m], 4)
            row["dow30"]["rank_corr"] = round(
                float(np.median([samples[t]["pooled_rank_corr"][m] for t in tickers])), 4)
        sensitivity["methods"][m] = row
        for k, name in (("aapl", "AAPL"), ("dow30", "30 mã")):
            r = row[k]
            print(f"  {METHOD_LABELS[m]:<22} {name:<6} chênh Sharpe {r['original_sharpe_change']:+.2f} -> "
                  f"{r['median_sharpe_change']:+.2f} [{r['sharpe_change_ci'][0]:+.2f}, {r['sharpe_change_ci'][1]:+.2f}], "
                  f"hơn baseline {r['n_above_baseline']}/{r['n']}")

    print("\n[4/4] Vẽ biểu đồ, lưu bảng và tổng hợp")
    risk = pd.read_csv(BASE_DIR / p13["risk_table_path"], encoding="utf-8-sig").set_index(
        ["scenario", "method", "path_id"]).sort_index()
    returns = {m: pd.read_parquet(BASE_DIR / p13["risk_returns_path"].format(method=m)) for m in methods}
    files = plot_report(risk, returns, outcome, reports["compare"], methods)
    req_file, outcome_file, summary_file = (
        BASE_DIR / p13[k] for k in ("requirement_table_path", "outcome_table_path", "summary_path")
    )
    req.to_csv(req_file, index=False, encoding="utf-8-sig")  # utf-8-sig để Excel mở đúng
    outcome.round(6).to_csv(outcome_file, encoding="utf-8-sig")
    summary_file.write_text(json.dumps({
        "checks": checks,
        "requirements": req.to_dict(orient="records"),
        "size_vs_outcome": summary,
        "pooled_win_rate_sensitivity": sensitivity,
        "oos": f"Không dùng dữ liệu từ {cfg['cv']['oos_start_date']} trở đi.",
        "notes": [
            "Size so với lợi suất của cùng lệnh trong baseline 1%, tức là không phụ thuộc size đã đặt.",
            "size_vs_outcome là chẩn đoán sau khi có kết quả, không dùng để chỉnh tham số.",
            "pooled_win_rate_sensitivity: tỷ lệ thắng chung là trung bình mọi lần chia, nên có dùng thông tin "
            "tổng hợp của cả giai đoạn. Được thử sau khi có kết quả và chưa hiệu chỉnh cho số phép so.",
            "Hai cách size động có cùng size lúc vào lệnh nên chỉ báo cáo một dòng (dynamic_fixed).",
        ],
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    for f in (req_file, outcome_file, summary_file, *files):
        print(f"      -> {f}")
    return outcome
