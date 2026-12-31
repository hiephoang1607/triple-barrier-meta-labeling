"""Bước 30 (13.6): so mọi cách đặt size với baseline 1% trên 36 paths.

PnL thô phụ thuộc vào lượng vốn đem dùng, nên mỗi cách được so ở ba góc nhìn:
- raw:      PnL như đã chạy.
- exposure: nhân lợi suất ngày của mỗi path với k để vốn dùng trung bình bằng baseline.
- risk:     nhân với k để độ biến động bằng baseline. Mức tăng ở đây là do Sharpe cao hơn.

Mức tăng = trung vị của (PnL của cách đó - PnL baseline, cùng path) / PnL trung vị của baseline. Cách tính
này vẫn dùng được khi baseline lỗ ở một path. k tính từ cả giai đoạn nên chỉ để so sánh, không giao dịch
theo được.

Khoảng tin cậy lấy từ bootstrap theo khối ngày. Mọi path và mọi cách dùng chung các ngày được bốc, vì chúng
chạy trên cùng dữ liệu. PBO dùng CSCV của Bước 17, coi 7 cách đặt size là 7 cấu hình.
File này không chạy trực tiếp, hãy chạy steps/step30_compare_sizing_methods.py.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src import plotting as pl
from src.cpcv_backtest import _session_date
from src.cpcv_runner import BASE_DIR, load_config
from src.cscv import run_cscv
from src.sizing_backtest import METHOD_LABELS, load_path_signals
from src.sizing_methods import all_methods

VIEWS = {"raw": "PnL thô", "exposure": "Cùng lượng vốn", "risk": "Cùng mức rủi ro"}


def load_results(cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Bảng (method, path_id) và lợi suất ngày của Bước 29, ở mức vốn thật và có kiểm soát rủi ro."""
    p13, methods = cfg["sizing"], all_methods(cfg)
    table_file = BASE_DIR / p13["risk_table_path"]
    files = {m: BASE_DIR / p13["risk_returns_path"].format(method=m) for m in methods}
    for f in (table_file, *files.values()):
        if not f.exists():
            raise FileNotFoundError(f"Không tìm thấy kết quả của Bước 29: {f}. Chạy steps/step29_control_sizing_risk.py trước.")
    table = pd.read_csv(table_file, encoding="utf-8-sig")
    table = table[table["scenario"] == "actual_on"].drop(columns="scenario").set_index(["method", "path_id"])
    return table.sort_index(), {m: pd.read_parquet(f) for m, f in files.items()}


def view_scale(
    view: str, method: str, table: pd.DataFrame, returns: Dict[str, pd.DataFrame]
) -> np.ndarray:
    """Hệ số k của từng path để cách đó so ngang với baseline."""
    if view == "raw":
        return np.ones(returns[method].shape[1])
    if view == "exposure":
        num, den = (table.loc[m, "avg_gross_exposure"].to_numpy() for m in ("fixed", method))
    elif view == "risk":
        num, den = (returns[m].std().to_numpy() for m in ("fixed", method))
    else:
        raise ValueError(f"Không có góc nhìn '{view}'.")
    return np.divide(num, den, out=np.zeros(len(num)), where=den > 0)


def block_bootstrap_counts(n_days: int, block: int, n_boot: int, seed: int) -> np.ndarray:
    """Số lần mỗi ngày được bốc trong từng lượt (khối liên tiếp, nối vòng). Ma trận n_boot x n_days."""
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_days / block))
    starts = rng.integers(0, n_days, size=(n_boot, n_blocks))
    days = ((starts[:, :, None] + np.arange(block)) % n_days).reshape(n_boot, -1)[:, :n_days]
    return np.stack([np.bincount(d, minlength=n_days) for d in days]).astype(np.float64)


def pnl_from_counts(counts: np.ndarray, returns: np.ndarray, capital: float) -> np.ndarray:
    return capital * np.expm1(counts @ np.log1p(returns))


def sharpe_from_counts(
    counts: np.ndarray, returns: np.ndarray, ann: float, active: Optional[np.ndarray] = None
) -> np.ndarray:
    """Sharpe năm hóa của từng cột trong mỗi lượt bốc.

    active (cùng cỡ với returns, 0 hoặc 1) đánh dấu các ngày thuộc giai đoạn của từng cột, khi các cột bắt
    đầu ở những ngày khác nhau. Ngoài giai đoạn đó returns phải bằng 0.
    """
    n = counts.sum(axis=1, keepdims=True) if active is None else counts @ active
    n = np.maximum(n, 2.0)
    mean = counts @ returns / n
    var = np.maximum((counts @ returns**2 - n * mean**2) / (n - 1), 0.0)
    std = np.sqrt(var)
    return np.divide(mean, std, out=np.zeros_like(mean), where=std > 1e-12) * np.sqrt(ann)


def median_gain(pnl: np.ndarray, base: np.ndarray, base_median: float) -> np.ndarray:
    """Trung vị chênh lệch theo cặp path, tính theo tỷ lệ của PnL trung vị baseline."""
    return np.median(pnl - base, axis=-1) / base_median


def compare_methods(
    table: pd.DataFrame, returns: Dict[str, pd.DataFrame], cfg: Dict[str, Any]
) -> pd.DataFrame:
    """Mỗi dòng một (method, view): PnL, mức tăng và khoảng tin cậy 95%."""
    c = cfg["sizing"]["compare"]
    capital, ann = float(cfg["backtest"]["initial_capital"]), float(cfg["backtest"]["annualization_factor"])
    base_ret = returns["fixed"].to_numpy()
    once = np.ones((1, len(base_ret)))
    counts = block_bootstrap_counts(
        len(base_ret), int(c["bootstrap_block"]), int(c["n_bootstrap"]), int(c["random_state"])
    )
    base, base_boot = (pnl_from_counts(w, base_ret, capital) for w in (once, counts))
    base_median = float(np.median(base))
    if base_median <= 0:
        raise ValueError("PnL trung vị của baseline không dương nên không tính được mức tăng theo %.")
    sr_base, sr_base_boot = (sharpe_from_counts(w, base_ret, ann) for w in (once, counts))

    rows = []
    for method in (m for m in returns if m != "fixed"):
        r = returns[method].to_numpy()
        sr_diff = sharpe_from_counts(once, r, ann) - sr_base
        sr_boot = np.median(sharpe_from_counts(counts, r, ann) - sr_base_boot, axis=1)
        for view in VIEWS:
            k = view_scale(view, method, table, returns)
            pnl = pnl_from_counts(once, r * k, capital)
            gain_boot = median_gain(pnl_from_counts(counts, r * k, capital), base_boot, base_median)
            low, high = np.quantile(gain_boot, [0.025, 0.975])
            rows.append({
                "method": method,
                "view": view,
                "median_scale": float(np.median(k)),
                "max_scaled_exposure": float((table.loc[method, "max_gross_exposure"].to_numpy() * k).max()),
                "median_pnl": float(np.median(pnl)),
                "gain": float(median_gain(pnl, base, base_median)[0]),
                "gain_ci_low": float(low),
                "gain_ci_high": float(high),
                "paths_above_baseline": int((pnl > base).sum()),
                "sharpe_change": float(np.median(sr_diff)),
                "sharpe_change_ci_low": float(np.quantile(sr_boot, 0.025)),
                "sharpe_change_ci_high": float(np.quantile(sr_boot, 0.975)),
            })
    return pd.DataFrame(rows).set_index(["method", "view"])


def sizing_pbo(
    returns: Dict[str, pd.DataFrame], first_event: pd.Timestamp, n_blocks: int, ann: float
) -> Dict[str, Any]:
    """CSCV trên từng path, mỗi cách đặt size là một cấu hình. Bỏ phần đầu chưa có sự kiện nào."""
    methods, results = list(returns), []
    for col in returns["fixed"].columns:
        r = pd.DataFrame({m: returns[m][col] for m in methods})
        results.append(run_cscv(r[r.index >= first_event], n_blocks, ann))
    pbo = np.array([x.pbo for x in results])
    picks = Counter(np.concatenate([x.selected for x in results]).tolist())
    total = sum(picks.values())
    ratios = np.array([x.overfitting_ratio for x in results])
    ratio = float(np.median(ratios))
    return {
        "n_configs": len(methods),
        "n_combinations_per_path": int(len(results[0].logit)),
        "pbo_median": round(float(np.median(pbo)), 4),
        "pbo_p05": round(float(np.quantile(pbo, 0.05)), 4),
        "pbo_p95": round(float(np.quantile(pbo, 0.95)), 4),
        "overfitting_ratio_median": round(ratio, 4) if np.isfinite(ratio) else None,
        "sharpe_train_median": round(float(np.median([np.median(x.sharpe_train) for x in results])), 4),
        "sharpe_test_median": round(float(np.median([np.median(x.sharpe_test) for x in results])), 4),
        "selected_share": {m: round(picks.get(i, 0) / total, 4) for i, m in enumerate(methods)},
        "pbo_by_path": [round(float(v), 4) for v in pbo],
    }


def _signed_pct(x: float) -> str:
    return f"{x * 100:+.0f}%".replace("-", "−")


def plot_comparison(
    result: pd.DataFrame, table: pd.DataFrame, cfg: Dict[str, Any], out_dir: Optional[Path] = None
) -> List[Path]:
    pl.apply_style()
    pl.plt.rcParams["axes.axisbelow"] = True
    out_dir = out_dir or pl.figure_dir(BASE_DIR, 30)
    methods = list(dict.fromkeys(result.index.get_level_values("method")))
    y = np.arange(len(methods))[::-1]
    labels = [METHOD_LABELS[m] for m in methods]
    low_t, high_t = (100 * v for v in cfg["sizing"]["compare"]["target_gain"])
    files = []

    # 1. Mức tăng PnL khi so ngang vốn và ngang rủi ro, kèm khoảng tin cậy và vùng mục tiêu của đề
    fig, axes = pl.plt.subplots(1, 2, figsize=(9.2, 4.1), sharex=True, sharey=True)
    for ax, view in zip(axes, ("exposure", "risk")):
        d = result.xs(view, level="view").loc[methods]
        gain, lo, hi = (100 * d[c].to_numpy() for c in ("gain", "gain_ci_low", "gain_ci_high"))
        ax.axvspan(low_t, high_t, color=pl.AQUA, alpha=0.18, linewidth=0)
        ax.axvline(0, color=pl.TEXT_2, linewidth=1.0)
        ax.hlines(y, lo, hi, color=pl.BLUE, linewidth=2.0, alpha=0.45)
        ax.scatter(gain, y, s=52, color=pl.BLUE, zorder=3, edgecolor="white", linewidth=1.2)
        for g, yy in zip(gain, y):
            ax.annotate(_signed_pct(g / 100), (g, yy), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=8.5, color=pl.TEXT, zorder=5,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8, "alpha": 0.9})
        ax.tick_params(axis="y", length=0, labelcolor=pl.TEXT)
        ax.set_title(VIEWS[view], loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.6, len(methods) - 0.3)
        ax.set_xlabel("PnL tăng so với baseline 1% (%)")
    axes[0].set_yticks(y, labels)
    fig.text(0.5, -0.01, f"Vạch ngang: khoảng tin cậy 95%. Dải xanh lá: mục tiêu của đề, {low_t:.0f}–{high_t:.0f}%",
             ha="center", va="top", fontsize=8.5, color=pl.TEXT_2)
    path = Path(out_dir) / "01_muc_tang_pnl.png"
    fig.tight_layout()
    fig.savefig(path, dpi=pl.FIG_DPI, bbox_inches="tight")
    pl.plt.close(fig)
    files.append(path)

    # 2. Chênh lệch Sharpe của từng path so với baseline cùng path
    fig, ax = pl.plt.subplots(figsize=(7.6, 4.1))
    base = table.loc["fixed", "sharpe"]
    for m, yy in zip(methods, y):
        d = (table.loc[m, "sharpe"] - base).to_numpy()
        jitter = np.linspace(-0.16, 0.16, len(d))[np.random.default_rng(0).permutation(len(d))]
        ax.scatter(d, yy + jitter, s=16, color=pl.BLUE, alpha=0.45, linewidth=0)
        ax.vlines(np.median(d), yy - 0.30, yy + 0.30, color=pl.TEXT, linewidth=2.0, zorder=4)
        ax.text(1.01, yy, f"{int((d > 0).sum())}/{len(d)}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8.5, color=pl.TEXT)
    ax.text(1.01, len(methods) - 0.42, "Path hơn", transform=ax.get_yaxis_transform(), va="bottom",
            fontsize=8, color=pl.TEXT_2)
    ax.axvline(0, color=pl.TEXT_2, linewidth=1.0)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, labelcolor=pl.TEXT)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(methods) - 0.4)
    ax.set_title("Chênh lệch Sharpe so với baseline 1% trên cùng path", loc="left", pad=16)
    ax.set_xlabel("Sharpe của cách đặt size trừ Sharpe baseline. Mỗi điểm là một path, vạch đen là trung vị")
    files.append(pl.save_fig(fig, out_dir, "02_chenh_lech_sharpe"))
    return files


def run_comparison() -> pd.DataFrame:
    cfg = load_config()
    p13 = cfg["sizing"]
    c, ann = p13["compare"], float(cfg["backtest"]["annualization_factor"])

    print("[1/4] Nạp kết quả có kiểm soát rủi ro của Bước 29")
    table, returns = load_results(cfg)
    first_event = load_path_signals(cfg).index.min()
    index = returns["fixed"].index
    print(f"      -> {len(returns)} cách đặt size, {returns['fixed'].shape[1]} paths, {len(index)} phiên")

    print(f"[2/4] So với baseline 1%, bootstrap {c['n_bootstrap']} lượt, khối {c['bootstrap_block']} phiên")
    result = compare_methods(table, returns, cfg)
    methods = [m for m in returns if m != "fixed"]
    print("\n" + "-" * 98)
    print(f"{'Mức tăng PnL':<22} | {'PnL thô':>8} | {'Cùng lượng vốn':^26} | {'Cùng mức rủi ro':^26} |")
    print("-" * 98)
    for m in methods:
        cells = [
            f"{result.loc[(m, v), 'gain']:+.0%} [{result.loc[(m, v), 'gain_ci_low']:+.0%}, "
            f"{result.loc[(m, v), 'gain_ci_high']:+.0%}]" for v in ("exposure", "risk")
        ]
        print(f"{METHOD_LABELS[m]:<22} | {result.loc[(m, 'raw'), 'gain']:>+8.0%} | {cells[0]:>26} | {cells[1]:>26} |")
    print("-" * 98)
    print("Trong ngoặc là khoảng tin cậy 95%. Khoảng chứa 0 nghĩa là chưa phân biệt được với baseline.")
    low_t, high_t = (float(v) for v in c["target_gain"])
    reached = {v: [m for m in methods if result.loc[(m, v), "gain"] >= low_t] for v in VIEWS}
    clear = {v: [m for m in methods if result.loc[(m, v), "gain_ci_low"] > 0] for v in VIEWS}
    for v, name in VIEWS.items():
        print(f"{name}: {len(reached[v])}/{len(methods)} cách tăng từ {low_t:.0%} trở lên, "
              f"{len(clear[v])}/{len(methods)} cách có khoảng tin cậy nằm trên 0")

    print("\n[3/4] Đo PBO của việc chọn cách đặt size (CSCV)")
    pbo = sizing_pbo(returns, first_event, int(cfg["cscv"]["n_blocks"]), ann)
    print(f"      -> PBO trung vị {pbo['pbo_median']:.0%} (phân vị 5-95%: {pbo['pbo_p05']:.0%} đến "
          f"{pbo['pbo_p95']:.0%}) | Sharpe train {pbo['sharpe_train_median']:.2f}, "
          f"test {pbo['sharpe_test_median']:.2f}")
    print("      -> Tỷ lệ được chọn: " + ", ".join(
        f"{METHOD_LABELS[m]} {s:.0%}" for m, s in sorted(pbo["selected_share"].items(), key=lambda x: -x[1])))

    print("\n[4/4] Vẽ biểu đồ, lưu bảng và báo cáo")
    files = plot_comparison(result, table, cfg)
    table_file, report_file = BASE_DIR / p13["compare_table_path"], BASE_DIR / p13["compare_report_path"]
    result.round(6).to_csv(table_file, encoding="utf-8-sig")  # utf-8-sig để Excel mở đúng
    report = {
        "period": {"start": _session_date(index[0]), "end": _session_date(index[-1]), "trading_days": len(index)},
        "n_paths": int(returns["fixed"].shape[1]),
        "baseline_median_pnl": round(float(table.loc["fixed", "net_pnl"].median()), 2),
        "target_gain": [low_t, high_t],
        "deliverable_gain": float(c["deliverable_gain"]),
        "bootstrap": {k: c[k] for k in ("n_bootstrap", "bootstrap_block", "random_state")},
        "results": {
            m: {v: {k: round(float(x), 4) for k, x in result.loc[(m, v)].items()} for v in VIEWS} for m in methods
        },
        "methods_reaching_target": reached,
        "methods_with_ci_above_zero": clear,
        "pbo": pbo,
        "notes": [
            "Mức tăng = trung vị chênh lệch PnL theo cặp path / PnL trung vị của baseline.",
            "exposure và risk nhân lợi suất ngày với hệ số tính từ cả giai đoạn, chỉ dùng để so sánh.",
            "max_scaled_exposure > 1 nghĩa là phải dùng đòn bẩy mới đạt cùng lượng vốn trung bình.",
            "Khoảng tin cậy chưa hiệu chỉnh cho việc so 6 cách cùng lúc.",
            "Chỉ dùng giai đoạn 2012-2022, dữ liệu 2023-2025 vẫn khóa.",
        ],
    }
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for f in (table_file, report_file, *files):
        print(f"      -> {f}")
    return result
