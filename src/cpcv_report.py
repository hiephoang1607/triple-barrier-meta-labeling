"""Bước 19: tổng hợp kết quả CPCV, CSCV, embargo và so với giai đoạn OOS 2023-2025.

Chỉ đọc file đã lưu, không huấn luyện và không backtest lại. Số OOS lấy nguyên từ báo cáo của
Bước 11: giai đoạn này đã khóa, nên không được chạy thêm cấu hình nào trên đó để chọn mô hình.
File này không chạy trực tiếp, hãy chạy steps/step19_report_cpcv.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src import plotting as pl
from src.cpcv_runner import BASE_DIR, load_config, run_fingerprint

PBO_TARGET = 0.05    # Mức thường dùng trong tài liệu về PBO; đề chỉ ghi "avoid overfitting 99%"
RATIO_TARGET = 1.05  # Theo đề


def sharpe_interval(sharpe: float, years: float, z: float = 1.96) -> Tuple[float, float]:
    """Khoảng tin cậy 95% xấp xỉ của Sharpe năm, giả định lợi suất ngày độc lập, gần chuẩn."""
    se = float(np.sqrt((1.0 + sharpe**2 / (2 * 252)) / years))
    return sharpe - z * se, sharpe + z * se


def _load(cfg: Dict[str, Any]) -> Dict[str, Any]:
    d = cfg["data"]
    needed = {
        "backtest": (d["backtest_report_path"], "steps/step11_backtest_oos.py"),
        "paths": (d["cpcv_path_report_path"], "steps/step16_backtest_cpcv_paths.py"),
        "table": (d["cpcv_path_table_path"], "steps/step16_backtest_cpcv_paths.py"),
        "cscv": (d["cscv_report_path"], "steps/step17_measure_pbo_cscv.py"),
        "embargo": (d["embargo_report_path"], "steps/step18_compare_embargo.py"),
    }
    out: Dict[str, Any] = {}
    for key, (name, hint) in needed.items():
        f = BASE_DIR / name
        if not f.exists():
            raise FileNotFoundError(f"Không tìm thấy {f}. Vui lòng chạy {hint} trước.")
        out[key] = pd.read_csv(f, index_col="path_id") if f.suffix == ".csv" else json.loads(
            f.read_text(encoding="utf-8"))
    fp = run_fingerprint(cfg, out["cscv"]["mode"])
    if out["cscv"]["fingerprint"] != fp:
        raise RuntimeError("Kết quả CSCV thuộc cấu hình hoặc dữ liệu cũ. Chạy lại "
                           "steps/step15_run_cpcv_36_paths.py, steps/step16_backtest_cpcv_paths.py và steps/step17_measure_pbo_cscv.py.")
    out["logits"] = pd.read_parquet(
        BASE_DIR / d["cscv_dir"] / f"{out['cscv']['mode']}_{fp}" / "logits.parquet")
    if not len(out["table"]) == out["paths"]["n_paths"] == out["cscv"]["n_paths"]:
        raise RuntimeError("Bước 16 và Bước 17 có số path khác nhau. Vui lòng chạy lại cả hai.")
    return out


def build_summary(r: Dict[str, Any]) -> Dict[str, Any]:
    table, cscv = r["table"], r["cscv"]
    oos = r["backtest"]["locked_oos_meta_strategy"]
    perf, bh = oos["strategy_performance"], oos["buy_and_hold_benchmark"]
    dev = r["backtest"]["development_oof_meta_strategy"]["strategy_performance"]
    sr, ir = perf["annualized_sharpe"], oos["relative_vs_buy_and_hold"]["information_ratio"]
    lo, hi = sharpe_interval(sr, oos["period"]["years"])
    ratio = cscv["overfitting_ratio_median"]  # None nghĩa là vô cực
    return {
        "dev_paths": {
            "n_paths": len(table), "period": r["paths"]["period"],
            "sharpe": r["paths"]["summary"]["sharpe"],
            "information_ratio": r["paths"]["summary"]["information_ratio"],
            "max_drawdown_median": r["paths"]["summary"]["max_drawdown"]["median"],
            "counts": r["paths"]["counts"],
        },
        "dev_single_path_tbl": {
            "sharpe": dev["annualized_sharpe"], "max_drawdown": dev["max_drawdown"],
            "deflated_sharpe": dev["dsr"],
            "information_ratio": r["paths"]["tbl_single_path"]["information_ratio"],
        },
        "dev_buy_and_hold_sharpe": r["paths"]["buy_and_hold"]["annualized_sharpe"],
        "oos_2023_2025": {
            "source": "Bước 11, không chạy lại",
            "sharpe": sr, "sharpe_ci95": [round(lo, 2), round(hi, 2)],
            "information_ratio": ir, "max_drawdown": perf["max_drawdown"],
            "total_return": perf["total_return"], "deflated_sharpe": perf["dsr"],
            "n_trials_counted": perf["dsr_n_trials_counted"],
            "buy_and_hold_sharpe": bh["annualized_sharpe"],
            "buy_and_hold_total_return": bh["total_return"],
            "dev_paths_with_lower_or_equal_sharpe": int((table["sharpe"] <= sr).sum()),
            "dev_paths_with_lower_or_equal_ir": int((table["information_ratio"] <= ir).sum()),
        },
        "cscv": {k: cscv[k] for k in (
            "n_configs", "n_combinations", "pbo", "paths_with_pbo_below_5pct",
            "overfitting_ratio_median", "sharpe_train_median", "sharpe_test_median")},
        "embargo_comparison": r["embargo"]["comparison"],
        "targets": {
            "pbo_below_5pct": bool(cscv["pbo"]["median"] < PBO_TARGET),
            "overfitting_ratio_below_1_05": bool(ratio is not None and ratio < RATIO_TARGET),
        },
        "notes": [
            "Các path dùng chung dữ liệu nên không phải quan sát độc lập.",
            "Sharpe OOS chỉ dựa trên khoảng 3 năm nên khoảng tin cậy rất rộng.",
            "Siêu tham số đã được tune trên toàn bộ dev, nên kết quả dev vẫn có thể lạc quan.",
            "Đề không định nghĩa overfitting ratio; ở đây là trung vị của Sharpe train / Sharpe test.",
        ],
    }


def _histogram(
    values: pd.Series, bins: np.ndarray, marks: List[Tuple[float, str, str]], title: str,
    xlabel: str, out_dir: Path, name: str,
) -> Path:
    """Histogram các path, kèm mốc dọc. marks: (giá trị, nhãn, màu), ghi nhãn so le để khỏi đè."""
    fig, ax = pl.plt.subplots(figsize=(7.2, 4.2))
    counts, _, _ = ax.hist(values, bins=bins, color=pl.BLUE, edgecolor="white", linewidth=1.5)
    top = float(counts.max())
    step = top * 0.11
    for i, (x, label, color) in enumerate(sorted(marks)):
        y = top + step * (len(marks) - i)
        ax.plot([x, x], [0, y], color=color, linewidth=1.4, linestyle="--")
        ax.text(x, y, f" {label}: {pl.vn_number(x)}", color=pl.TEXT, va="center", fontsize=8.5)
    ax.set_ylim(0, top + step * (len(marks) + 1))
    ax.yaxis.set_major_locator(pl.plt.MaxNLocator(integer=True))
    ax.xaxis.set_major_formatter(lambda v, _: pl.vn_number(v, 1))
    ax.grid(axis="x", visible=False)
    ax.set(title=title, xlabel=xlabel, ylabel="Số path")
    return pl.save_fig(fig, out_dir, name)


def plot_report(r: Dict[str, Any], s: Dict[str, Any], out_dir: Optional[Path] = None) -> List[Path]:
    pl.apply_style()
    pl.plt.rcParams["axes.axisbelow"] = True  # lưới nằm dưới cột
    out_dir = out_dir or pl.figure_dir(BASE_DIR, 19)
    table, oos, dev = r["table"], s["oos_2023_2025"], s["dev_paths"]
    n = len(table)
    files = [
        _histogram(
            table["sharpe"], np.arange(-0.1, 0.95, 0.1),
            [(dev["sharpe"]["median"], "Trung vị các path", pl.TEXT),
             (s["dev_single_path_tbl"]["sharpe"], "TBL một path", pl.TEXT_2),
             (s["dev_buy_and_hold_sharpe"], "Mua và giữ", pl.TEXT_2),
             (oos["sharpe"], "OOS 2023–2025", pl.ORANGE)],
            f"Sharpe của {n} path CPCV, giai đoạn 2012–2022", "Sharpe năm, sau phí",
            out_dir, "01_phan_phoi_sharpe"),
        _histogram(
            table["information_ratio"], np.arange(-0.90, -0.69, 0.025),
            [(dev["information_ratio"]["median"], "Trung vị các path", pl.TEXT),
             (s["dev_single_path_tbl"]["information_ratio"], "TBL một path", pl.TEXT_2),
             (0.0, "Ngang mua và giữ", pl.TEXT_2),
             (oos["information_ratio"], "OOS 2023–2025", pl.ORANGE)],
            f"Information Ratio của {n} path so với mua và giữ AAPL", "Information Ratio năm",
            out_dir, "02_phan_phoi_information_ratio"),
    ]

    # logit = ln(w / (1 - w)) với w = hạng / (số cấu hình + 1), nên logit <= 0 là hạng ở nửa dưới
    n_conf = s["cscv"]["n_configs"]
    logit = r["logits"].to_numpy().ravel()
    # Hạng lẻ .5 xuất hiện khi hai cấu hình hòa nhau, được gộp vào hạng dưới
    rank = np.floor((n_conf + 1) / (1 + np.exp(-logit)) + 1e-9).astype(int)
    share = np.bincount(rank, minlength=n_conf + 1)[1:] / len(rank) * 100
    x = np.arange(1, n_conf + 1)
    lower = x <= n_conf / 2
    pbo_all = float((logit <= 0).mean() * 100)
    fig, ax = pl.plt.subplots(figsize=(7.2, 4.0))
    ax.bar(x[lower], share[lower], width=0.75, color=pl.ORANGE,
           label=f"Nửa dưới, tính là overfit: {pl.vn_number(pbo_all, 1)}%")
    ax.bar(x[~lower], share[~lower], width=0.75, color=pl.BLUE,
           label=f"Nửa trên: {pl.vn_number(100 - pbo_all, 1)}%")
    ax.set_ylim(0, share.max() * 1.3)
    ax.set_xticks([1, *range(4, n_conf + 1, 4)])
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=2)
    ax.set(title="Cấu hình tốt nhất trên train đứng thứ mấy trên test? (CSCV, gộp mọi path)",
           xlabel=f"Hạng trên test (1 = kém nhất, {n_conf} = tốt nhất)", ylabel="% số tổ hợp")
    files.append(pl.save_fig(fig, out_dir, "03_hang_tren_test_cscv"))

    pbo = np.sort([p["pbo"] for p in r["cscv"]["paths"]]) * 100
    fig, ax = pl.plt.subplots(figsize=(7.2, 4.0))
    ax.bar(np.arange(1, n + 1), pbo, width=0.75, color=pl.BLUE)
    for y, label in ((PBO_TARGET * 100, "Mục tiêu 5%"),
                     (s["cscv"]["pbo"]["median"] * 100,
                      f"Trung vị {pl.vn_number(s['cscv']['pbo']['median'] * 100, 1)}%")):
        ax.axhline(y, color=pl.TEXT, linewidth=1.2, linestyle="--")
        ax.text(n + 0.8, y, label, va="center", fontsize=8.5, color=pl.TEXT)
    ax.set_xlim(0.2, n + 0.7)
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.set(title="Xác suất overfitting (PBO) của từng path", ylabel="PBO (%)",
           xlabel="Path, xếp theo PBO tăng dần")
    files.append(pl.save_fig(fig, out_dir, "04_pbo_theo_path"))
    return files


def run_cpcv_report() -> Dict[str, Any]:
    cfg = load_config()
    print("[1/3] Đọc kết quả đã lưu của Bước 11, 16, 17, 18")
    r = _load(cfg)
    s = build_summary(r)

    print("[2/3] Vẽ biểu đồ")
    for f in plot_report(r, s):
        print(f"      -> {f}")

    print("[3/3] Lưu số liệu tổng hợp")
    out = BASE_DIR / cfg["data"]["cpcv_summary_path"]
    out.write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"      -> {out}")

    d, o, c, t = s["dev_paths"], s["oos_2023_2025"], s["cscv"], s["dev_single_path_tbl"]
    ratio = c["overfitting_ratio_median"]
    print("\n" + "-" * 74)
    print(f"{'':<22} | {'36 path (trung vị)' if d['n_paths'] == 36 else 'Trung vị path':>18} | "
          f"{'TBL một path':>12} | {'OOS 2023-2025':>13}")
    print("-" * 74)
    print(f"{'Sharpe':<22} | {d['sharpe']['median']:>18.2f} | {t['sharpe']:>12.2f} | {o['sharpe']:>13.2f}")
    print(f"{'Information Ratio':<22} | {d['information_ratio']['median']:>18.2f} | "
          f"{t['information_ratio']:>12.2f} | {o['information_ratio']:>13.2f}")
    print(f"{'Max drawdown':<22} | {d['max_drawdown_median']:>18.1%} | {t['max_drawdown']:>12.1%} | "
          f"{o['max_drawdown']:>13.1%}")
    print("-" * 74)
    print(f"Sharpe OOS thấp hơn {d['n_paths'] - o['dev_paths_with_lower_or_equal_sharpe']}/{d['n_paths']} path, "
          f"khoảng tin cậy 95%: {o['sharpe_ci95'][0]:.2f} đến {o['sharpe_ci95'][1]:.2f}")
    print(f"PBO trung vị {c['pbo']['median']:.1%} | mục tiêu < {PBO_TARGET:.0%}: "
          f"{'ĐẠT' if s['targets']['pbo_below_5pct'] else 'KHÔNG ĐẠT'}")
    print(f"Overfitting ratio {'vô cực' if ratio is None else f'{ratio:.2f}'} | mục tiêu < {RATIO_TARGET}: "
          f"{'ĐẠT' if s['targets']['overfitting_ratio_below_1_05'] else 'KHÔNG ĐẠT'}")
    return s
