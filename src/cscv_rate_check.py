"""Bước 33: đo lại PBO của Bước 17 khi mọi lần chia dùng chung một tỷ lệ thắng.

Kiểu size "confidence" quy xác suất meta về tỷ lệ thắng thật bằng tỷ lệ thắng trên train của từng
lần chia. Train và test bù nhau trong cùng một tập dữ liệu, nên tỷ lệ này thường ngược chiều với
tỷ lệ thắng trên test và kéo size sai hướng (phát hiện ở Bước 32).

So ba trường hợp trên đúng 24 cấu hình của Bước 17:
  - goc     : tỷ lệ của từng lần chia, phải tái tạo đúng báo cáo của Bước 17.
  - chung   : trung bình tỷ lệ của mọi lần chia, riêng cho từng loại primary.
  - xáo trộn: gán ngẫu nhiên tỷ lệ của lần chia này cho lần chia khác. Mức dao động của tỷ lệ giữ
              nguyên nhưng mất liên hệ với test, nên cho biết PBO tự thay đổi bao nhiêu.

Đây là phép thử bổ sung, làm SAU khi đã xem kết quả. Nó không thay kết quả chính của Bước 17, vì
tỷ lệ chung dùng thông tin tổng hợp của cả giai đoạn.

File này không chạy trực tiếp, hãy chạy steps/step33_check_pbo_win_rate.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src import plotting as pl
from src.backtest import run_event_driven_backtest
from src.cpcv_backtest import build_backtest_config, dev_bars
from src.cpcv_runner import (
    _WORKER,
    BASE_DIR,
    load_config,
    load_data,
    resolve_jobs,
    run_fingerprint,
    run_in_pool,
    splitter_for,
)
from src.cscv import run_cscv
from src.cscv_pipeline import _path_returns, confidence_size, config_grid, load_family_path

MODE = "reduced"
COLUMNS = ["pbo", "overfitting_ratio", "sharpe_train_median", "sharpe_test_median", "prob_loss"]


def split_rates(pred_dir: str | Path, families: List[str], n_splits: int) -> pd.DataFrame:
    """Tỷ lệ thắng trên train và trên test của từng lần chia (cột: loại primary, nguồn)."""
    out = {}
    for f in families:
        parts = [pd.read_parquet(Path(pred_dir) / f"split_{s:04d}_{f}.parquet",
                                 columns=["meta_train_win_rate", "meta_label"]) for s in range(n_splits)]
        out[f, "train"] = [float(p["meta_train_win_rate"].iloc[0]) for p in parts]
        out[f, "test"] = [float(p["meta_label"].mean()) for p in parts]
    return pd.DataFrame(out)


def rate_scenarios(train_rate: pd.DataFrame, n_placebo: int, seed: int) -> Dict[str, np.ndarray]:
    """Tỷ lệ gán cho mỗi lần chia: mảng (số lần chia, 1 + n_placebo), cột 0 là tỷ lệ chung."""
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(len(train_rate)) for _ in range(n_placebo)]
    return {
        f: np.column_stack([np.full(len(r), r.mean()), *(r.to_numpy()[o] for o in orders)])
        for f, r in train_rate.items()
    }


def confidence_signals(
    path: pd.DataFrame, threshold: float, rates: np.ndarray, cfg: Dict[str, Any]
) -> np.ndarray:
    """Tín hiệu kiểu "confidence" cho nhiều bộ tỷ lệ cùng lúc, mỗi cột một bộ.

    Cùng cách tính với path_config_signal của Bước 17, viết dạng ma trận để chạy nhanh.
    """
    tb = cfg["triple_barrier"]
    side = path["primary_side"].to_numpy(dtype=np.float64)
    prob = path["meta_prob"].to_numpy(dtype=np.float64)
    size = confidence_size(prob[:, None], rates, float(tb["pt_mult"]), float(tb["sl_mult"]))
    kept = ((prob >= threshold) & (side != 0))[:, None] & (size > 0)
    if bool(cfg["bet_sizing"]["average_active"]):
        t0, t1 = path.index.to_numpy(), path["t1"].to_numpy()
        active = ((t0 <= t0[:, None]) & ((t0[:, None] < t1) | (t0 == t1))).astype(np.float64)
        size = (active @ (size * kept)) / np.maximum(active @ kept.astype(np.float64), 1.0)
    return np.where(kept, np.sign(side)[:, None] * size, 0.0)


def _path_check(path_id: int, pred_dir: str, start: str, scenarios: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Tiến trình con: CSCV của một path trong mọi trường hợp. Cấu hình "filter" không đổi."""
    cfg, splitter = _WORKER["cfg"], _WORKER["splitter"]
    bars = dev_bars(pd.read_parquet(BASE_DIR / cfg["data"]["volatility_path"]), cfg)
    bars = bars[bars.index >= pd.Timestamp(start)]
    config, vol_col = build_backtest_config(cfg), str(cfg["triple_barrier"]["vol_col"])
    grid, n_blocks = config_grid(cfg), int(cfg["cscv"]["n_blocks"])

    original = _path_returns(path_id, pred_dir, start)["returns"]
    tables = [original.copy() for _ in range(next(iter(scenarios.values())).shape[1])]
    for family, sub in grid[grid["size_mode"] == "confidence"].groupby("model", sort=False):
        path = load_family_path(splitter, path_id, family, pred_dir)
        rates = scenarios[family][path["split_id"].to_numpy()]
        for c in sub.itertuples():
            signals = confidence_signals(path, c.threshold, rates, cfg)
            for table, s in zip(tables, signals.T):
                sig = pd.DataFrame(
                    {"bet_signal": s, "bet_size": np.abs(s), "meta_prob": path["meta_prob"]}, index=path.index
                )
                table[c.config] = run_event_driven_backtest(bars, sig, config, vol_col=vol_col)[0]["strategy_ret"]

    ann = np.sqrt(float(cfg["backtest"]["annualization_factor"]))
    results = [run_cscv(t, n_blocks) for t in (original, *tables)]
    n = len(grid)
    return {
        "path_id": path_id,
        "summary": [r.summary() for r in results],
        "sharpe": [(t.mean() / t.std().replace(0, np.nan)).fillna(0.0) * ann for t in (original, tables[0])],
        "selected": [np.bincount(r.selected, minlength=n) / len(r.selected) for r in results[:2]],
    }


def summarize_scenario(rows: pd.DataFrame) -> Dict[str, Any]:
    """Trung vị giữa các path, cùng cách tính với báo cáo của Bước 17."""
    ratio = float(rows["overfitting_ratio"].astype(float).fillna(np.inf).median())
    return {
        "pbo_median": round(float(rows["pbo"].median()), 4),
        "pbo_mean": round(float(rows["pbo"].mean()), 4),
        "pbo_min": round(float(rows["pbo"].min()), 4),
        "pbo_max": round(float(rows["pbo"].max()), 4),
        "paths_with_pbo_below_5pct": int((rows["pbo"] < 0.05).sum()),
        "paths_with_pbo_at_least_50pct": int((rows["pbo"] >= 0.5).sum()),
        "overfitting_ratio_median": round(ratio, 4) if np.isfinite(ratio) else None,
        "sharpe_train_median": round(float(rows["sharpe_train_median"].median()), 4),
        "sharpe_test_median": round(float(rows["sharpe_test_median"].median()), 4),
        "prob_loss_median": round(float(rows["prob_loss"].median()), 4),
    }


def check_original(rows: pd.DataFrame, saved: Dict[str, Any]) -> None:
    """Trường hợp gốc phải trùng với báo cáo đã lưu của Bước 17, nếu không thì phép so vô nghĩa."""
    old = pd.DataFrame(saved["paths"]).set_index("path_id")[COLUMNS].astype(float).fillna(np.inf)
    new = rows[COLUMNS].astype(float).fillna(np.inf)  # None nghĩa là vô cực, như ở Bước 17
    if not new.index.equals(old.index) or not np.isclose(new, old, rtol=0.0, atol=1e-3).all():
        raise ValueError("Không tái tạo được kết quả của Bước 17. Vui lòng chạy lại steps/step17_measure_pbo_cscv.py.")


def plot_rate_check(paths: pd.DataFrame, table: pd.DataFrame, placebo: List[float], out_dir: Path) -> List[Path]:
    pl.apply_style()
    files = []

    med = {c: float(paths[c].median() * 100) for c in ("pbo_goc", "pbo_chung")}
    order = paths.sort_values("pbo_goc")
    x = np.arange(1, len(order) + 1)
    fig, ax = pl.plt.subplots(figsize=(8, 4))
    ax.vlines(x, order["pbo_goc"] * 100, order["pbo_chung"] * 100, color="#cccccc", lw=1.4, zorder=1)
    for col, color, label in (("pbo_goc", pl.GREY, "Tỷ lệ từng lần chia (Bước 17)"),
                              ("pbo_chung", pl.BLUE, "Một tỷ lệ chung")):
        ax.scatter(x, order[col] * 100, s=26, color=color, zorder=2,
                   label=f"{label}, trung vị {pl.vn_number(med[col], 1)}%")
    ax.axhline(5, color=pl.ORANGE, lw=1.2, ls="--", label="Mục tiêu của đề: dưới 5%")
    ax.set(title="PBO của từng path, trước và sau khi dùng một tỷ lệ thắng chung",
           xlabel="Path, xếp theo PBO của Bước 17", ylabel="PBO (%)", ylim=(0, 104))
    ax.legend(loc="upper left", fontsize=8)
    files.append(pl.save_fig(fig, out_dir, "01_pbo_truoc_va_sau"))

    fig, ax = pl.plt.subplots(figsize=(8, 2.6))
    ax.scatter(np.array(placebo) * 100, np.zeros(len(placebo)), s=34, color=pl.GREY, alpha=0.55,
               label=f"{len(placebo)} lượt xáo trộn tỷ lệ")
    ax.scatter([med["pbo_goc"]], [0], s=70, marker="D", color=pl.ORANGE, label="Bước 17", zorder=3)
    ax.scatter([med["pbo_chung"]], [0], s=70, marker="D", color=pl.BLUE, label="Một tỷ lệ chung", zorder=3)
    ax.set(title="PBO trung vị của 36 path trong từng trường hợp", xlabel="PBO trung vị (%)", yticks=[], ylim=(-1, 1.6))
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(lambda v, _: pl.vn_number(v, 0 if float(v).is_integer() else 1))
    ax.legend(loc="upper center", ncol=3, fontsize=8)
    files.append(pl.save_fig(fig, out_dir, "02_pbo_so_voi_xao_tron"))

    t = table[table["size_mode"] == "confidence"].iloc[::-1]
    y = np.arange(len(t))
    fig, ax = pl.plt.subplots(figsize=(8, 4.2))
    ax.hlines(y, t["sharpe_goc"], t["sharpe_chung"], color="#cccccc", lw=1.6, zorder=1)
    ax.scatter(t["sharpe_goc"], y, s=32, color=pl.GREY, label="Tỷ lệ từng lần chia (Bước 17)", zorder=2)
    ax.scatter(t["sharpe_chung"], y, s=32, color=pl.BLUE, label="Một tỷ lệ chung", zorder=2)
    ax.set_yticks(y, [f"{m}, ngưỡng {pl.vn_number(th)}" for m, th in zip(t["model"], t["threshold"])])
    ax.xaxis.set_major_formatter(lambda v, _: pl.vn_number(v))
    ax.set(title="Sharpe trung vị của 12 cấu hình confidence", xlabel="Sharpe năm hóa, trung vị 36 path")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    path = out_dir / "03_sharpe_cau_hinh_confidence.png"
    fig.tight_layout()
    fig.savefig(path, dpi=pl.FIG_DPI, bbox_inches="tight")
    pl.plt.close(fig)
    return [*files, path]


def run_rate_check() -> Dict[str, Any]:
    cfg = load_config()
    c, d = cfg["cscv_rate_check"], cfg["data"]
    grid, splitter = config_grid(cfg), splitter_for(load_data(cfg), cfg, MODE)
    fp, n_splits, n_paths = run_fingerprint(cfg, MODE), splitter.get_n_splits(), splitter.n_paths
    pred_dir = BASE_DIR / d["cscv_dir"] / f"{MODE}_{fp}"
    families = list(cfg["cscv"]["model_families"])
    saved_file = BASE_DIR / d["cscv_report_path"]
    needed = [saved_file, *(pred_dir / f"split_{s:04d}_{f}.parquet" for s in range(n_splits) for f in families)]
    missing = [p for p in needed if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Thiếu {len(missing)} file, ví dụ {missing[0]}. Chạy steps/step17_measure_pbo_cscv.py trước.")
    saved = json.loads(saved_file.read_text(encoding="utf-8"))
    if saved["fingerprint"] != fp:
        raise ValueError("Báo cáo Bước 17 thuộc cấu hình hoặc dữ liệu khác. Chạy lại steps/step17_measure_pbo_cscv.py.")

    rates = split_rates(pred_dir, families, n_splits)
    train = rates.xs("train", axis=1, level=1)
    corr = {f: round(float(rates[f, "train"].corr(rates[f, "test"])), 4) for f in families}
    print("[1/3] Tỷ lệ thắng theo từng lần chia")
    for f in families:
        print(f"      {f:<9} train từ {train[f].min():.1%} đến {train[f].max():.1%}, chung {train[f].mean():.1%}, "
              f"tương quan train - test {corr[f]:+.2f}")

    n_placebo, jobs = int(c["n_placebo"]), resolve_jobs(cfg)
    scenarios = rate_scenarios(train, n_placebo, int(c["random_state"]))
    print(f"[2/3] Chạy lại CSCV: {n_paths} paths x (gốc + chung + {n_placebo} lượt xáo trộn), "
          f"{jobs} tiến trình", flush=True)
    out, start = [], str(splitter.t1.index[0])
    tasks = [(p, str(pred_dir), start, scenarios) for p in range(n_paths)]
    for r in run_in_pool(_path_check, tasks, MODE, jobs):
        out.append(r)
        if len(out) % 6 == 0 or len(out) == n_paths:
            print(f"      {len(out)}/{n_paths} paths", flush=True)
    out.sort(key=lambda r: r["path_id"])
    index = pd.Index([r["path_id"] for r in out], name="path_id")
    rows = [pd.DataFrame([r["summary"][i] for r in out], index=index) for i in range(2 + n_placebo)]
    check_original(rows[0], saved)

    names = ("goc", "chung")
    paths = pd.DataFrame({f"{k}_{n}": rows[i][col] for k, col in (
        ("pbo", "pbo"), ("sharpe_test", "sharpe_test_median")) for i, n in enumerate(names)})
    table = grid.set_index("config")
    for i, n in enumerate(names):
        table[f"sharpe_{n}"] = pd.DataFrame([r["sharpe"][i] for r in out]).median()
        table[f"selected_{n}"] = np.mean([r["selected"][i] for r in out], axis=0)
    result = {n: summarize_scenario(rows[i]) for i, n in enumerate(names)}
    placebo = [summarize_scenario(r) for r in rows[2:]]
    placebo_pbo = [p["pbo_median"] for p in placebo]
    is_conf = table["size_mode"] == "confidence"
    change = paths["pbo_chung"] - paths["pbo_goc"]
    report = {
        "mode": MODE, "fingerprint": fp, "n_configs": len(grid), "n_paths": n_paths, "n_placebo": n_placebo,
        "train_test_corr": corr,
        "pooled_rate": {f: round(float(train[f].mean()), 4) for f in families},
        "original": result["goc"], "pooled": result["chung"],
        "pbo_change": {
            "median_of_paths": round(float(change.median()), 4),
            "paths_lower": int((change < 0).sum()), "paths_higher": int((change > 0).sum()),
        },
        "placebo": {
            "pbo_medians": placebo_pbo,
            "pbo_min": min(placebo_pbo), "pbo_max": max(placebo_pbo),
            "pbo_center": round(float(np.median(placebo_pbo)), 4),
        },
        "confidence_configs": {
            "sharpe_median_original": round(float(table.loc[is_conf, "sharpe_goc"].median()), 4),
            "sharpe_median_pooled": round(float(table.loc[is_conf, "sharpe_chung"].median()), 4),
            "n_improved": int((table.loc[is_conf, "sharpe_chung"] > table.loc[is_conf, "sharpe_goc"]).sum()),
            "selected_share_original": round(float(table.loc[is_conf, "selected_goc"].sum()), 4),
            "selected_share_pooled": round(float(table.loc[is_conf, "selected_chung"].sum()), 4),
        },
        "notes": [
            "Phép thử bổ sung, làm sau khi đã xem kết quả. Kết quả chính vẫn là của Bước 17.",
            "Tỷ lệ chung là trung bình mọi lần chia nên có dùng thông tin tổng hợp của cả giai đoạn.",
            "Các path dùng chung dữ liệu nên không phải quan sát độc lập.",
            f"Không dùng dữ liệu từ {cfg['cv']['oos_start_date']} trở đi.",
        ],
    }

    print("\n" + "-" * 78)
    print(f"{'':<34} | {'Bước 17':>10} | {'Tỷ lệ chung':>11} | {'Mục tiêu':>8}")
    print("-" * 78)
    a, b = result["goc"], result["chung"]
    show = lambda v: "vô cực" if v is None else f"{v:.2f}"
    print(f"{'PBO trung vị':<34} | {a['pbo_median']:>10.1%} | {b['pbo_median']:>11.1%} | {'< 5%':>8}")
    print(f"{'PBO thấp nhất - cao nhất':<34} | {a['pbo_min']:>4.0%} - {a['pbo_max']:.0%} | "
          f"{b['pbo_min']:>5.0%} - {b['pbo_max']:.0%} |")
    print(f"{'Overfitting ratio':<34} | {show(a['overfitting_ratio_median']):>10} | "
          f"{show(b['overfitting_ratio_median']):>11} | {'< 1.05':>8}")
    print(f"{'Sharpe test của cấu hình được chọn':<34} | {a['sharpe_test_median']:>10.2f} | "
          f"{b['sharpe_test_median']:>11.2f} |")
    print("-" * 78)
    q = report["confidence_configs"]
    print(f"PBO giảm ở {report['pbo_change']['paths_lower']}/{n_paths} path, tăng ở "
          f"{report['pbo_change']['paths_higher']}/{n_paths} path.")
    print(f"Xáo trộn tỷ lệ: PBO trung vị từ {min(placebo_pbo):.1%} đến {max(placebo_pbo):.1%}.")
    print(f"Sharpe của 12 cấu hình confidence: {q['sharpe_median_original']:.2f} -> {q['sharpe_median_pooled']:.2f}, "
          f"tốt lên ở {q['n_improved']}/{int(is_conf.sum())} cấu hình.")

    print("\n[3/3] Vẽ biểu đồ và lưu kết quả")
    fig_dir = BASE_DIR / "figures" / "step33"
    fig_dir.mkdir(parents=True, exist_ok=True)
    files = plot_rate_check(paths, table.reset_index(), placebo_pbo, fig_dir)
    table_file, path_file, report_file = (BASE_DIR / c[k] for k in ("table_path", "path_table_path", "report_path"))
    table.reset_index().round(6).to_csv(table_file, index=False, encoding="utf-8-sig")
    paths.reset_index().to_csv(path_file, index=False, encoding="utf-8-sig")
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for f in (table_file, path_file, report_file, *files):
        print(f"      -> {f}")
    return report
