"""Bước 35: nhãn riêng cho lệnh mua và lệnh bán, kèm rào nới 3 sigma / 1,5 sigma.

4 cấu hình chốt trước trong configs/config.yaml (improve.side_labels), so với TBL cũ trên cùng dữ liệu:
  - AAPL 2012-2022, 36 path (cùng cấu hình CPCV với Bước 15);
  - 30 mã Dow Jones, 5 path mỗi mã (cùng cấu hình với Bước 23), mỗi mã học riêng.
Cấu hình đi tiếp được chọn bằng appraisal ratio của danh mục 30 mã, không phải bằng kết quả AAPL.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src import plotting as pl
from src.cpcv_runner import BASE_DIR, load_config
from src.improve_common import log_trials, old_ticker_paths, out_dir, write_json
from src.improve_eval import Book, best_config, evaluate, make_book, path_sides, print_summary
from src.improve_train import load_predictions, load_source, train_sources
from src.sizing_backtest import load_path_signals
from src.trend_check import REFERENCE

OLD = "tbl_cu"
LABELS = {OLD: "TBL cũ", "b2_both": "Rào 2/1, mua và bán", "b2_long": "Rào 2/1, chỉ mua",
          "b3_both": "Rào 3/1,5, mua và bán", "b3_long": "Rào 3/1,5, chỉ mua"}


def old_sides(cfg: Dict[str, Any], source: str, events: pd.DatetimeIndex) -> np.ndarray:
    """Chiều lệnh đã lưu của TBL cũ (Bước 15 hoặc 23) trên cùng các sự kiện."""
    paths = load_path_signals(cfg) if source == REFERENCE else old_ticker_paths(cfg, source)
    out = [np.sign(df["bet_signal"]).reindex(events) for _, df in paths.groupby("path_id")]
    if any(s.isna().any() for s in out):
        raise ValueError(f"{source}: sự kiện của TBL cũ và Bước 35 không khớp.")
    return np.stack([s.to_numpy(dtype=np.float64) for s in out])


def source_book(cfg: Dict[str, Any], source: str, folder: Path) -> tuple[Book, List[Dict[str, Any]]]:
    s = load_source(cfg, source)
    events, splitter = pd.DatetimeIndex(s["data"].x.index), s["splitter"]
    preds, infos = load_predictions(folder, splitter.get_n_splits())
    sides = {OLD: old_sides(cfg, source, events)}
    sides.update({c: path_sides(df, splitter.path_matrix(), events) for c, df in preds.groupby("config", sort=False)})
    return make_book(cfg, s["bars"], events, sides), infos


def mean_auc(infos: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for c in infos[0]["configs"]:
        out[c] = {k: round(float(np.mean([i["configs"][c][k] for i in infos if i["configs"][c][k] is not None])), 4)
                  for k in ("meta_auc_test", "long_auc_test", "short_auc_test") if infos[0]["configs"][c][k] is not None}
    return out


def plot_configs(panels: Dict[str, Dict[str, Any]], labels: Dict[str, str], step: int, name: str, chosen: Optional[str] = None) -> Path:
    """Sharpe và appraisal ratio của từng cấu hình, kèm trung vị của mốc chọn ngẫu nhiên."""
    pl.apply_style()
    fig, axes = pl.plt.subplots(1, len(panels), figsize=(4.9 * len(panels), 0.62 * len(next(iter(panels.values()))["summary"]) + 1.7), squeeze=False)
    for ax, (title, r) in zip(axes[0], panels.items()):
        s = r["summary"]
        y = np.arange(len(s))[::-1]
        ax.barh(y + 0.19, [v["sharpe"] for v in s.values()], 0.36, color=pl.BLUE, label="Sharpe")
        ax.barh(y - 0.19, [v["appraisal_ratio"] for v in s.values()], 0.36, color=pl.ORANGE, label="Appraisal ratio (đã trừ thị trường)")
        ax.scatter([v["null_appraisal_median"] for v in s.values()], y - 0.19, color=pl.TEXT, marker="|", s=90, lw=1.8, zorder=3,
                   label="Appraisal khi chọn ngẫu nhiên")
        ax.axvline(0, color=pl.GREY, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_yticks(y, [labels[k] + (" *" if k == chosen else "") for k in s])
        ax.set_title(f"{title}\nmua và giữ: Sharpe {pl.vn_number(r['buy_hold_sharpe'])}")
        ax.grid(axis="y", visible=False)
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.05))
    path = pl.figure_dir(BASE_DIR, step) / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=pl.FIG_DPI, bbox_inches="tight")
    pl.plt.close(fig)
    return path


def run_side_labels() -> Dict[str, Any]:
    cfg = load_config()
    imp, tickers = cfg["improve"], list(cfg["dow30"]["tickers"])
    n_perm, metric = int(imp["trend_check"]["n_permutations"]), str(imp["selection_metric"])
    print("[1/4] Huấn luyện các lần chia còn thiếu (4 cấu hình mỗi lần chia)", flush=True)
    folders = train_sources(cfg, [*tickers, REFERENCE])

    print("[2/4] Ghép path", flush=True)
    books, infos = {}, {}
    for s, f in folders.items():
        books[s], infos[s] = source_book(cfg, s, f)
    barriers = {OLD: "b2", **{f"{b}_{m}": b for b in imp["side_labels"]["barriers"] for m in imp["side_labels"]["sides"]}}

    print(f"[3/4] Backtest và so với {n_perm} lượt chọn ngẫu nhiên", flush=True)
    dow = evaluate(cfg, {t: books[t] for t in tickers}, barriers, n_perm)
    aapl = evaluate(cfg, {REFERENCE: books[REFERENCE]}, barriers, max(200, n_perm // 5))
    print_summary(aapl["summary"], LABELS, aapl["buy_hold_sharpe"], "AAPL 2012-2022, trung vị 36 path")
    print_summary(dow["summary"], LABELS, dow["buy_hold_sharpe"], "Danh mục 30 mã, mỗi mã học riêng, trung vị 5 path")
    new = [c for c in barriers if c != OLD]
    chosen = best_config(dow["summary"], new, imp)
    print(f"Cấu hình đi tiếp (appraisal ratio danh mục cao nhất): {LABELS[chosen]}")

    print("[4/4] Lưu kết quả")
    folder = out_dir(cfg, "step35")
    pd.concat([dow["table"], aapl["table"]]).to_csv(folder / "side_labels_paths.csv", index=False, encoding="utf-8-sig")
    log_trials(cfg, 35, dow["daily"][[c for c in dow["daily"] if not c.startswith(OLD)]])
    dow["daily"][[c for c in dow["daily"] if c.startswith(OLD)]].to_parquet(folder / "old_tbl_portfolio_returns.parquet")
    auc = {"dow30": mean_auc([i for t in tickers for i in infos[t]]), "aapl": mean_auc(infos[REFERENCE])}
    report = {"chosen": chosen, "selection_metric": metric, "dow30_portfolio": dow["summary"], "aapl_2012_2022": aapl["summary"],
              "buy_hold_sharpe": {"dow30": dow["buy_hold_sharpe"], "aapl": aapl["buy_hold_sharpe"]}, "auc_test": auc,
              "notes": ["Nhãn 1 khi lệnh có lãi sau phí 5 bps mỗi chiều; trọng số tính theo t1 của đúng chiều lệnh.",
                        "Purge theo t1 muộn nhất của mọi rào và mọi chiều.",
                        "p: so appraisal ratio với chọn ngẫu nhiên cùng số lệnh mua và bán, cùng rào giá."]}
    write_json(folder / "side_labels.json", report)
    fig = plot_configs({"AAPL 2012-2022": aapl, "Danh mục 30 mã": dow}, LABELS, 35, "01_nhan_rieng_va_rao_noi", chosen)
    print(f"    -> {folder}\n    -> {fig}")
    return report
