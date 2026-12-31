"""Bước 24 (2.5): tổng hợp CPCV của 30 mã Dow 30, so với AAPL và với mua và giữ.

Chỉ đọc hai file đã lưu của Bước 23 (giai đoạn phát triển, đến hết 2022), không huấn luyện và không
backtest lại. Giai đoạn 2023-2025 vẫn khóa: bước này không đọc bất kỳ file OOS nào.
File này không chạy trực tiếp, hãy chạy steps/step24_report_dow30.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from src import plotting as pl
from src.cpcv_runner import BASE_DIR, load_config
from src.dow30 import REFERENCE

DEV_END = "2022-12-31"


def _load(cfg: Dict[str, Any]) -> Dict[str, Any]:
    d = cfg["dow30"]
    files = {"paths": BASE_DIR / d["path_table_path"], "report": BASE_DIR / d["cpcv_report_path"]}
    for f in files.values():
        if not f.exists():
            raise FileNotFoundError(f"Không tìm thấy {f}. Vui lòng chạy steps/step23_run_dow30_cpcv.py trước.")
    paths = pd.read_csv(files["paths"])
    report = json.loads(files["report"].read_text(encoding="utf-8"))
    tickers = report["tickers"]
    if set(paths["ticker"]) != set(tickers) or set(tickers) != set(d["tickers"]):
        raise RuntimeError("Danh sách mã trong bảng path, báo cáo và config.yaml không khớp. "
                           "Chạy lại steps/step23_run_dow30_cpcv.py.")
    for t, g in paths.groupby("ticker"):
        r = tickers[t]
        if len(g) != r["n_paths"] or abs(g["sharpe"].median() - r["summary"]["sharpe"]["median"]) > 1e-3:
            raise RuntimeError(f"{t}: bảng path và báo cáo không cùng một lần chạy. "
                               "Chạy lại steps/step23_run_dow30_cpcv.py.")
        if r["period"]["end"] > DEV_END:
            raise RuntimeError(f"{t}: kết quả lấn sang giai đoạn OOS đã khóa ({r['period']['end']}).")
    return {"paths": paths, "report": report}


def ticker_table(r: Dict[str, Any]) -> pd.DataFrame:
    """Mỗi dòng một mã, xếp theo Sharpe trung vị giảm dần. PnL trước phí = PnL sau phí + chi phí."""
    p = r["paths"].assign(gross_pnl=lambda x: x["net_pnl"] + x["total_costs"])
    g = p.groupby("ticker")
    out = pd.DataFrame({
        "sharpe_median": g["sharpe"].median(), "sharpe_min": g["sharpe"].min(),
        "sharpe_max": g["sharpe"].max(), "max_drawdown_median": g["max_drawdown"].median(),
        "gross_pnl_median": g["gross_pnl"].median(), "costs_median": g["total_costs"].median(),
        "net_pnl_median": g["net_pnl"].median(),
    })
    info = r["report"]["tickers"]
    out["buy_and_hold_sharpe"] = [info[t]["buy_and_hold"]["annualized_sharpe"] for t in out.index]
    out["paths_beating_buy_and_hold"] = [info[t]["paths_beating_buy_and_hold"] for t in out.index]
    out["primary_auc"] = [info[t]["primary_auc_test_mean"] for t in out.index]
    out["meta_auc"] = [info[t]["meta_auc_test_mean"] for t in out.index]
    return out.sort_values("sharpe_median", ascending=False)


def _share_positive(x: pd.Series) -> Dict[str, Any]:
    """Số mã dương và kiểm định dấu một phía: có nhiều hơn một nửa số mã dương không?"""
    k, n = int((x > 0).sum()), len(x)
    return {"positive": k, "n": n, "share": round(k / n, 4),
            "sign_test_p_greater": round(float(binomtest(k, n, 0.5, alternative="greater").pvalue), 4)}


def build_summary(r: Dict[str, Any]) -> Dict[str, Any]:
    t, p = ticker_table(r), r["paths"]
    ref, others = t.loc[REFERENCE], t.drop(index=REFERENCE)
    q = t["sharpe_median"].quantile([0.25, 0.5, 0.75])
    beats = t.index[t["sharpe_median"] > t["buy_and_hold_sharpe"]]
    return {
        "period_end": max(v["period"]["end"] for v in r["report"]["tickers"].values()),
        "n_tickers": len(t), "n_paths": len(p),
        "ticker_median_sharpe": {
            "median": round(q[0.5], 4), "q25": round(q[0.25], 4), "q75": round(q[0.75], 4),
            "best": t.index[0], "worst": t.index[-1]},
        "net_sharpe_positive": _share_positive(t["sharpe_median"]),
        "net_sharpe_positive_excluding_reference": _share_positive(others["sharpe_median"]),
        "gross_pnl_positive": _share_positive(t["gross_pnl_median"]),
        "reference": {
            "ticker": REFERENCE, "sharpe_median": round(ref["sharpe_median"], 4),
            "rank": int(t.index.get_loc(REFERENCE)) + 1,
            "others_median": round(others["sharpe_median"].median(), 4)},
        "buy_and_hold": {
            "sharpe_median": round(t["buy_and_hold_sharpe"].median(), 4),
            "tickers_beating": list(beats),
            "paths_beating": int(t["paths_beating_buy_and_hold"].sum())},
        "paths_sharpe_negative": int((p["sharpe"] < 0).sum()),
        "pnl_median_of_tickers": {
            k: round(t[f"{k}_median"].median(), 2) for k in ("gross_pnl", "costs", "net_pnl")},
        "auc_mean_of_tickers": {
            "primary": round(t["primary_auc"].mean(), 4), "meta": round(t["meta_auc"].mean(), 4)},
        "tickers": {k: {c: round(float(v), 4) for c, v in row.items()} for k, row in t.iterrows()},
        "notes": [
            "Các mã Dow 30 biến động cùng nhau và 5 path của một mã dùng chung dữ liệu, nên kiểm định "
            "dấu (giả định các mã độc lập) chỉ để tham khảo.",
            "Danh sách Dow 30 hiện tại, nên kết quả có survivorship bias, thường theo hướng lạc quan.",
            "Siêu tham số lấy từ AAPL, không tune riêng cho từng mã.",
            "Chọn riêng mã có Sharpe cao nhất sau khi đã xem kết quả là một dạng overfitting.",
        ],
    }


def _ticker_axis(ax, t: pd.DataFrame) -> np.ndarray:
    """Trục dọc 30 mã, mã tốt nhất ở trên cùng, tên AAPL in đậm."""
    y = np.arange(len(t))[::-1]
    ax.set_yticks(y, t.index)
    for label in ax.get_yticklabels():
        if label.get_text() == REFERENCE:
            label.set(fontweight="bold", color=pl.TEXT)
    ax.set_ylim(-1.4, len(t) - 0.3)
    ax.xaxis.set_major_locator(pl.plt.MultipleLocator(0.5))
    ax.axvline(0, color=pl.TEXT, linewidth=1.0)
    ax.xaxis.set_major_formatter(lambda v, _: pl.vn_number(v, 1).replace("-", "−"))
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    return y


def plot_report(r: Dict[str, Any], s: Dict[str, Any], out_dir: Optional[Path] = None) -> List[Path]:
    pl.apply_style()
    pl.plt.rcParams["axes.axisbelow"] = True
    out_dir = out_dir or pl.figure_dir(BASE_DIR, 24)
    t = ticker_table(r)
    pos, n = s["net_sharpe_positive"]["positive"], s["n_tickers"]
    files = []

    # 1. Boxplot: hộp là 25-75%, râu là path thấp nhất và cao nhất. Mỗi mã chỉ có 5 path nên vẽ cả điểm.
    fig, ax = pl.plt.subplots(figsize=(7.2, 8.0))
    y = _ticker_axis(ax, t)
    colors = [pl.BLUE if k == REFERENCE else pl.GREY for k in t.index]
    q1, q3 = (r["paths"].groupby("ticker")["sharpe"].quantile(v)[t.index] for v in (0.25, 0.75))
    ax.barh(y, q3 - q1, left=q1, height=0.62, color=colors, alpha=0.35)
    ax.hlines(y, t["sharpe_min"], t["sharpe_max"], color=colors, linewidth=1.0)
    for k, yy, color in zip(t.index, y, colors):
        v = r["paths"].loc[r["paths"]["ticker"] == k, "sharpe"]
        ax.scatter(v, np.full(len(v), yy), s=13, color=color, zorder=3, linewidth=0)
    ax.vlines(t["sharpe_median"], y - 0.31, y + 0.31, color=pl.TEXT, linewidth=1.8, zorder=4)
    med = s["ticker_median_sharpe"]["median"]
    ax.axvline(med, color=pl.ORANGE, linewidth=1.3, linestyle="--")
    ax.text(med - 0.03, -1.0, f"Trung vị {n} mã: {pl.vn_number(med).replace('-', '−')}", ha="right",
            fontsize=8.5, color=pl.TEXT)
    ax.set(title=f"Chỉ {pos}/{n} mã có Sharpe trung vị dương, AAPL đứng thứ {s['reference']['rank']}",
           xlabel="Sharpe năm sau phí, giai đoạn 2017–2022. Mỗi điểm là một path CPCV, vạch đen là trung vị")
    files.append(pl.save_fig(fig, out_dir, "01_boxplot_sharpe_theo_ma"))

    # 2. Chiến lược (trung vị 5 path) so với mua và giữ trên cùng mã, cùng khoảng thời gian
    fig, ax = pl.plt.subplots(figsize=(7.2, 8.0))
    y = _ticker_axis(ax, t)
    ax.hlines(y, t["sharpe_median"], t["buy_and_hold_sharpe"], color="#cccccc", linewidth=1.6)
    ax.scatter(t["sharpe_median"], y, s=38, color=pl.BLUE, zorder=3, label="Chiến lược TBL (trung vị 5 path)")
    ax.scatter(t["buy_and_hold_sharpe"], y, s=38, color=pl.ORANGE, marker="D", zorder=3,
               label="Mua và giữ chính mã đó")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2)
    lost = n - len(s["buy_and_hold"]["tickers_beating"])
    ax.set(title=f"Chiến lược thua mua và giữ ở {lost}/{n} mã",
           xlabel="Sharpe năm sau phí, giai đoạn 2017–2022")
    files.append(pl.save_fig(fig, out_dir, "02_so_voi_mua_va_giu"))
    return files


def run_dow30_report() -> Dict[str, Any]:
    cfg = load_config()
    print("[1/3] Đọc kết quả đã lưu của Bước 23")
    r = _load(cfg)
    s = build_summary(r)

    print("[2/3] Vẽ biểu đồ")
    for f in plot_report(r, s):
        print(f"      -> {f}")

    print("[3/3] Lưu số liệu tổng hợp")
    out = BASE_DIR / cfg["dow30"]["summary_path"]
    out.write_text(json.dumps(s, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"      -> {out}")

    m, net, gross, ref, bh = (s["ticker_median_sharpe"], s["net_sharpe_positive"], s["gross_pnl_positive"],
                              s["reference"], s["buy_and_hold"])
    pnl, auc = s["pnl_median_of_tickers"], s["auc_mean_of_tickers"]
    print("\n" + "-" * 74)
    print(f"Sharpe trung vị của {s['n_tickers']} mã : {m['median']:.2f} (25-75%: {m['q25']:.2f} đến {m['q75']:.2f}), "
          f"mua và giữ {bh['sharpe_median']:.2f}")
    print(f"Mã có Sharpe > 0 sau phí : {net['positive']}/{net['n']} (kiểm định dấu p = {net['sign_test_p_greater']:.2f})")
    print(f"Mã có lãi trước phí      : {gross['positive']}/{gross['n']} (kiểm định dấu p = {gross['sign_test_p_greater']:.2f})")
    print(f"{ref['ticker']}                     : {ref['sharpe_median']:.2f}, hạng {ref['rank']}/{s['n_tickers']}; "
          f"trung vị các mã còn lại {ref['others_median']:.2f}")
    print(f"Hơn mua và giữ           : {', '.join(bh['tickers_beating']) or 'không mã nào'} "
          f"({bh['paths_beating']}/{s['n_paths']} path)")
    print(f"PnL trung vị một mã      : trước phí ${pnl['gross_pnl']:,.0f}, chi phí ${pnl['costs']:,.0f}, "
          f"sau phí ${pnl['net_pnl']:,.0f}")
    print(f"AUC trung bình           : sơ cấp {auc['primary']:.3f}, meta {auc['meta']:.3f} (0,5 = đoán ngẫu nhiên)")
    print("-" * 74)
    return s
