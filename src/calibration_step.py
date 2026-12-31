"""Bước 37: ổn định ngưỡng meta và hiệu chỉnh xác suất meta.

Dùng lại dự báo của mô hình đã chọn ở Bước 36, không huấn luyện lại. Bốn cách ra quyết định, chốt trước:
  - walk_forward: cách cũ của Project 3, trung vị các ngưỡng tối ưu Sharpe qua các fold;
  - fold_mean   : trung bình ngưỡng tối ưu của từng fold trong train;
  - platt       : hồi quy logistic trên log-odds của xác suất meta;
  - isotonic    : hàm bậc thang đơn điệu.
Hai cách cuối không có ngưỡng để tối ưu: vào lệnh khi xác suất đã hiệu chỉnh vượt điểm hòa vốn, tính từ lãi và
lỗ trung bình sau phí của train. Mọi hàm hiệu chỉnh chỉ học từ dự báo OOF bên trong train của từng lần chia.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src import plotting as pl
from src.cpcv_runner import BASE_DIR, load_config
from src.improve_common import log_trials, out_dir, write_json
from src.improve_eval import best_config, evaluate, print_summary
from src.models import optimize_meta_threshold
from src.pooled_step import load_pool, load_pool_split, pool_folder, pooled_sides, ticker_books
from src.side_label_step import plot_configs

LABELS = {"walk_forward": "Ngưỡng walk-forward (cũ)", "fold_mean": "Ngưỡng trung bình các fold",
          "platt": "Platt, điểm hòa vốn", "isotonic": "Isotonic, điểm hòa vốn"}


def _logit(p: pd.Series) -> np.ndarray:
    q = np.clip(p.to_numpy(dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(q / (1 - q)).reshape(-1, 1)


def calibrate(method: str, oof: pd.DataFrame, prob: pd.Series) -> np.ndarray:
    """Xác suất đã hiệu chỉnh của prob, học từ dự báo OOF của train."""
    y, w = oof["label"].to_numpy(), oof["meta_weight"].to_numpy()
    if method == "platt":
        return LogisticRegression(C=1e6).fit(_logit(oof["meta_prob"]), y, sample_weight=w).predict_proba(_logit(prob))[:, 1]
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(oof["meta_prob"], y, sample_weight=w)
    return iso.predict(prob.to_numpy())


def breakeven(oof: pd.DataFrame, side: pd.Series) -> np.ndarray:
    """Xác suất hòa vốn sau phí của từng chiều: lỗ trung bình / (lãi trung bình + lỗ trung bình), đơn vị volatility."""
    r, out = oof["net_ret"] / oof["vol"], {}
    for s in (1, -1):
        x = r[oof["side"] == s]
        if (x > 0).any() and (x <= 0).any():
            win, loss = x[x > 0].mean(), -x[x <= 0].mean()
            out[s] = loss / (win + loss)
    return side.map(out).fillna(1.0).to_numpy()


def fold_mean_threshold(oof: pd.DataFrame, mm: Dict[str, Any]) -> float:
    kw = dict(metric=str(mm["threshold_metric"]), min_threshold=float(mm["min_threshold"]), max_threshold=float(mm["max_threshold"]),
              n_grid=int(mm["threshold_grid_size"]), min_trades_ratio=float(mm["min_trades_ratio"]))
    return float(np.mean([optimize_meta_threshold(y_true=f["label"], meta_prob=f["meta_prob"], trade_returns=f["net_ret"], **kw)["best_threshold"]
                          for _, f in oof.groupby("cv_fold")]))


def decide_split(pred: pd.DataFrame, oof: pd.DataFrame, methods: List[str], mm: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Quyết định vào lệnh của từng cách trên test của một lần chia, và ngưỡng quy về thang xác suất gốc."""
    oof = oof[oof["cv_fold"] >= 0]
    out = pred.copy()
    out["breakeven"] = breakeven(oof, pred["side"])
    thresholds = {}
    for m in methods:
        if m in ("walk_forward", "fold_mean"):
            thr = float(pred["meta_threshold"].iloc[0]) if m == "walk_forward" else fold_mean_threshold(oof, mm)
            out[f"keep_{m}"], thresholds[m] = pred["meta_prob"] >= thr, thr
        else:
            out[f"prob_{m}"] = calibrate(m, oof, pred["meta_prob"])
            out[f"keep_{m}"] = out[f"prob_{m}"] > out["breakeven"]
            grid = pd.Series(np.linspace(0.2, 0.8, 601))
            above = calibrate(m, oof, grid) > breakeven(oof, pd.Series(1, index=grid.index))
            thresholds[m] = float(grid[above].min()) if above.any() else np.nan
    return out, thresholds


def reliability(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Xác suất trung bình và tỷ lệ thắng thật trong các nhóm có số lệnh bằng nhau."""
    q = pd.qcut(pd.Series(p).rank(method="first"), n_bins, labels=False)
    return pd.DataFrame({"p": p, "y": y}).groupby(q).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))


def probability_quality(d: pd.DataFrame, col: str) -> Dict[str, float]:
    y, p = d["label"].to_numpy(), d[col].to_numpy()
    rel = reliability(y, p)
    return {"brier": round(float(np.mean((p - y) ** 2)), 5), "mean_prob": round(float(p.mean()), 4), "win_rate": round(float(y.mean()), 4),
            "calibration_error": round(float(np.average((rel["p"] - rel["y"]).abs(), weights=rel["n"])), 4)}


def plot_reliability(tables: Dict[str, pd.DataFrame], thresholds: pd.DataFrame) -> Any:
    pl.apply_style()
    fig, (a, b) = pl.plt.subplots(1, 2, figsize=(9.0, 3.8))
    lo, hi = min(t[["p", "y"]].min().min() for t in tables.values()), max(t[["p", "y"]].max().max() for t in tables.values())
    a.plot([lo, hi], [lo, hi], color=pl.GREY, lw=1, ls="--", label="Hiệu chỉnh hoàn hảo")
    for (name, t), color, marker in zip(tables.items(), (pl.ORANGE, pl.BLUE, pl.AQUA), "osd"):
        a.plot(t["p"], t["y"], marker=marker, ms=4, lw=1.4, color=color, label=name)
    a.set_xlabel("Xác suất dự báo")
    a.set_ylabel("Tỷ lệ thắng thật trên test")
    a.set_title("Xác suất meta trước và sau hiệu chỉnh")
    a.legend(fontsize=7.5)
    y = np.arange(thresholds.shape[1])[::-1]
    for col, yy in zip(thresholds, y):
        v = thresholds[col].dropna()
        b.scatter(v, np.full(len(v), yy), s=26, color=pl.BLUE, alpha=0.5, linewidth=0)
        b.scatter([v.median()], [yy], marker="|", s=240, color=pl.ORANGE, lw=2.2)
    b.set_yticks(y, [LABELS[c] for c in thresholds])
    b.set_ylim(-0.6, len(y) - 0.4)
    b.set_xlabel("Ngưỡng, theo thang xác suất meta gốc")
    b.set_title("Ngưỡng ở 15 lần chia (vạch cam: trung vị)")
    return pl.save_fig(fig, pl.figure_dir(BASE_DIR, 37), "02_hieu_chinh_va_nguong")


def run_calibration() -> Dict[str, Any]:
    cfg = load_config()
    imp, n_perm, methods = cfg["improve"], int(cfg["improve"]["trend_check"]["n_permutations"]), list(cfg["improve"]["calibration"]["methods"])
    file = out_dir(cfg, "step36") / "pooled.json"
    if not file.exists():
        raise FileNotFoundError("Chưa có kết quả Bước 36. Vui lòng chạy steps/step36_train_pooled_dow30.py trước.")
    prev = json.loads(file.read_text(encoding="utf-8"))
    barrier, mode = prev["labels"].split("_")
    feature_set = prev["chosen"].removeprefix("pooled_")
    print("[1/4] Nạp dự báo của Bước 36", flush=True)
    pool = load_pool(cfg, barrier)
    preds, oofs, _ = load_pool_split(pool_folder(cfg, barrier, mode, pool), feature_set, pool["splitter"].get_n_splits())

    print("[2/4] Hiệu chỉnh và đặt ngưỡng trong từng lần chia", flush=True)
    parts, thr = [], {}
    for s, pred in preds.groupby("split_id"):
        d, thr[int(s)] = decide_split(pred, oofs[oofs["split_id"] == s], methods, cfg["meta_model"])
        parts.append(d)
    decisions = pd.concat(parts)
    thresholds = pd.DataFrame.from_dict(thr, orient="index")[methods]
    ok = decisions[decisions["usable"]]
    quality = {"Gốc": probability_quality(ok, "meta_prob"), "Platt": probability_quality(ok, "prob_platt"),
               "Isotonic": probability_quality(ok, "prob_isotonic")}
    base_rate = ok["split_id"].map(oofs.groupby("split_id")["label"].mean())
    quality["Hằng số (tỷ lệ thắng của train)"] = {"brier": round(float(np.mean((base_rate - ok["label"]) ** 2)), 5)}

    print(f"[3/4] Backtest và so với {n_perm} lượt chọn ngẫu nhiên", flush=True)
    sides = {m: pooled_sides(pool, decisions.assign(meta_prob=decisions[f"keep_{m}"].astype(float), meta_threshold=0.5)) for m in methods}
    res = evaluate(cfg, ticker_books(cfg, pool, sides), {m: barrier for m in methods}, n_perm)
    print_summary(res["summary"], LABELS, res["buy_hold_sharpe"], "Danh mục 30 mã, trung vị 5 path")
    for m in methods:
        print(f"{LABELS[m]}: ngưỡng trung vị {thresholds[m].median():.3f}, độ lệch chuẩn {thresholds[m].std():.3f}, "
              f"vào {res['summary'][m]['kept_share']:.0%} số sự kiện")
    for k, v in quality.items():
        print(f"{k}: Brier {v['brier']:.4f}" + (f", sai số hiệu chỉnh {v['calibration_error']:.3f}" if "calibration_error" in v else ""))
    chosen = best_config(res["summary"], methods, imp)
    print(f"Cấu hình đi tiếp: {LABELS[chosen]}")

    print("[4/4] Lưu kết quả")
    out = out_dir(cfg, "step37")
    res["table"].to_csv(out / "calibration_paths.csv", index=False, encoding="utf-8-sig")
    thresholds.rename_axis("split_id").to_csv(out / "thresholds.csv", encoding="utf-8-sig")
    decisions.to_parquet(out / "decisions.parquet")
    log_trials(cfg, 37, res["daily"], {"duplicate_of_step36": "walk_forward"})
    report = {"chosen": chosen, "labels": prev["labels"], "features": feature_set, "dow30_portfolio": res["summary"], "buy_hold_sharpe": res["buy_hold_sharpe"],
              "thresholds": {m: {"median": float(thresholds[m].median()), "std": float(thresholds[m].std()), "splits_without_threshold": int(thresholds[m].isna().sum())} for m in methods},
              "probability_quality_test": quality, "breakeven_median": float(decisions["breakeven"].median()),
              "notes": ["Hiệu chỉnh chỉ học từ dự báo OOF bên trong train.", "walk_forward trùng với cấu hình đã chọn ở Bước 36, không tính là lần thử mới."]}
    write_json(out / "calibration.json", report)
    figs = [plot_configs({"Danh mục 30 mã": res}, LABELS, 37, "01_cach_dat_nguong", chosen),
            plot_reliability({k: reliability(ok["label"].to_numpy(), ok[c].to_numpy()) for k, c in
                              (("Gốc", "meta_prob"), ("Platt", "prob_platt"), ("Isotonic", "prob_isotonic"))}, thresholds)]
    print(f"    -> {out}")
    for f in figs:
        print(f"    -> {f}")
    return report
