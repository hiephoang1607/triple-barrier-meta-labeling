"""Bước 17: tạo lợi suất ngày của 24 cấu hình trên từng path CPCV rồi chạy CSCV.

24 cấu hình = 3 loại primary x 4 ngưỡng meta x 2 kiểu bet size, chốt trong configs/config.yaml
TRƯỚC khi xem kết quả. Không thêm bớt cấu hình sau khi xem PBO, vì như vậy PBO mất ý nghĩa.

Lợi suất của mọi cấu hình đều là ngoài mẫu: dự báo ghép từ các lần chia CPCV của Bước 15, dùng
lại đúng bộ feature đã chọn trên train của từng lần chia nên không phải chọn feature lại.

File này không chạy trực tiếp, hãy chạy steps/step17_measure_pbo_cscv.py.
"""

from __future__ import annotations

import json
import os
from itertools import product
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.backtest import run_event_driven_backtest
from src.cpcv_backtest import build_backtest_config, dev_bars
from src.cpcv_pipeline import run_cpcv_split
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
from src.models import avg_active_signals

SIZE_MODES = ("filter", "confidence")


def config_grid(cfg: Dict[str, Any]) -> pd.DataFrame:
    """Danh sách cấu hình đã chốt, mỗi dòng một cấu hình."""
    c = cfg["cscv"]
    bad = set(c["size_modes"]) - set(SIZE_MODES)
    if bad:
        raise ValueError(f"size_modes chỉ hỗ trợ {SIZE_MODES}, không có {sorted(bad)}.")
    rows = [
        {"model": m, "threshold": float(t), "size_mode": s, "config": f"{m}|{float(t):.2f}|{s}"}
        for m, t, s in product(c["model_families"], c["meta_thresholds"], c["size_modes"])
    ]
    return pd.DataFrame(rows)


def true_win_prob(meta_prob: np.ndarray, train_win_rate: np.ndarray) -> np.ndarray:
    """Quy xác suất meta (huấn luyện cân bằng lớp) về tỷ lệ thắng thật."""
    p = np.clip(np.asarray(meta_prob, dtype=np.float64), 1e-6, 1 - 1e-6)
    base = np.clip(np.asarray(train_win_rate, dtype=np.float64), 1e-6, 1 - 1e-6)
    odds = p / (1 - p) * base / (1 - base)
    return odds / (1 + odds)


def confidence_size(
    meta_prob: np.ndarray, train_win_rate: np.ndarray, pt_mult: float, sl_mult: float
) -> np.ndarray:
    """Bet size với mốc 0 là điểm hòa vốn thay vì p = 0,5.

    Công thức gốc cho size 0 tại p = 0,5, đúng khi lãi và lỗ bằng nhau. Ở đây chốt lời 2 sigma
    và cắt lỗ 1 sigma nên hòa vốn tại p = 1/3. Meta được huấn luyện với trọng số cân bằng lớp,
    nên trước hết quy xác suất về tỷ lệ thắng thật: odds_thật = odds_meta * (số thắng / số thua).
    """
    p_true = true_win_prob(meta_prob, train_win_rate)
    breakeven = sl_mult / (pt_mult + sl_mult)
    z = (p_true - breakeven) / np.sqrt(p_true * (1 - p_true))
    return np.clip(2 * norm.cdf(z) - 1, 0.0, 1.0)


def path_config_signal(
    path: pd.DataFrame, threshold: float, size_mode: str, cfg: Dict[str, Any]
) -> pd.DataFrame:
    """Tín hiệu của một cấu hình trên một path (đã trung bình hóa lệnh đồng thời, AFML 10.4)."""
    tb = cfg["triple_barrier"]
    side = path["primary_side"].astype(float)
    size = pd.Series(1.0, index=path.index)
    if size_mode == "confidence":
        size[:] = confidence_size(
            path["meta_prob"], path["meta_train_win_rate"], float(tb["pt_mult"]), float(tb["sl_mult"])
        )
    kept = (path["meta_prob"] >= threshold) & side.ne(0) & size.gt(0)
    signal = pd.Series(0.0, index=path.index)
    if kept.any():
        avg = size[kept]
        if bool(cfg["bet_sizing"]["average_active"]):
            avg = avg_active_signals(avg, t1=path.loc[kept, "t1"])
        signal.loc[kept] = (np.sign(side[kept]) * avg).to_numpy()
    return pd.DataFrame(
        {"bet_signal": signal, "bet_size": signal.abs(), "meta_prob": path["meta_prob"]}
    )


def _predict_family(split_id: int, family: str, features_file: str, out_file: str) -> Dict[str, Any]:
    """Tiến trình con: dự báo test của một lần chia với một loại primary."""
    selected = json.loads(Path(features_file).read_text(encoding="utf-8"))["selected_features"]
    pred, info = run_cpcv_split(
        _WORKER["data"], _WORKER["splitter"], split_id, _WORKER["cfg"],
        selected=selected, model_family=family,
    )
    pred["meta_train_win_rate"] = info["meta_train_win_rate"]
    pred.to_parquet(f"{out_file}.tmp", engine="pyarrow", compression="snappy")
    os.replace(f"{out_file}.tmp", out_file)
    return {"split_id": split_id, "family": family}


def load_family_path(splitter: Any, path_id: int, family: str, pred_dir: str | Path) -> pd.DataFrame:
    """Ghép dự báo test của một loại primary thành một path phủ đúng một lần mọi sự kiện."""
    parts = []
    for g, s in enumerate(splitter.path_matrix()[path_id]):
        df = pd.read_parquet(Path(pred_dir) / f"split_{s:04d}_{family}.parquet")
        parts.append(df[df["group_id"] == g])
    path = pd.concat(parts)
    if not path.index.equals(splitter.t1.index):
        raise ValueError(f"Path {path_id} ({family}) không phủ đúng một lần mọi sự kiện.")
    return path


def _path_returns(path_id: int, pred_dir: str, start: str) -> Dict[str, Any]:
    """Tiến trình con: lợi suất ngày của mọi cấu hình trên một path."""
    cfg, splitter = _WORKER["cfg"], _WORKER["splitter"]
    bars = dev_bars(pd.read_parquet(BASE_DIR / cfg["data"]["volatility_path"]), cfg)
    bars = bars[bars.index >= pd.Timestamp(start)]
    config = build_backtest_config(cfg)
    vol_col = str(cfg["triple_barrier"]["vol_col"])
    returns, trades = {}, {}
    grid = config_grid(cfg)
    for family, sub in grid.groupby("model", sort=False):
        path = load_family_path(splitter, path_id, family, pred_dir)
        for c in sub.itertuples():
            sig = path_config_signal(path, c.threshold, c.size_mode, cfg)
            daily, tr = run_event_driven_backtest(bars, sig, config, vol_col=vol_col)
            returns[c.config] = daily["strategy_ret"]
            trades[c.config] = int(len(tr))
    return {"path_id": path_id, "returns": pd.DataFrame(returns)[list(grid["config"])], "trades": trades}


def run_cscv_step(mode: str) -> Dict[str, Any]:
    cfg = load_config()
    c, d = cfg["cscv"], cfg["data"]
    grid = config_grid(cfg)
    data = load_data(cfg)
    splitter = splitter_for(data, cfg, mode)
    fp, jobs = run_fingerprint(cfg, mode), resolve_jobs(cfg)
    cpcv_dir = BASE_DIR / d["cpcv_dir"] / f"{mode}_{fp}"
    n_splits = splitter.get_n_splits()
    missing = [s for s in range(n_splits) if not (cpcv_dir / f"split_{s:04d}.json").exists()]
    if missing:
        raise FileNotFoundError(
            f"Thiếu kết quả của {len(missing)}/{n_splits} lần chia trong {cpcv_dir}. "
            "Chạy steps/step15_run_cpcv_36_paths.py trước."
        )
    print(f"[1/4] {len(grid)} cấu hình đã chốt: primary {c['model_families']}, "
          f"ngưỡng meta {c['meta_thresholds']}, bet size {c['size_modes']}")

    pred_dir = BASE_DIR / d["cscv_dir"] / f"{mode}_{fp}"
    pred_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (s, f, str(cpcv_dir / f"split_{s:04d}.json"), str(pred_dir / f"split_{s:04d}_{f}.parquet"))
        for s in range(n_splits) for f in c["model_families"]
        if not (pred_dir / f"split_{s:04d}_{f}.parquet").exists()
    ]
    total = n_splits * len(c["model_families"])
    print(f"[2/4] Dự báo theo từng loại primary: {len(tasks)}/{total} việc "
          f"({total - len(tasks)} đã có), {jobs} tiến trình", flush=True)
    for i, _ in enumerate(run_in_pool(_predict_family, tasks, mode, jobs), 1):
        if i % 30 == 0 or i == len(tasks):
            print(f"      {i}/{len(tasks)}", flush=True)

    # Ensemble là cấu hình của Bước 15, nên dự báo phải trùng với kết quả đã lưu ở đó
    max_diff = None
    if "ensemble" in c["model_families"]:
        max_diff = max(
            float((pd.read_parquet(pred_dir / f"split_{s:04d}_ensemble.parquet")["meta_prob"]
                   - pd.read_parquet(cpcv_dir / f"split_{s:04d}.parquet")["meta_prob"]).abs().max())
            for s in range(n_splits)
        )
        note = "khớp" if max_diff < 1e-6 else "CẢNH BÁO: lệch, có thể do khác phiên bản thư viện"
        print(f"      Đối chiếu ensemble với Bước 15: lệch tối đa {max_diff:.1e} ({note})")

    n_paths = splitter.n_paths
    print(f"[3/4] Backtest {len(grid)} cấu hình x {n_paths} paths và chạy CSCV", flush=True)
    # Bắt đầu từ sự kiện đầu tiên: trước đó không cấu hình nào giao dịch, các khối sẽ rỗng
    start = str(splitter.t1.index[0])
    out = sorted(
        run_in_pool(_path_returns, [(p, str(pred_dir), start) for p in range(n_paths)], mode, jobs),
        key=lambda r: r["path_id"],
    )
    results = [run_cscv(r["returns"], int(c["n_blocks"])) for r in out]
    path_rows = pd.DataFrame([{"path_id": r["path_id"], **res.summary()} for r, res in zip(out, results)])
    path_rows = path_rows.set_index("path_id")

    ann = np.sqrt(float(cfg["backtest"]["annualization_factor"]))
    sharpe = pd.DataFrame(
        [(r["returns"].mean() / r["returns"].std().replace(0, np.nan)).fillna(0.0) * ann for r in out]
    )
    picks = np.concatenate([res.selected for res in results])
    table = grid.set_index("config")
    table["sharpe_median"] = sharpe.median()
    table["sharpe_p05"] = sharpe.quantile(0.05)
    table["sharpe_p95"] = sharpe.quantile(0.95)
    table["trades_median"] = pd.DataFrame([r["trades"] for r in out]).median()
    table["selected_share"] = np.bincount(picks, minlength=len(grid)) / len(picks)
    corr = np.mean([
        r["returns"].corr().to_numpy()[np.triu_indices(len(grid), 1)] for r in out
    ])

    # Tỷ số None nghĩa là vô cực (Sharpe test của cấu hình được chọn thường <= 0)
    ratio = path_rows["overfitting_ratio"].astype(float).fillna(np.inf)
    ratio_median = float(ratio.median())
    days = len(out[0]["returns"])
    report = {
        "mode": mode, "fingerprint": fp, "n_configs": len(grid), "n_blocks": int(c["n_blocks"]),
        "n_combinations": int(path_rows["n_combinations"].iloc[0]), "n_paths": n_paths,
        "trading_days": days,
        "pbo": {k: round(float(v), 4) for k, v in {
            "median": path_rows["pbo"].median(), "mean": path_rows["pbo"].mean(),
            "min": path_rows["pbo"].min(), "max": path_rows["pbo"].max()}.items()},
        "paths_with_pbo_below_5pct": int((path_rows["pbo"] < 0.05).sum()),
        "paths_with_pbo_at_least_50pct": int((path_rows["pbo"] >= 0.5).sum()),
        "overfitting_ratio_median": round(ratio_median, 4) if np.isfinite(ratio_median) else None,
        "paths_with_ratio_below_1_05": int((ratio < 1.05).sum()),
        "sharpe_train_median": round(float(path_rows["sharpe_train_median"].median()), 4),
        "sharpe_test_median": round(float(path_rows["sharpe_test_median"].median()), 4),
        "prob_loss_median": round(float(path_rows["prob_loss"].median()), 4),
        "mean_config_correlation": round(float(corr), 4),
        "ensemble_max_diff_vs_step15": max_diff,
        "notes": [
            "Overfitting ratio = trung vị của Sharpe train / Sharpe test của cấu hình được chọn. "
            "Đề không định nghĩa tỷ số này.",
            "PBO chỉ đo rủi ro khi chọn giữa các cấu hình trong danh sách, không tính các phiên bản "
            "pipeline và siêu tham số đã thử trước đó.",
            "Các path dùng chung dữ liệu nên không phải quan sát độc lập.",
        ],
        "paths": path_rows.reset_index().to_dict(orient="records"),
    }

    print("\n" + "-" * 74)
    print(f"{'Cấu hình':<26} | {'Sharpe':>7} | {'5%':>6} | {'95%':>6} | {'Số lệnh':>7} | {'Được chọn':>9}")
    print("-" * 74)
    for name, r in table.sort_values("sharpe_median", ascending=False).iterrows():
        print(f"{name:<26} | {r['sharpe_median']:>7.2f} | {r['sharpe_p05']:>6.2f} | "
              f"{r['sharpe_p95']:>6.2f} | {r['trades_median']:>7.0f} | {r['selected_share']:>9.1%}")
    print("-" * 74)
    p = report["pbo"]
    shown = f"{ratio_median:.2f}" if np.isfinite(ratio_median) else "vô cực"
    print(f"PBO trung vị {p['median']:.1%} (từ {p['min']:.1%} đến {p['max']:.1%} giữa các path) | "
          f"mục tiêu < 5%")
    print(f"Overfitting ratio trung vị {shown} | mục tiêu < 1.05")
    print(f"Sharpe cấu hình được chọn: train {report['sharpe_train_median']:.2f} -> "
          f"test {report['sharpe_test_median']:.2f}")

    print("\n[4/4] Lưu kết quả")
    config_file = BASE_DIR / d["cscv_config_table_path"]
    table.reset_index().to_csv(config_file, index=False, encoding="utf-8-sig")
    report_file = BASE_DIR / d["cscv_report_path"]
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    # Giữ logit của từng tổ hợp để vẽ phân phối PBO ở bước báo cáo
    pd.DataFrame({f"path_{r['path_id']}": res.logit for r, res in zip(out, results)}).to_parquet(
        pred_dir / "logits.parquet", engine="pyarrow", compression="snappy"
    )
    print(f"      -> Bảng cấu hình: {config_file}")
    print(f"      -> Báo cáo      : {report_file}")
    return report
