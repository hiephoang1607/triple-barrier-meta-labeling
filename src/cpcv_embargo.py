"""Bước 18: độ nhạy của kết quả CPCV với độ dài embargo.

Nếu embargo ngắn để lọt thông tin từ test sang train, kéo dài embargo sẽ làm điểm số giảm rõ.
Nhưng embargo dài hơn cũng bỏ bớt vài mẫu train, và chỉ riêng việc đó đã làm kết quả dao động.
Vì vậy có thêm phần đối chứng: bỏ ngẫu nhiên đúng số mẫu đó, lặp lại nhiều lần. Ảnh hưởng của
embargo chỉ đáng kể khi nằm ngoài khoảng 5-95% của đối chứng.

Đối chứng dùng lại feature đã chọn ở bản embargo gốc, nên được so với bản embargo dài cũng giữ
nguyên feature đó. File này không chạy trực tiếp, hãy chạy steps/step18_compare_embargo.py.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.cpcv import CombinatorialPurgedCV
from src.cpcv_backtest import backtest_paths, dev_bars
from src.cpcv_pipeline import assemble_path_signals, run_cpcv_split
from src.cpcv_runner import (
    _WORKER,
    BASE_DIR,
    load_config,
    load_data,
    resolve_jobs,
    run_cpcv,
    run_fingerprint,
    run_in_pool,
    splitter_for,
)

METRICS = ("primary_auc_test", "meta_auc_test")


class RandomDropSplitter:
    """Bộ chia gốc, nhưng bỏ thêm ngẫu nhiên `n_drop` mẫu khỏi train."""

    def __init__(self, base: CombinatorialPurgedCV, n_drop: int, seed: List[int]) -> None:
        self.base, self.n_drop, self.seed = base, int(n_drop), seed
        self.group_ids, self.test_combinations = base.group_ids, base.test_combinations

    def split_indices(self, split_id: int):
        train, test = self.base.split_indices(split_id)
        keep = np.random.default_rng(self.seed).permutation(len(train))[self.n_drop:]
        return train[np.sort(keep)], test


def dropped_by_embargo(base: CombinatorialPurgedCV, longer: CombinatorialPurgedCV) -> List[int]:
    """Số mẫu train mỗi lần chia mất thêm khi kéo dài embargo."""
    out = []
    for s in range(base.get_n_splits()):
        (tr_a, te_a), (tr_b, te_b) = base.split_indices(s), longer.split_indices(s)
        if not (np.array_equal(te_a, te_b) and np.isin(tr_b, tr_a).all()):
            raise RuntimeError("Hai bộ chia phải có cùng tập test, và train dài hơn phải chứa train kia.")
        out.append(len(tr_a) - len(tr_b))
    return out


def _run_variant(
    split_id: int, variant: str, n_drop: int, embargo_days: int, features_file: str, stem: str
) -> Dict[str, Any]:
    """Tiến trình con: học lại một lần chia, giữ nguyên feature của bản embargo gốc."""
    cfg, data = _WORKER["cfg"], _WORKER["data"]
    selected = json.loads(Path(features_file).read_text(encoding="utf-8"))["selected_features"]
    if variant == "embargo":
        splitter: Any = splitter_for(data, load_config(embargo_days), cfg["embargo_sensitivity"]["mode"])
    else:
        seed = [int(cfg["cpcv"]["random_state"]), split_id, int(variant.split("_")[1])]
        splitter = RandomDropSplitter(_WORKER["splitter"], n_drop, seed)
    pred, info = run_cpcv_split(data, splitter, split_id, cfg, selected=selected)
    # JSON ghi sau cùng, nên có JSON nghĩa là việc này đã xong
    pred.to_parquet(f"{stem}.parquet.tmp", engine="pyarrow", compression="snappy")
    os.replace(f"{stem}.parquet.tmp", f"{stem}.parquet")
    Path(f"{stem}.json.tmp").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
    os.replace(f"{stem}.json.tmp", f"{stem}.json")
    return info


def compare_with_placebo(base: float, longer: float, placebo: np.ndarray) -> Dict[str, Any]:
    """Thay đổi do embargo dài hơn, đặt cạnh khoảng 5-95% của thay đổi do bỏ mẫu ngẫu nhiên."""
    delta, noise = longer - base, np.asarray(placebo, dtype=float) - base
    lo, hi = np.quantile(noise, [0.05, 0.95])
    return {
        "base": round(float(base), 4),
        "longer_embargo": round(float(longer), 4),
        "change": round(float(delta), 4),
        "placebo_change_p05": round(float(lo), 4),
        "placebo_change_p95": round(float(hi), 4),
        "outside_placebo_range": bool(delta < lo or delta > hi),
    }


def run_embargo_sensitivity() -> Dict[str, Any]:
    cfg = load_config()
    c, d = cfg["embargo_sensitivity"], cfg["data"]
    mode, base_days, long_days = str(c["mode"]), int(cfg["cpcv"]["embargo_days"]), int(c["embargo_days"])
    n_placebo = int(c["n_placebo"])
    if long_days <= base_days:
        raise ValueError("embargo_sensitivity.embargo_days phải lớn hơn cpcv.embargo_days.")

    reports = {}
    for i, days in enumerate((base_days, long_days), 1):
        print(f"\n ({i}/3) CPCV với embargo {days} phiên ")
        reports[days] = run_cpcv(mode, None if days == base_days else days)

    print(f"\n (3/3) Đối chứng: {n_placebo} lượt bỏ ngẫu nhiên cùng số mẫu ")
    data = load_data(cfg)
    base_split = splitter_for(data, cfg, mode)
    drops = dropped_by_embargo(base_split, splitter_for(data, load_config(long_days), mode))
    n_splits = len(drops)
    base_dir = BASE_DIR / d["cpcv_dir"] / f"{mode}_{run_fingerprint(cfg, mode)}"
    long_dir = BASE_DIR / d["cpcv_dir"] / f"{mode}_{run_fingerprint(load_config(long_days), mode)}"
    out_dir = BASE_DIR / d["embargo_dir"] / f"{base_dir.name}_vs_{long_days}"
    out_dir.mkdir(parents=True, exist_ok=True)

    variants = ["embargo"] + [f"placebo_{r:02d}" for r in range(n_placebo)]
    # Lần chia không mất mẫu nào thì mọi biến thể trùng bản gốc, không cần học lại
    changed = [s for s in range(n_splits) if drops[s] > 0]
    tasks = [
        (s, v, drops[s], long_days, str(base_dir / f"split_{s:04d}.json"), str(out_dir / f"split_{s:04d}_{v}"))
        for v in variants for s in changed
        if not (out_dir / f"split_{s:04d}_{v}.json").exists()
    ]
    jobs, total = resolve_jobs(cfg), len(variants) * len(changed)
    print(f"Mỗi lần chia mất thêm {min(drops)}-{max(drops)} mẫu train. "
          f"Cần học lại {len(tasks)}/{total} việc, {jobs} tiến trình", flush=True)
    for i, _ in enumerate(run_in_pool(_run_variant, tasks, mode, jobs), 1):
        if i % 30 == 0 or i == len(tasks):
            print(f"  {i}/{len(tasks)}", flush=True)

    print("Backtest các path", flush=True)
    bars = dev_bars(pd.read_parquet(BASE_DIR / d["volatility_path"]), cfg)
    bet = cfg["bet_sizing"]

    def sharpe_of(paths: pd.DataFrame) -> pd.Series:
        return backtest_paths(paths, bars, cfg)["sharpe"]

    def load_variant(v: str) -> Dict[str, Any]:
        stems = [out_dir / f"split_{s:04d}_{v}" if drops[s] else base_dir / f"split_{s:04d}"
                 for s in range(n_splits)]
        infos = [json.loads(Path(f"{f}.json").read_text(encoding="utf-8")) for f in stems]
        paths = assemble_path_signals(
            pd.concat([pd.read_parquet(f"{f}.parquet") for f in stems]), base_split,
            step_size=float(bet["step_size"]), average_active=bool(bet["average_active"]),
        )
        return {**{m: np.array([i[m] for i in infos]) for m in METRICS}, "sharpe": sharpe_of(paths)}

    full = {
        days: {
            **{m: np.array([s[m] for s in reports[days]["splits"]]) for m in METRICS},
            "sharpe": sharpe_of(pd.read_parquet(folder / "path_signals.parquet")),
        }
        for days, folder in ((base_days, base_dir), (long_days, long_dir))
    }
    fixed = {v: load_variant(v) for v in variants}

    def headline(r: Dict[str, Any]) -> Dict[str, float]:
        return {**{m: float(r[m].mean()) for m in METRICS}, "sharpe": float(r["sharpe"].median())}

    base_h, long_h = headline(full[base_days]), headline(full[long_days])
    fixed_h = {v: headline(r) for v, r in fixed.items()}
    comparison = {
        m: {
            **compare_with_placebo(base_h[m], fixed_h["embargo"][m],
                                   np.array([fixed_h[v][m] for v in variants[1:]])),
            "longer_embargo_full_retrain": round(long_h[m], 4),
            "change_full_retrain": round(long_h[m] - base_h[m], 4),
        }
        for m in (*METRICS, "sharpe")
    }

    splits_a, splits_b = reports[base_days]["splits"], reports[long_days]["splits"]
    table = pd.DataFrame({
        "test_groups": ["-".join(map(str, s["test_groups"])) for s in splits_a],
        "train_dropped": drops,
        **{f"{m}_{days}d": full[days][m] for m in METRICS for days in (base_days, long_days)},
        f"meta_threshold_{base_days}d": [s["meta_threshold"] for s in splits_a],
        f"meta_threshold_{long_days}d": [s["meta_threshold"] for s in splits_b],
        "shared_features": [
            len(set(a["selected_features"]) & set(b["selected_features"])) / len(a["selected_features"])
            for a, b in zip(splits_a, splits_b)
        ],
    }).rename_axis("split_id")

    names = {"primary_auc_test": "AUC primary", "meta_auc_test": "AUC meta", "sharpe": "Sharpe trung vị"}
    print("\n" + "-" * 78)
    print(f"{'Chỉ số':<16}| {f'{base_days} phiên':>9} | {f'{long_days} phiên':>9} | "
          f"{'Giữ feature: thay đổi':>21} | {'Đối chứng 5-95%':>16}")
    print("-" * 78)
    for m, r in comparison.items():
        print(f"{names[m]:<16}| {r['base']:>9.3f} | {r['longer_embargo_full_retrain']:>9.3f} | "
              f"{r['change']:>+21.3f} | {r['placebo_change_p05']:>+7.3f} {r['placebo_change_p95']:>+8.3f}")
    print("-" * 78)
    print("Sharpe từng path: " + " | ".join(
        f"{p}: {a:.2f} -> {b:.2f}"
        for p, a, b in zip(full[base_days]["sharpe"].index, full[base_days]["sharpe"], full[long_days]["sharpe"])))
    outside = [names[m] for m, r in comparison.items() if r["outside_placebo_range"]]
    print("Ngoài khoảng đối chứng: " + (", ".join(outside) if outside else "không có chỉ số nào"))

    table_file, report_file = BASE_DIR / d["embargo_table_path"], BASE_DIR / d["embargo_report_path"]
    # utf-8-sig để Excel mở đúng
    table.to_csv(table_file, encoding="utf-8-sig")
    report = {
        "mode": mode,
        "embargo_days": [base_days, long_days],
        "purge_days": int(cfg["cpcv"]["purge_days"]),
        "n_placebo": n_placebo,
        "train_dropped_per_split": drops,
        "comparison": comparison,
        "path_sharpe": {str(k): [round(float(x), 4) for x in v["sharpe"]] for k, v in full.items()},
        "notes": [
            "embargo cộng dồn với purge: train sau test cách purge_days + embargo_days phiên.",
            "Đối chứng giữ nguyên feature của bản embargo gốc và bỏ ngẫu nhiên cùng số mẫu train.",
            "Các lần chia và các path dùng chung dữ liệu nên không độc lập.",
        ],
    }
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nĐã lưu bảng   : {table_file}\nĐã lưu báo cáo: {report_file}")
    return report
