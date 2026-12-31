"""Phần dùng chung của Bước 13, 14, 15, 18: kiểm tra bộ chia, chạy song song, lưu và ghép paths.

File này không chạy trực tiếp. Hãy chạy các file steps/step13_check_cpcv_splits.py, steps/step14_run_cpcv_pilot.py, steps/step15_run_cpcv_36_paths.py,
steps/step18_compare_embargo.py.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

import numpy as np
import pandas as pd
import yaml

from src.cpcv import CombinatorialPurgedCV, audit_cpcv
from src.cpcv_pipeline import (
    PIPELINE_VERSION,
    CPCVData,
    assemble_path_signals,
    make_splitter,
    prepare_cpcv_data,
    run_cpcv_split,
)

BASE_DIR = Path(__file__).resolve().parents[1]

# Mỗi tiến trình con chỉ dùng 1 luồng, vì các lần chia đã chạy song song với nhau
SINGLE_THREAD_ENV = {
    "LOKY_MAX_CPU_COUNT": "1", "OMP_NUM_THREADS": "1", "OMP_THREAD_LIMIT": "1",
    "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
}
MODES = {"full": "Bản đầy đủ", "reduced": "Bản rút gọn", "pilot": "Bản chạy thử"}
_WORKER: Dict[str, Any] = {}


def load_config(embargo_days: Optional[int] = None) -> Dict[str, Any]:
    """Đọc config.yaml. `embargo_days` thay cho cpcv.embargo_days (chỉ Bước 18 dùng)."""
    with open(BASE_DIR / "configs" / "config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if embargo_days is not None:
        cfg["cpcv"]["embargo_days"] = int(embargo_days)
    return cfg


def load_data(cfg: Dict[str, Any]) -> CPCVData:
    d = cfg["data"]
    for key, hint in (("volatility_path", "steps/step02_compute_volatility.py"), ("event_features_path", "steps/step06_build_features.py")):
        if not (BASE_DIR / d[key]).exists():
            raise FileNotFoundError(
                f"Không tìm thấy tệp bắt buộc: {BASE_DIR / d[key]}. Vui lòng chạy {hint} trước."
            )
    return prepare_cpcv_data(
        events=pd.read_parquet(BASE_DIR / d["event_features_path"]),
        bars=pd.read_parquet(BASE_DIR / d["volatility_path"]),
        cfg=cfg,
    )


def splitter_for(data: CPCVData, cfg: Dict[str, Any], mode: str) -> CombinatorialPurgedCV:
    c = cfg["cpcv"]
    return make_splitter(
        data, purge_days=int(c["purge_days"]), embargo_days=int(c["embargo_days"]), **c[mode]
    )


def data_digest(df: pd.DataFrame, digits: int = 6) -> bytes:
    """Mã băm nội dung bảng, số thực làm tròn tới `digits` chữ số có nghĩa.

    Chạy lại Bước 2 hoặc 6 trên cùng dữ liệu có thể lệch cỡ 1e-17. Băm thẳng file sẽ coi đó là
    dữ liệu mới và huấn luyện lại từ đầu, nên phần lệch này phải được bỏ qua.
    """
    h = hashlib.sha256(json.dumps([str(c) for c in df.columns]).encode())
    h.update(pd.DatetimeIndex(df.index).tz_convert("UTC").as_unit("ns").asi8.tobytes())
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            h.update(pd.DatetimeIndex(s).tz_convert("UTC").as_unit("ns").asi8.tobytes())
        elif pd.api.types.is_numeric_dtype(s):
            x = s.to_numpy(dtype=np.float64, copy=True)
            x[np.abs(x) < 1e-12] = 0.0
            ok = np.isfinite(x) & (x != 0.0)
            exp = np.zeros(len(x), dtype=np.int64)
            exp[ok] = np.floor(np.log10(np.abs(x[ok]))).astype(np.int64)
            mant = np.zeros(len(x), dtype=np.int64)
            mant[ok] = np.rint(x[ok] * 10.0 ** (digits - 1 - exp[ok])).astype(np.int64)
            h.update(exp.tobytes() + mant.tobytes() + np.isfinite(x).tobytes())
        else:
            h.update("\x1f".join(s.astype(str)).encode())
    return h.digest()


def run_fingerprint(cfg: Dict[str, Any], mode: str) -> str:
    """Dấu vân tay của cấu hình và dữ liệu, để không trộn kết quả của hai lần chạy khác nhau."""
    keys = ("triple_barrier", "cv", "selection", "primary_model", "meta_model", "bet_sizing")
    cp = {k: v for k, v in cfg["cpcv"].items() if k not in MODES and k != "n_jobs"}
    payload: Dict[str, Any] = {k: cfg[k] for k in keys}
    payload.update(cpcv=cp, shape=cfg["cpcv"][mode], version=PIPELINE_VERSION)
    h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode())
    for key in ("event_features_path", "volatility_path"):
        h.update(data_digest(pd.read_parquet(BASE_DIR / cfg["data"][key])))
    return h.hexdigest()[:12]


def _init_worker(mode: str, embargo_days: Optional[int] = None) -> None:
    warnings.filterwarnings("ignore")
    cfg = load_config(embargo_days)
    data = load_data(cfg)
    _WORKER.update(cfg=cfg, data=data, splitter=splitter_for(data, cfg, mode))


def _run_one(split_id: int, out_dir: str) -> Dict[str, Any]:
    pred, info = run_cpcv_split(_WORKER["data"], _WORKER["splitter"], split_id, _WORKER["cfg"])
    # Ghi file tạm rồi đổi tên; JSON ghi sau cùng nên có JSON nghĩa là lần chia đã xong
    stem = Path(out_dir) / f"split_{split_id:04d}"
    pred.to_parquet(f"{stem}.parquet.tmp", engine="pyarrow", compression="snappy")
    os.replace(f"{stem}.parquet.tmp", f"{stem}.parquet")
    Path(f"{stem}.json.tmp").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
    os.replace(f"{stem}.json.tmp", f"{stem}.json")
    return info


def run_in_pool(
    worker: Callable[..., Dict[str, Any]],
    tasks: List[tuple],
    mode: str,
    jobs: int,
    embargo_days: Optional[int] = None,
    initializer: Optional[Callable[..., None]] = None,
) -> Iterator[Dict[str, Any]]:
    """Chạy worker(*task) song song, trả kết quả ngay khi từng việc xong.

    initializer(mode, embargo_days) chuẩn bị dữ liệu cho mỗi tiến trình con, mặc định nạp AAPL.
    """
    if not tasks:
        return
    saved_env = {k: os.environ.get(k) for k in SINGLE_THREAD_ENV}
    os.environ.update(SINGLE_THREAD_ENV)  # tiến trình con kế thừa khi khởi động
    try:
        with ProcessPoolExecutor(
            max_workers=min(jobs, len(tasks)),
            mp_context=mp.get_context("spawn"),
            initializer=initializer or _init_worker,
            initargs=(mode, embargo_days),
        ) as pool:
            for fut in as_completed([pool.submit(worker, *t) for t in tasks]):
                yield fut.result()
    finally:
        for k, v in saved_env.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def print_audit(title: str, a: Dict[str, Any]) -> None:
    print(f"\n--- {title} ---")
    print(f"  Lần chia / paths            : {a['n_splits']} / {a['n_paths']}")
    print(f"  Mẫu train chồng lấn         : {a['overlap_violations']}")
    print(f"  Vi phạm đệm purge / embargo : {a['purge_gap_violations']} / {a['embargo_violations']}")
    print(f"  Số dự báo mỗi sự kiện       : {a['predictions_per_event_min']}"
          f"-{a['predictions_per_event_max']}")
    print(f"  Cỡ train (min/trung vị/max) : {a['train_size_min']} / {a['train_size_median']:.0f}"
          f" / {a['train_size_max']} | bị loại (trung vị): {a['removed_median']:.0f}")
    print(f"  Kết luận                    : {'PASS' if a['passed'] else 'FAIL'}")


def resolve_jobs(cfg: Dict[str, Any]) -> int:
    """Số tiến trình song song: cpcv.n_jobs, hoặc số nhân CPU trừ 1 nếu để null."""
    jobs = cfg["cpcv"].get("n_jobs") or max(1, (os.cpu_count() or 2) - 1)
    # Windows chỉ cho phép tối đa 61 tiến trình trong ProcessPoolExecutor
    return max(1, min(int(jobs), 61))


def audit_modes(data: CPCVData, cfg: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {m: audit_cpcv(splitter_for(data, cfg, m)).to_dict() for m in MODES}


def run_splitter_audit() -> Dict[str, Any]:
    """Kiểm tra bộ chia ở mọi cấu hình, không huấn luyện mô hình."""
    cfg = load_config()
    print("[1/3] Nạp dữ liệu sự kiện và nhãn")
    data = load_data(cfg)
    print(f"      -> {len(data.events)} sự kiện dev")
    print("[2/3] So từng mẫu train với từng sự kiện test ở mọi lần chia")
    audits = audit_modes(data, cfg)
    for m, title in MODES.items():
        print_audit(title, audits[m])
    out = BASE_DIR / cfg["data"]["cpcv_audit_report_path"]
    out.write_text(json.dumps(audits, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[3/3] Đã lưu báo cáo: {out}")
    if not all(a["passed"] for a in audits.values()):
        raise RuntimeError("Bộ chia CPCV không đạt kiểm tra.")
    return audits


def run_cpcv(mode: str, embargo_days: Optional[int] = None) -> Dict[str, Any]:
    """Huấn luyện lại mọi lần chia của một cấu hình, rồi ghép paths và ghi báo cáo.

    Khi truyền `embargo_days`, kết quả nằm ở thư mục và báo cáo riêng, không đè lên bản gốc.
    """
    if mode not in MODES:
        raise ValueError(f"mode phải là một trong {list(MODES)}.")
    cfg = load_config(embargo_days)
    print("[1/4] Nạp dữ liệu sự kiện và nhãn")
    data = load_data(cfg)
    print(f"      -> {len(data.events)} sự kiện dev, {len(data.feature_cols)} feature ứng viên")

    print("[2/4] Kiểm tra bộ chia")
    audits = audit_modes(data, cfg)
    print_audit(MODES[mode], audits[mode])
    if not all(a["passed"] for a in audits.values()):
        raise RuntimeError("Bộ chia CPCV không đạt kiểm tra.")

    splitter = splitter_for(data, cfg, mode)
    fp = run_fingerprint(cfg, mode)
    out_dir = BASE_DIR / cfg["data"]["cpcv_dir"] / f"{mode}_{fp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    n = splitter.get_n_splits()
    todo = [s for s in range(n) if not (out_dir / f"split_{s:04d}.json").exists()]
    jobs = resolve_jobs(cfg)
    print(f"\n[3/4] Huấn luyện lại {len(todo)}/{n} lần chia ({n - len(todo)} đã có), "
          f"{jobs} tiến trình -> {out_dir.relative_to(BASE_DIR)}", flush=True)
    if todo:
        print("      Có thể dừng bằng Ctrl+C. Lần chạy sau sẽ tiếp tục từ các lần chia đã xong.",
              flush=True)

    start = time.perf_counter()
    tasks = [(s, str(out_dir)) for s in todo]
    for i, r in enumerate(run_in_pool(_run_one, tasks, mode, jobs, embargo_days), 1):
        print(f"  [{i}/{len(todo)}] lần chia {r['split_id']:4d} test={r['test_groups']} "
              f"train={r['n_train']} ngưỡng={r['meta_threshold']:.3f} "
              f"giữ={r['n_kept']}/{r['n_test']} {r['seconds']['total']:.0f}s", flush=True)
    wall = time.perf_counter() - start

    print("[4/4] Ghép paths và ghi báo cáo")
    infos: List[Dict[str, Any]] = [
        json.loads((out_dir / f"split_{s:04d}.json").read_text(encoding="utf-8")) for s in range(n)
    ]
    preds = pd.concat([pd.read_parquet(out_dir / f"split_{s:04d}.parquet") for s in range(n)])
    paths = assemble_path_signals(
        preds, splitter,
        step_size=float(cfg["bet_sizing"]["step_size"]),
        average_active=bool(cfg["bet_sizing"]["average_active"]),
    )
    paths_file = out_dir / "path_signals.parquet"
    paths.to_parquet(paths_file, engine="pyarrow", compression="snappy")

    secs = np.array([i["seconds"]["total"] for i in infos])
    full_splits = audits["full"]["n_splits"]
    report = {
        "mode": mode,
        "fingerprint": fp,
        "audit": audits,
        "timing": {
            "seconds_per_split_mean": round(float(secs.mean()), 1),
            "seconds_per_split_min": round(float(secs.min()), 1),
            "seconds_per_split_max": round(float(secs.max()), 1),
            "seconds_by_stage_mean": {
                k: round(float(np.mean([i["seconds"][k] for i in infos])), 1)
                for k in ("selection", "primary", "meta", "predict")
            },
            "jobs": jobs,
            "splits_run_now": len(todo),
            "wall_seconds_now": round(wall, 1),
            "estimated_full_run_hours_same_jobs": round(
                float(secs.mean()) * full_splits / jobs / 3600.0, 1
            ),
        },
        "n_paths": int(paths["path_id"].nunique()),
        "events_per_path": int(len(paths) // paths["path_id"].nunique()),
        "trades_kept_per_path": [int(v) for v in paths.groupby("path_id")["bet_signal"].apply(
            lambda s: s.ne(0).sum())],
        "path_signals_file": paths_file.relative_to(BASE_DIR).as_posix(),
        "limitations": [
            "Siêu tham số và bậc fracdiff cố định, đã được chọn trên toàn bộ dev.",
            "Các path dùng chung dữ liệu nên không phải quan sát độc lập.",
        ],
        "splits": infos,
    }
    report_file = BASE_DIR / cfg["data"][f"cpcv_{mode}_report_path"]
    if embargo_days is not None:
        report_file = report_file.with_name(f"{report_file.stem}_embargo{embargo_days}.json")
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    t = report["timing"]
    print(f"  Thời gian mỗi lần chia: {t['seconds_per_split_mean']}s "
          f"(theo khâu: {t['seconds_by_stage_mean']})")
    print(f"  Ước tính bản đầy đủ {full_splits} lần chia với {jobs} tiến trình: "
          f"{t['estimated_full_run_hours_same_jobs']} giờ")
    print(f"  Đã lưu {report['n_paths']} paths: {paths_file}")
    print(f"  Đã lưu báo cáo: {report_file}")
    return report
