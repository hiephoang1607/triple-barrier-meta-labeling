"""Bước 35, phần huấn luyện: CPCV với nhãn riêng từng chiều, cho AAPL 2012-2022 và từng mã Dow 30.

Kết quả từng lần chia được lưu ngay khi xong, nên có thể dừng rồi chạy tiếp. File này không chạy trực tiếp,
hãy chạy steps/step35_train_side_labels.py.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src import cpcv_runner as runner
from src.cpcv import CombinatorialPurgedCV, audit_cpcv
from src.cpcv_backtest import build_backtest_config, dev_bars
from src.cpcv_pipeline import EVENT_META_COLS
from src.cpcv_runner import BASE_DIR, data_digest, load_config
from src.dow30 import ticker_path
from src.improve_common import out_dir, reference_bars, ticker_bars
from src.improve_labels import side_labels
from src.improve_model import VERSION, SplitData, run_split
from src.ticker_pipeline import DEV_FILE
from src.trend_check import REFERENCE

_CACHE: Dict[str, Any] = {}
HASH_SECTIONS = ("volatility", "cusum", "triple_barrier", "features", "cv", "selection", "primary_model", "meta_model", "weights")


def source_events(cfg: Dict[str, Any], source: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(ma trận sự kiện, giá) của một nguồn, chỉ giai đoạn phát triển."""
    if source == REFERENCE:
        ev, bars = pd.read_parquet(BASE_DIR / cfg["data"]["event_features_path"]).sort_index(), reference_bars(cfg)
        return ev[(ev.index <= bars.index[-1]) & (ev["t1"] <= bars.index[-1])], bars
    file = ticker_path(cfg, source, DEV_FILE)
    if not file.exists():
        raise FileNotFoundError(f"Không tìm thấy {file}. Vui lòng chạy steps/step21_build_dow30_datasets.py trước.")
    return pd.read_parquet(file).sort_index(), ticker_bars(cfg, source)


def all_labels(cfg: Dict[str, Any], bars: pd.DataFrame, events: pd.DatetimeIndex) -> Dict[Tuple[str, int], pd.DataFrame]:
    c, cost = cfg["improve"]["side_labels"], build_backtest_config(cfg).one_way_cost_rate
    vol_col = str(cfg["triple_barrier"]["vol_col"])
    return {(name, side): side_labels(bars, events, side, tuple(m), int(c["vertical_days"]), cost, cfg["weights"], vol_col)
            for name, m in c["barriers"].items() for side in (1, -1)}


def latest_t1(labels: Dict[Tuple[str, int], pd.DataFrame]) -> pd.Series:
    """t1 muộn nhất của mọi rào và mọi chiều: 4 cấu hình dùng chung một bộ chia, và không nhãn nào lấn vào test."""
    return pd.concat([v["t1"] for v in labels.values()], axis=1).max(axis=1)


def source_mode(source: str) -> str:
    return "reduced" if source == REFERENCE else "pilot"


def load_source(cfg: Dict[str, Any], source: str) -> Dict[str, Any]:
    ev, bars = source_events(cfg, source)
    labels = all_labels(cfg, bars, pd.DatetimeIndex(ev.index))
    vol = bars[str(cfg["triple_barrier"]["vol_col"])].reindex(ev.index)
    data = SplitData(ev[[c for c in ev.columns if c not in EVENT_META_COLS]], labels, vol)
    cp = cfg["cpcv"]
    splitter = CombinatorialPurgedCV(t1=latest_t1(labels), bar_index=pd.DatetimeIndex(bars.index), purge_days=int(cp["purge_days"]),
                                     embargo_days=int(cp["embargo_days"]), **cp[source_mode(source)])
    return {"data": data, "bars": bars, "splitter": splitter, "events": ev}


def input_frames(ev: pd.DataFrame, bars: pd.DataFrame) -> List[pd.DataFrame]:
    """Dữ liệu dùng để tính mã: giá gốc, ngày và t1 của sự kiện, tên đặc trưng.

    Không băm giá trị đặc trưng: chạy lại Bước 21 làm chúng lệch cỡ 1e-7, đủ để đổi mã và huấn luyện lại vô ích.
    Đặc trưng được tính hoàn toàn từ giá và các mục cấu hình có trong mã, nên mã vẫn đổi khi đầu vào thật sự đổi.
    """
    names = pd.DataFrame(0.0, index=ev.index[:1], columns=ev.columns)
    return [bars[["Open", "High", "Low", "Close", "Volume"]], ev[["t1"]], names]


def config_hash(cfg: Dict[str, Any], extra: Dict[str, Any], frames: List[pd.DataFrame]) -> str:
    """Mã của cấu hình và dữ liệu, để không trộn kết quả của hai lượt chạy khác nhau."""
    cp = {k: v for k, v in cfg["cpcv"].items() if k != "n_jobs"}
    payload = {k: cfg[k] for k in HASH_SECTIONS}
    h = hashlib.sha256(json.dumps({**payload, "cpcv": cp, "extra": extra, "version": VERSION}, sort_keys=True).encode())
    for f in frames:
        h.update(data_digest(f))
    return h.hexdigest()[:12]


def source_dir(cfg: Dict[str, Any], source: str) -> Path:
    ev, bars = source_events(cfg, source)
    return out_dir(cfg, "step35", f"{source}_{config_hash(cfg, cfg['improve']['side_labels'], input_frames(ev, bars))}")


def source_book_folder(cfg: Dict[str, Any], source: str) -> Path:
    folder = source_dir(cfg, source)
    if not any(folder.glob("split_*.json")):
        raise FileNotFoundError(f"{source}: chưa có kết quả Bước 35. Chạy steps/step35_train_side_labels.py trước.")
    return folder


def save_split(stem: Path, pred: pd.DataFrame, oof: pd.DataFrame, info: Dict[str, Any]) -> None:
    """JSON ghi sau cùng, nên có JSON nghĩa là lần chia đã xong."""
    for name, df in (("", pred), ("_oof", oof)):
        df.to_parquet(f"{stem}{name}.parquet.tmp")
        os.replace(f"{stem}{name}.parquet.tmp", f"{stem}{name}.parquet")
    Path(f"{stem}.json.tmp").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
    os.replace(f"{stem}.json.tmp", f"{stem}.json")


def _init(mode: str, embargo_days: Any = None) -> None:
    warnings.filterwarnings("ignore")


def _worker(source: str, split_id: int, folder: str) -> Dict[str, Any]:
    cfg = load_config()
    if source not in _CACHE:
        _CACHE.clear()
        _CACHE[source] = load_source(cfg, source)
    s, c = _CACHE[source], cfg["improve"]["side_labels"]
    tr, te = s["splitter"].split_indices(split_id)
    pred, oof, info = run_split(s["data"], tr, te, list(c["barriers"]), list(c["sides"]), cfg)
    pred.insert(0, "split_id", split_id)
    pred.insert(1, "group_id", np.tile(s["splitter"].group_ids[te], pred["config"].nunique()))
    info = {"source": source, "split_id": split_id, **info}
    save_split(Path(folder) / f"split_{split_id:04d}", pred, oof, info)
    return info


def progress(results: Any, n: int) -> None:
    start = time.perf_counter()
    for i, r in enumerate(results, 1):
        left = (time.perf_counter() - start) / i * (n - i) / 60
        if i <= 4 or i % 10 == 0 or i == n:
            print(f"  [{i}/{n}] {r['source']:<9} lần chia {r['split_id']:3d} {r['seconds']:.0f}s | còn khoảng {left:.0f} phút", flush=True)


def train_sources(cfg: Dict[str, Any], sources: List[str]) -> Dict[str, Path]:
    folders, tasks = {}, []
    for s in sources:
        splitter = load_source(cfg, s)["splitter"]
        audit = audit_cpcv(splitter)
        if not audit.passed:
            raise RuntimeError(f"{s}: bộ chia CPCV không đạt kiểm tra: {audit.to_dict()}")
        folders[s] = source_dir(cfg, s)
        tasks += [(s, i, str(folders[s])) for i in range(splitter.get_n_splits())
                  if not (folders[s] / f"split_{i:04d}.json").exists()]
    jobs = runner.resolve_jobs(cfg)
    print(f"    Bộ chia PASS ở {len(sources)} nguồn, 0 mẫu chồng lấn. Còn {len(tasks)} lần chia, {jobs} tiến trình.", flush=True)
    if tasks:
        print("    Có thể dừng bằng Ctrl+C. Lần chạy sau sẽ tiếp tục từ các lần chia đã xong.", flush=True)
        progress(runner.run_in_pool(_worker, tasks, "", jobs, initializer=_init), len(tasks))
    return folders


def load_predictions(folder: Path, n_splits: int) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    preds = pd.concat([pd.read_parquet(folder / f"split_{i:04d}.parquet") for i in range(n_splits)])
    infos = [json.loads((folder / f"split_{i:04d}.json").read_text(encoding="utf-8")) for i in range(n_splits)]
    return preds, infos
