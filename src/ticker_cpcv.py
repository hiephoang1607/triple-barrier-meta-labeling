"""Bước 22 và 23 (2.3, 2.4): CPCV và backtest theo từng mã Dow 30, cấu hình N = 6, k = 2.

Dùng lại nguyên quy trình của AAPL (cpcv_runner, cpcv_pipeline, cpcv_backtest) và siêu tham số đã
cố định trong config.yaml, KHÔNG tune riêng cho mã nào. Kết quả từng lần chia được lưu trong thư
mục của mã đó, nên chạy lại sẽ tiếp tục từ chỗ dừng. File này không chạy trực tiếp, hãy chạy
steps/step22_run_dow30_cpcv_pilot.py (3 mã) hoặc steps/step23_run_dow30_cpcv.py (30 mã).
"""

from __future__ import annotations

import hashlib
import json
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src import cpcv_runner as runner
from src.backtest import compute_buy_and_hold_series, evaluate_backtest_performance, run_event_driven_backtest
from src.cpcv import audit_cpcv
from src.cpcv_backtest import _session_date, backtest_paths, build_backtest_config, dev_bars, summarize_paths
from src.cpcv_pipeline import assemble_path_signals
from src.cpcv_runner import BASE_DIR, MODES, PIPELINE_VERSION, data_digest, load_config, load_data, run_fingerprint, splitter_for
from src.dow30 import _write_parquet, ticker_path
from src.ticker_pipeline import DEV_FILE, VOL_FILE

MODE = "pilot"
INPUTS_FILE = "inputs.json"      # mã của đầu vào gốc, lưu cạnh kết quả từng lần chia
_CACHE: Dict[str, Dict[str, Any]] = {}


def ticker_config(cfg: Dict[str, Any], ticker: str) -> Dict[str, Any]:
    """config.yaml với đường dẫn dữ liệu trỏ sang bộ dev của một mã; mọi tham số khác giữ nguyên."""
    paths = {"event_features_path": ticker_path(cfg, ticker, DEV_FILE),
             "volatility_path": ticker_path(cfg, ticker, VOL_FILE)}
    for p in paths.values():
        if not p.exists():
            raise FileNotFoundError(f"Không tìm thấy {p}. Vui lòng chạy steps/step21_build_dow30_datasets.py trước.")
    return {**cfg, "data": {**cfg["data"], **{k: str(p) for k, p in paths.items()}}}


def input_key(cfg_t: Dict[str, Any]) -> str:
    """Mã của đầu vào gốc: giá, ngày sự kiện, nhãn, tên đặc trưng và mọi tham số ảnh hưởng tới kết quả.

    run_fingerprint băm cả giá trị đặc trưng đã làm tròn. Chạy lại Bước 21 làm vài đặc trưng lệch cỡ 1e-7, số nào
    nằm sát ranh giới làm tròn thì mã đổi dù đầu vào không đổi. Mã này bỏ qua phần lệch đó.
    """
    keys = ("volatility", "cusum", "triple_barrier", "weights", "features", "cv", "selection", "primary_model", "meta_model", "bet_sizing")
    cp = {k: v for k, v in cfg_t["cpcv"].items() if k not in MODES and k != "n_jobs"}
    payload = {**{k: cfg_t[k] for k in keys}, "cpcv": cp, "shape": cfg_t["cpcv"][MODE], "version": PIPELINE_VERSION}
    h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode())
    events = pd.read_parquet(cfg_t["data"]["event_features_path"])
    bars = pd.read_parquet(cfg_t["data"]["volatility_path"], columns=["Open", "High", "Low", "Close", "Volume"])
    h.update(json.dumps([str(c) for c in events.columns]).encode())
    for df in (events[["t1", "bin"]], bars):
        h.update(data_digest(df))
    return h.hexdigest()[:12]


def split_dir(cfg_t: Dict[str, Any], ticker: str) -> Path:
    """Thư mục kết quả; tên đổi theo cấu hình và dữ liệu, để không trộn hai lượt chạy khác nhau.

    Nếu chưa có thư mục mang đúng mã, dùng lại thư mục đã lưu có cùng đầu vào gốc (xem input_key).
    """
    parent = ticker_path(cfg_t, ticker).parent
    folder = parent / f"cpcv_{MODE}_{run_fingerprint(cfg_t, MODE)}"
    saved = sorted(parent.glob(f"cpcv_{MODE}_*/{INPUTS_FILE}"))
    if folder.exists() or not saved:
        return folder
    key = input_key(cfg_t)
    same = [f.parent for f in saved if json.loads(f.read_text(encoding="utf-8"))["input_key"] == key]
    return same[0] if same else folder


def save_input_key(cfg_t: Dict[str, Any], folder: Path) -> None:
    if not (folder / INPUTS_FILE).exists():
        (folder / INPUTS_FILE).write_text(json.dumps({"input_key": input_key(cfg_t)}), encoding="utf-8")


def _init_worker(mode: str, embargo_days: Optional[int] = None) -> None:
    warnings.filterwarnings("ignore")


def _run_split(ticker: str, split_id: int, out_dir: str) -> Dict[str, Any]:
    if ticker not in _CACHE:
        cfg = ticker_config(load_config(), ticker)
        data = load_data(cfg)
        _CACHE.clear()  # Các mã chạy lần lượt, chỉ cần giữ dữ liệu của mã hiện tại
        _CACHE[ticker] = {"cfg": cfg, "data": data, "splitter": splitter_for(data, cfg, MODE)}
    runner._WORKER.update(_CACHE[ticker])
    return {"ticker": ticker, **runner._run_one(split_id, out_dir)}


def train_tickers(cfg: Dict[str, Any], tickers: List[str]) -> Dict[str, Dict[str, Any]]:
    """Huấn luyện mọi lần chia còn thiếu của các mã; trả về dữ liệu và thư mục kết quả của từng mã."""
    prepared: Dict[str, Dict[str, Any]] = {}
    tasks: List[Tuple[str, int, str]] = []
    for t in tickers:
        cfg_t = ticker_config(cfg, t)
        data = load_data(cfg_t)
        splitter = splitter_for(data, cfg_t, MODE)
        audit = audit_cpcv(splitter).to_dict()
        if not audit["passed"]:
            raise RuntimeError(f"{t}: bộ chia CPCV không đạt kiểm tra: {audit}")
        out = split_dir(cfg_t, t)
        out.mkdir(parents=True, exist_ok=True)
        save_input_key(cfg_t, out)
        n = splitter.get_n_splits()
        todo = [s for s in range(n) if not (out / f"split_{s:04d}.json").exists()]
        tasks += [(t, s, str(out)) for s in todo]
        prepared[t] = {"cfg": cfg_t, "splitter": splitter, "dir": out, "n_splits": n, "audit": audit}
        print(f"    {t:<5} {len(data.events)} sự kiện dev | bộ chia PASS, 0 mẫu chồng lấn | "
              f"đã có {n - len(todo)}/{n} lần chia")

    jobs = runner.resolve_jobs(cfg)
    print(f"[2/4] Huấn luyện {len(tasks)} lần chia còn thiếu bằng {jobs} tiến trình", flush=True)
    if tasks:
        print("      Có thể dừng bằng Ctrl+C. Lần chạy sau sẽ tiếp tục từ các lần chia đã xong.", flush=True)
    start = time.perf_counter()
    for i, r in enumerate(runner.run_in_pool(_run_split, tasks, MODE, jobs, initializer=_init_worker), 1):
        left = (time.perf_counter() - start) / i * (len(tasks) - i) / 60
        print(f"  [{i}/{len(tasks)}] {r['ticker']:<5} lần chia {r['split_id']:2d} test={r['test_groups']} "
              f"train={r['n_train']} giữ={r['n_kept']}/{r['n_test']} {r['seconds']['total']:.0f}s | "
              f"còn khoảng {left:.0f} phút", flush=True)
    return prepared


def backtest_window(bars: pd.DataFrame, first_event: pd.Timestamp, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Giá dev từ sự kiện đầu tiên trở đi.

    Hơn hai năm đầu chỉ để khởi động đặc trưng, không thể có lệnh. Giữ đoạn đó sẽ kéo thấp Sharpe
    của chiến lược và làm mốc mua và giữ khác giai đoạn.
    """
    bars = dev_bars(bars, cfg)
    return bars[bars.index >= first_event]


def evaluate_ticker(cfg_t: Dict[str, Any], prep: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Ghép paths của một mã, backtest có phí, so với mua và giữ chính mã đó."""
    out, n = prep["dir"], prep["n_splits"]
    infos = [json.loads((out / f"split_{s:04d}.json").read_text(encoding="utf-8")) for s in range(n)]
    preds = pd.concat([pd.read_parquet(out / f"split_{s:04d}.parquet") for s in range(n)])
    paths = assemble_path_signals(preds, prep["splitter"], step_size=float(cfg_t["bet_sizing"]["step_size"]),
                                  average_active=bool(cfg_t["bet_sizing"]["average_active"]))
    _write_parquet(paths, out / "path_signals.parquet")

    bars = backtest_window(pd.read_parquet(cfg_t["data"]["volatility_path"]), paths.index.min(), cfg_t)
    config = build_backtest_config(cfg_t)
    table = backtest_paths(paths, bars, cfg_t)
    bh = compute_buy_and_hold_series(bars, config)
    bh_rep = evaluate_backtest_performance(
        *run_event_driven_backtest(bars, paths.iloc[:0], config), bh, config)["buy_and_hold_benchmark"]

    def mean_auc(key: str) -> Optional[float]:
        v = [i[key] for i in infos if i[key] is not None]
        return round(float(np.mean(v)), 4) if v else None

    summary = summarize_paths(table)
    return table, {
        "fingerprint": out.name.rsplit("_", 1)[-1],
        "dev_events": int(len(prep["splitter"].t1)),
        "period": {"start": _session_date(bars.index[0]), "end": _session_date(bars.index[-1]),
                   "trading_days": len(bars)},
        "n_paths": len(table),
        "overlap_violations": prep["audit"]["overlap_violations"],
        "summary": summary,
        "n_trades_median": float(table["n_trades"].median()),
        "paths_sharpe_negative": int((table["sharpe"] < 0).sum()),
        "paths_beating_buy_and_hold": int((table["sharpe"] > bh_rep["annualized_sharpe"]).sum()),
        "buy_and_hold": bh_rep,
        "primary_auc_test_mean": mean_auc("primary_auc_test"),
        "meta_auc_test_mean": mean_auc("meta_auc_test"),
        "seconds_per_split_mean": round(float(np.mean([i["seconds"]["total"] for i in infos])), 1),
    }


def run_ticker_cpcv(tickers: List[str], table_path: str, report_path: str) -> Dict[str, Any]:
    cfg = load_config()
    print(f"[1/4] Nạp dữ liệu và kiểm tra bộ chia của {len(tickers)} mã (N = 6, k = 2)")
    prepared = train_tickers(cfg, tickers)

    print("[3/4] Ghép paths và backtest có phí")
    tables, results = {}, {}
    print("-" * 86)
    print(f"{'Mã':<5} | {'Sharpe trung vị':>15} | {'Thấp - cao':>13} | {'Mua và giữ':>10} | "
          f"{'Max DD':>7} | {'Số lệnh':>7} | {'AUC sơ cấp/meta':>15}")
    print("-" * 86)
    for t, prep in prepared.items():
        tables[t], r = evaluate_ticker(prep["cfg"], prep)
        results[t], s = r, r["summary"]
        print(f"{t:<5} | {s['sharpe']['median']:>15.2f} | {s['sharpe']['min']:>5.2f} - {s['sharpe']['max']:>5.2f} | "
              f"{r['buy_and_hold']['annualized_sharpe']:>10.2f} | {s['max_drawdown']['median']:>7.1%} | "
              f"{r['n_trades_median']:>7.0f} | {r['primary_auc_test_mean']:>7.3f}/{r['meta_auc_test_mean']:.3f}")
    print("-" * 86)

    print("[4/4] Lưu bảng và báo cáo")
    config = build_backtest_config(cfg)
    report = {
        "mode": MODE,
        "one_way_cost_bps": config.commission_bps + config.slippage_bps,
        "tickers": results,
        "notes": [
            "Backtest bắt đầu từ sự kiện dev đầu tiên của từng mã; Bước 16 của AAPL tính cả đoạn khởi động chưa có lệnh.",
            "Siêu tham số lấy từ AAPL (tune trên toàn bộ dev 2014-2022), không tune lại cho mã nào.",
            "5 path của một mã dùng chung dữ liệu nên không phải quan sát độc lập.",
            "Rổ 30 mã là thành phần hiện tại nên có survivorship bias.",
        ],
    }
    table = pd.concat(tables, names=["ticker"])
    table.to_csv(BASE_DIR / table_path, encoding="utf-8-sig")
    (BASE_DIR / report_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"    -> Bảng {len(table)} dòng: {BASE_DIR / table_path}")
    print(f"    -> Báo cáo: {BASE_DIR / report_path}")
    return report


def run_trial() -> Dict[str, Any]:
    c = load_config()["dow30"]
    return run_ticker_cpcv(list(c["trial_tickers"]), c["trial_table_path"], c["trial_report_path"])


def run_all() -> Dict[str, Any]:
    c = load_config()["dow30"]
    return run_ticker_cpcv(list(c["tickers"]), c["path_table_path"], c["cpcv_report_path"])
