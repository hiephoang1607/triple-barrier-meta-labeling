"""Chấm điểm chung cho các cấu hình của Bước 35-37: từng mã, danh mục chia đều, và so với chọn ngẫu nhiên.

Mỗi cấu hình là một bảng chiều lệnh (path x sự kiện) của từng mã. Mỗi mã được backtest như Bước 23 (tối đa 3
lệnh, mỗi lệnh 1/3 vốn, phí 5 bps mỗi chiều), rồi danh mục chia đều vốn cho các mã đang có dữ liệu.
Mốc ngẫu nhiên chọn cùng số lệnh mua và bán trong mọi sự kiện của mã đó, dùng cùng rào giá, nên đã có sẵn
phần lợi nhuận do xu hướng và do rào. File này không chạy trực tiếp.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.backtest import BacktestConfig
from src.cpcv_backtest import build_backtest_config
from src.cpcv_runner import resolve_jobs
from src.fast_backtest import bar_arrays, simulate
from src.improve_common import ANN, alpha_beta, buy_hold_returns, p_value
from src.trend_check import random_signals


@dataclass
class Book:
    """Một mã: giá từ sự kiện đầu tiên, vị trí sự kiện trên trục giá, chiều lệnh của từng cấu hình."""

    index: pd.DatetimeIndex
    arrays: Tuple[np.ndarray, ...]
    market: np.ndarray
    pos: np.ndarray
    sides: Dict[str, np.ndarray]          # cấu hình -> (path, sự kiện), giá trị -1, 0, 1


def make_book(cfg: Dict[str, Any], bars: pd.DataFrame, events: pd.DatetimeIndex, sides: Dict[str, np.ndarray]) -> Book:
    bars = bars[bars.index >= events[0]]
    pos = bars.index.get_indexer(events)
    if (pos < 0).any():
        raise ValueError("Có sự kiện không nằm trên trục giá.")
    return Book(bars.index, bar_arrays(bars, str(cfg["triple_barrier"]["vol_col"])),
                buy_hold_returns(bars, build_backtest_config(cfg).one_way_cost_rate), pos, sides)


def path_sides(preds: pd.DataFrame, path_matrix: np.ndarray, events: pd.DatetimeIndex) -> np.ndarray:
    """Ghép dự báo test của các lần chia thành từng path: chiều lệnh nếu meta giữ, 0 nếu meta loại."""
    out = np.zeros((len(path_matrix), len(events)))
    side = np.where(preds["meta_prob"] >= preds["meta_threshold"], preds["side"], 0)
    loc, filled = events.get_indexer(preds.index), np.zeros_like(out, dtype=bool)
    group, split = preds["group_id"].to_numpy(), preds["split_id"].to_numpy()
    for p, row in enumerate(path_matrix):
        use = split == row[group]
        out[p, loc[use]], filled[p, loc[use]] = side[use], True
    if not filled.all():
        raise ValueError("Có path không phủ đủ mọi sự kiện.")
    return out


def barrier_config(cfg: Dict[str, Any], barrier: str) -> BacktestConfig:
    pt, sl = cfg["improve"]["side_labels"]["barriers"][barrier]
    return replace(build_backtest_config(cfg), pt_mult=float(pt), sl_mult=float(sl),
                   vertical_days=int(cfg["improve"]["side_labels"]["vertical_days"]))


def _run(book: Book, side: np.ndarray, config: BacktestConfig) -> Dict[str, Any]:
    signal = np.zeros(len(book.index))
    signal[book.pos] = side
    return simulate(book.arrays, signal, config)


def _union(books: Dict[str, Book]) -> Tuple[pd.DatetimeIndex, Dict[str, np.ndarray], np.ndarray]:
    index = None
    for b in books.values():
        index = b.index if index is None else index.union(b.index)
    loc = {t: index.get_indexer(b.index) for t, b in books.items()}
    count = np.zeros(len(index))
    for x in loc.values():
        count[x] += 1
    return index, loc, count


def ratios(returns: np.ndarray, market: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """(Sharpe, appraisal ratio) theo từng dòng của ma trận lợi suất."""
    r = np.atleast_2d(returns)
    m = market - market.mean()
    d = r - r.mean(axis=1, keepdims=True)
    beta = d @ m / (m @ m)
    resid = d - beta[:, None] * m
    alpha = r.mean(axis=1) - beta * market.mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        sr = r.mean(axis=1) / r.std(axis=1, ddof=1) * np.sqrt(ANN)
        ar = alpha / (np.sqrt((resid**2).sum(axis=1) / (r.shape[1] - 2))) * np.sqrt(ANN)
    return np.nan_to_num(sr), np.nan_to_num(ar)


_STATE: Dict[str, Any] = {}


def _init(books: Dict[str, Book], configs: Dict[str, BacktestConfig], seed: int) -> None:
    index, loc, count = _union(books)
    market = np.zeros(len(index))
    for t, b in books.items():
        market[loc[t]] += b.market
    _STATE.update(books=books, configs=configs, seed=seed, loc=loc, count=count, n=len(index), market=market / count)


def _null_chunk(start: int, stop: int) -> Dict[str, np.ndarray]:
    """Mỗi lượt: chọn ngẫu nhiên sự kiện cho mọi mã và path, trả về (Sharpe, appraisal) trung vị các path."""
    s, out = _STATE, {}
    draws = {t: (np.random.default_rng([s["seed"], i]).random((stop, len(b.pos)))[start:], np.random.default_rng([s["seed"], i, 1]).random((stop, len(b.pos)))[start:])
             for i, (t, b) in enumerate(s["books"].items())}
    for name, config in s["configs"].items():
        n_paths = next(iter(s["books"].values())).sides[name].shape[0]
        res = np.empty((stop - start, 2))
        for k in range(stop - start):
            port = np.zeros((n_paths, s["n"]))
            for t, b in s["books"].items():
                u, v = draws[t][0][k], draws[t][1][k]
                for p, side in enumerate(b.sides[name]):
                    port[p, s["loc"][t]] += _run(b, random_signals(side != 0, int((side > 0).sum()), "random_event", u, v), config)["returns"]
            res[k] = [np.median(x) for x in ratios(port / s["count"], s["market"])]
        out[name] = res
    return out


def evaluate(cfg: Dict[str, Any], books: Dict[str, Book], barriers: Dict[str, str], n_perm: int) -> Dict[str, Any]:
    """Chấm mọi cấu hình. barriers: cấu hình -> tên rào. Trả về bảng theo mã, danh mục, lợi suất ngày và p."""
    configs = {name: barrier_config(cfg, b) for name, b in barriers.items()}
    index, loc, count = _union(books)
    market = np.zeros(len(index))
    for t, b in books.items():
        market[loc[t]] += b.market
    market /= count
    lags = int(cfg["improve"]["trend_check"]["newey_west_lags"])
    rows, daily, summary = [], {}, {}
    for name, config in configs.items():
        n_paths = next(iter(books.values())).sides[name].shape[0]
        port, gross = np.zeros((n_paths, len(index))), np.zeros((n_paths, len(index)))
        free = replace(config, commission_bps=0.0, slippage_bps=0.0)
        for t, b in books.items():
            for p, side in enumerate(b.sides[name]):
                r = _run(b, side, config)
                port[p, loc[t]] += r["returns"]
                gross[p, loc[t]] += _run(b, side, free)["returns"]
                sr, ar = ratios(r["returns"], b.market)
                rows.append({"config": name, "ticker": t, "path_id": p, "sharpe": float(sr[0]), "appraisal_ratio": float(ar[0]),
                             "n_trades": r["n_trades"], "long_share": float((side > 0).sum() / max((side != 0).sum(), 1)),
                             "turnover": r["turnover"], "costs": r["costs"], "exposure": r["exposure"],
                             "total_return": float(r["equity"][-1] / config.initial_capital - 1.0)})
        port, gross = port / count, gross / count
        sr, ar = ratios(port, market)
        ab = pd.DataFrame([alpha_beta(x, market, lags) for x in port]).median()
        for p in range(n_paths):
            daily[f"{name}|{p}"] = pd.Series(port[p], index)
        kept = [float((b.sides[name] != 0).mean()) for b in books.values()]
        summary[name] = {"barrier": barriers[name], "kept_share": float(np.mean(kept)), "sharpe": float(np.median(sr)), "sharpe_min": float(sr.min()), "sharpe_max": float(sr.max()),
                         "sharpe_before_costs": float(np.median(ratios(gross, market)[0])), "appraisal_ratio": float(np.median(ar)),
                         "alpha_annual": float(ab["alpha_annual"]), "alpha_t": float(ab["alpha_t"]), "beta": float(ab["beta"])}
    table = pd.DataFrame(rows)
    med = table.groupby(["config", "ticker"])[["sharpe", "turnover", "n_trades", "long_share", "costs"]].median()
    for name, s in summary.items():
        t = med.loc[name]
        s.update(median_ticker_sharpe=float(t["sharpe"].median()), tickers_positive=int((t["sharpe"] > 0).sum()),
                 turnover=float(t["turnover"].median()), n_trades=float(t["n_trades"].median()), long_share=float(t["long_share"].median()),
                 median_cost_usd=float(t["costs"].median()))
    if n_perm > 0:
        jobs = resolve_jobs(cfg)
        edges = np.linspace(0, n_perm, 4 * jobs + 1).astype(int)
        with ProcessPoolExecutor(jobs, initializer=_init, initargs=(books, configs, int(cfg["improve"]["random_state"]))) as pool:
            chunks = list(pool.map(_null_chunk, edges[:-1], edges[1:]))
        for name, s in summary.items():
            null = np.vstack([c[name] for c in chunks])
            s["null_sharpe_median"], s["null_appraisal_median"] = (float(x) for x in np.median(null, axis=0))
            s["p_sharpe"], s["p_appraisal"] = p_value(s["sharpe"], null[:, 0]), p_value(s["appraisal_ratio"], null[:, 1])
    bh_sr = float(ratios(market, market)[0][0])
    return {"table": table, "summary": summary, "daily": pd.DataFrame(daily), "market": pd.Series(market, index), "buy_hold_sharpe": bh_sr}


def print_summary(summary: Dict[str, Dict[str, Any]], labels: Dict[str, str], buy_hold: float, title: str) -> None:
    print(f"\n{title} (mua và giữ: Sharpe {buy_hold:.2f})")
    print("-" * 118)
    print(f"{'Cấu hình':<34} | {'Sharpe':>6} | {'Trước phí':>9} | {'Alpha/năm':>9} | {'t':>5} | {'Appraisal':>9} | {'p ngẫu nhiên':>12} | "
          f"{'Vòng quay':>9} | {'Mua':>4}")
    print("-" * 118)
    for name, s in summary.items():
        p = f"{s['p_appraisal']:.3f}" if "p_appraisal" in s else "-"
        print(f"{labels.get(name, name):<34} | {s['sharpe']:>6.2f} | {s['sharpe_before_costs']:>9.2f} | {s['alpha_annual']:>9.2%} | {s['alpha_t']:>5.2f} | "
              f"{s['appraisal_ratio']:>9.2f} | {p:>12} | {s['turnover']:>9.1f} | {s['long_share']:>4.0%}")
    print("-" * 118)


def best_config(summary: Dict[str, Dict[str, Any]], names: List[str], imp: Dict[str, Any]) -> str:
    """Cấu hình có selection_metric cao nhất trong số cấu hình vào đủ nhiều lệnh. Quy tắc chốt trước khi chạy."""
    ok = [n for n in names if summary[n]["kept_share"] >= float(imp["min_kept_share"])]
    if not ok:
        raise RuntimeError("Không cấu hình nào vào đủ số lệnh tối thiểu (improve.min_kept_share).")
    return max(ok, key=lambda n: summary[n][str(imp["selection_metric"])])
