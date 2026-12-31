"""Bước 34: kết quả của TBL đến từ mô hình hay chỉ từ xu hướng tăng của thị trường?

Dùng lại tín hiệu CPCV đã lưu (36 path AAPL của Bước 15, 150 path Dow 30 của Bước 23), không huấn luyện lại.
Mỗi path được so với:
  - long_all    : mua tại MỌI sự kiện, không dùng mô hình nào;
  - kept_long   : giữ đúng các lệnh meta đã chọn nhưng đổi hết sang mua;
  - random_side : giữ đúng các lệnh meta đã chọn, xáo trộn chiều, giữ nguyên số lệnh mua và bán;
  - random_event: chọn ngẫu nhiên cùng số lệnh mua và bán trong mọi sự kiện.
Hai mốc sau được lặp lại 1.000 lượt. Trong một lượt, mọi path dùng chung một bộ số ngẫu nhiên theo sự kiện,
vì các path thật cũng dùng chung sự kiện; nếu xáo độc lập thì trung vị các path sẽ dao động ít hơn thực tế.
File này không chạy trực tiếp, hãy chạy steps/step34_check_trend_effect.py.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src import plotting as pl
from src.cpcv_backtest import build_backtest_config
from src.cpcv_runner import BASE_DIR, load_config, resolve_jobs
from src.fast_backtest import bar_arrays, sharpe, simulate
from src.improve_common import alpha_beta, buy_hold_returns, old_ticker_paths, out_dir, p_value, reference_bars, ticker_bars, write_json
from src.sizing_backtest import load_path_signals

NULLS = ("random_side", "random_event")
REFERENCE = "AAPL_2012"


def random_signals(kept: np.ndarray, n_long: int, kind: str, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Chiều lệnh (+1, -1, 0) của từng sự kiện trong một lượt ngẫu nhiên. u, v: số ngẫu nhiên theo sự kiện."""
    out = np.zeros(len(kept))
    n_kept = int(kept.sum())
    chosen = np.flatnonzero(kept) if kind == "random_side" else np.argsort(v, kind="stable")[:n_kept]
    order = chosen[np.argsort(u[chosen], kind="stable")]
    out[order[:n_long]] = 1.0
    out[order[n_long:]] = -1.0
    return out


def check_source(name: str, n_perm: int, seed: int, lags: int) -> Dict[str, Any]:
    """Tiến trình con: mọi phép so sánh trên các path của một mã."""
    cfg = load_config()
    if name == REFERENCE:
        paths, bars = load_path_signals(cfg), reference_bars(cfg)
    else:
        paths, bars = old_ticker_paths(cfg, name), ticker_bars(cfg, name)
        bars = bars[bars.index >= paths.index.min()]
    config = build_backtest_config(cfg)
    arrays = bar_arrays(bars, str(cfg["triple_barrier"]["vol_col"]))
    market = buy_hold_returns(bars, config.one_way_cost_rate)
    events = pd.DatetimeIndex(paths.index[paths["path_id"] == paths["path_id"].iloc[0]])
    pos = bars.index.get_indexer(events)
    rng = np.random.default_rng([seed, sum(map(ord, name))])
    u, v = rng.random((n_perm, len(events))), rng.random((n_perm, len(events)))

    def run(side: np.ndarray) -> Dict[str, Any]:
        signal = np.zeros(len(bars))
        signal[pos] = side
        return simulate(arrays, signal, config)

    def row(r: Dict[str, Any]) -> Dict[str, float]:
        return {"sharpe": sharpe(r["returns"]), **alpha_beta(r["returns"], market, lags),
                **{k: r[k] for k in ("n_trades", "costs", "turnover", "exposure")}}

    long_all = run(np.ones(len(events)))
    rows, null_sharpe, daily, null_daily = [], {k: [] for k in NULLS}, {}, {k: [] for k in NULLS}
    for pid, df in paths.groupby("path_id"):
        side = np.sign(df["bet_signal"].to_numpy(dtype=np.float64))
        real = run(side)
        kept, n_long = side != 0, int((side > 0).sum())
        rows.append({"source": name, "path_id": int(pid), "strategy": "tbl", "long_share": n_long / max(kept.sum(), 1), **row(real)})
        for label, s in (("long_leg", np.maximum(side, 0)), ("short_leg", np.minimum(side, 0)), ("kept_long", kept * 1.0)):
            rows.append({"source": name, "path_id": int(pid), "strategy": label, **row(run(s))})
        daily[int(pid)] = real["returns"]
        for kind in NULLS:
            r = np.stack([run(random_signals(kept, n_long, kind, u[i], v[i]))["returns"] for i in range(n_perm)])
            null_sharpe[kind].append([sharpe(x) for x in r])
            null_daily[kind].append(r.astype(np.float32) if name != REFERENCE else None)
    rows.append({"source": name, "path_id": -1, "strategy": "long_all", **row(long_all)})
    rows.append({"source": name, "path_id": -1, "strategy": "buy_hold", "sharpe": sharpe(market)})
    return {"name": name, "rows": rows, "index": bars.index, "daily": daily, "market": market, "long_all": long_all["returns"],
            "null_sharpe": {k: np.array(x) for k, x in null_sharpe.items()}, "null_daily": null_daily}


def _portfolio(results: List[Dict[str, Any]], pick) -> Tuple[pd.DatetimeIndex, np.ndarray]:
    """Trung bình các mã đang có dữ liệu mỗi ngày. pick(r) trả về mảng (..., số ngày) của một mã."""
    index = results[0]["index"]
    for r in results[1:]:
        index = index.union(r["index"])
    total, count = None, np.zeros(len(index))
    for r in results:
        x, loc = pick(r), index.get_indexer(r["index"])
        if total is None:
            total = np.zeros((*x.shape[:-1], len(index)))
        total[..., loc] += x
        count[loc] += 1
    return index, total / count


def plot_trend(aapl: Dict[str, Any], dow: Dict[str, Any], folder: Optional[Path] = None) -> Path:
    pl.apply_style()
    fig, axes = pl.plt.subplots(2, 2, figsize=(9.2, 5.6), sharex="col")
    labels = {"random_side": "Xáo chiều lệnh, giữ thời điểm", "random_event": "Chọn sự kiện ngẫu nhiên"}
    for col, (title, d) in enumerate((("AAPL 2012-2022, 36 path", aapl), ("Danh mục 30 mã 2016-2022, 5 path", dow))):
        for i, kind in enumerate(NULLS):
            ax = axes[i, col]
            ax.hist(d["null"][kind], bins=40, color=pl.GREY, alpha=0.55)
            ax.axvline(d["observed"], color=pl.BLUE, lw=2, label=f"TBL {pl.vn_number(d['observed'])}")
            ax.axvline(d["long_all"], color=pl.ORANGE, lw=1.6, ls="--", label=f"Mua mọi sự kiện {pl.vn_number(d['long_all'])}")
            ax.set_title(f"{title}\n{labels[kind]}, p = {pl.vn_number(d['p'][kind], 3)}")
            ax.set_ylabel("Số lượt")
            ax.legend(fontsize=7.5)
            if i == 1:
                ax.set_xlabel("Sharpe trung vị các path")
    return pl.save_fig(fig, folder or pl.figure_dir(BASE_DIR, 34), "01_tbl_so_voi_ngau_nhien")


def run_trend_check() -> Dict[str, Any]:
    cfg = load_config()
    c, seed = cfg["improve"]["trend_check"], int(cfg["improve"]["random_state"])
    n_perm, lags, tickers = int(c["n_permutations"]), int(c["newey_west_lags"]), list(cfg["dow30"]["tickers"])
    print(f"[1/3] So tín hiệu đã lưu với {n_perm} lượt ngẫu nhiên, AAPL (36 path) và 30 mã (5 path mỗi mã)", flush=True)
    names = [REFERENCE, *tickers]
    with ProcessPoolExecutor(resolve_jobs(cfg)) as pool:
        res = dict(zip(names, pool.map(check_source, names, *([x] * len(names) for x in (n_perm, seed, lags)))))
    table = pd.DataFrame([r for n in names for r in res[n]["rows"]])

    print("[2/3] Tổng hợp")
    ref, dow = res[REFERENCE], [res[t] for t in tickers]

    def med(source: Any, strategy: str, col: str) -> float:
        t = table[(table["strategy"] == strategy) & table["source"].isin([source] if isinstance(source, str) else source)]
        return float(t.groupby("source")[col].median().median())

    def stats(source: Any) -> Dict[str, Any]:
        cols = ("sharpe", "alpha_annual", "beta", "alpha_t", "appraisal_ratio", "turnover", "n_trades")
        out = {s: {k: round(med(source, s, k), 4) for k in cols} for s in ("tbl", "long_leg", "short_leg", "kept_long", "long_all")}
        out["tbl"]["long_share"] = round(med(source, "tbl", "long_share"), 4)
        out["buy_hold"] = {"sharpe": round(med(source, "buy_hold", "sharpe"), 4)}
        return out

    aapl_null = {k: np.median(ref["null_sharpe"][k], axis=0) for k in NULLS}
    aapl_obs = med(REFERENCE, "tbl", "sharpe")
    aapl = stats(REFERENCE)
    aapl["p_value"] = {k: round(p_value(aapl_obs, x), 4) for k, x in aapl_null.items()}
    aapl["null_median"] = {k: round(float(np.median(x)), 4) for k, x in aapl_null.items()}

    # Dow 30: trung vị giữa các mã, và danh mục chia đều (mạnh hơn về thống kê vì gộp cả 30 mã)
    per_ticker = stats(tickers)
    tick_null = {k: np.median([np.median(r["null_sharpe"][k], axis=0) for r in dow], axis=0) for k in NULLS}
    per_ticker["p_value"] = {k: round(p_value(med(tickers, "tbl", "sharpe"), x), 4) for k, x in tick_null.items()}
    single = {k: [p_value(float(np.median([x["sharpe"] for x in r["rows"] if x["strategy"] == "tbl"])),
                          np.median(r["null_sharpe"][k], axis=0)) for r in dow] for k in NULLS}
    per_ticker["tickers_with_p_below_5pct"] = {k: int(np.sum(np.array(x) < 0.05)) for k, x in single.items()}

    index, port = _portfolio(dow, lambda r: np.stack([r["daily"][p] for p in sorted(r["daily"])]))
    _, market = _portfolio(dow, lambda r: r["market"])
    _, long_all = _portfolio(dow, lambda r: r["long_all"])
    port_null = {}
    for k in NULLS:
        _, x = _portfolio(dow, lambda r: np.stack(r["null_daily"][k]))
        port_null[k] = np.median(x.mean(-1) / x.std(-1, ddof=1) * np.sqrt(252), axis=0)
    ab = pd.DataFrame([{"sharpe": sharpe(x), **alpha_beta(x, market, lags)} for x in port])
    port_obs = float(ab["sharpe"].median())
    portfolio = {"tbl": ab.median().round(4).to_dict(), "long_all": {"sharpe": sharpe(long_all), **alpha_beta(long_all, market, lags)},
                 "buy_hold": {"sharpe": sharpe(market)}, "p_value": {k: round(p_value(port_obs, x), 4) for k, x in port_null.items()},
                 "null_median": {k: round(float(np.median(x)), 4) for k, x in port_null.items()}}

    print("-" * 100)
    print(f"{'Trung vị các path':<34} | {'AAPL Sharpe':>11} | {'alpha/năm':>9} | {'t':>5} | {'30 mã Sharpe':>12} | {'alpha/năm':>9} | {'t':>5}")
    print("-" * 100)
    names_vi = {"tbl": "TBL", "long_leg": "  chỉ các lệnh mua của TBL", "short_leg": "  chỉ các lệnh bán của TBL",
                "kept_long": "Lệnh của TBL, đổi hết sang mua", "long_all": "Mua tại mọi sự kiện"}
    for s, label in names_vi.items():
        a, b = aapl[s], per_ticker[s]
        print(f"{label:<34} | {a['sharpe']:>11.2f} | {a['alpha_annual']:>9.1%} | {a['alpha_t']:>5.2f} | "
              f"{b['sharpe']:>12.2f} | {b['alpha_annual']:>9.1%} | {b['alpha_t']:>5.2f}")
    print(f"{'Mua và giữ':<34} | {aapl['buy_hold']['sharpe']:>11.2f} | {'':>9} | {'':>5} | {per_ticker['buy_hold']['sharpe']:>12.2f} |")
    print("-" * 100)
    for label, d in (("AAPL", aapl), ("30 mã, trung vị", per_ticker), ("Danh mục 30 mã", portfolio)):
        print(f"{label}: p so với xáo chiều lệnh {d['p_value']['random_side']:.3f} | p so với chọn sự kiện ngẫu nhiên {d['p_value']['random_event']:.3f}")
    print(f"Danh mục 30 mã: Sharpe TBL {port_obs:.2f}, mua mọi sự kiện {portfolio['long_all']['sharpe']:.2f}, mua và giữ {portfolio['buy_hold']['sharpe']:.2f}")

    print("[3/3] Lưu kết quả")
    folder = out_dir(cfg, "step34")
    table.to_csv(folder / "trend_check.csv", index=False, encoding="utf-8-sig")
    report = {"n_permutations": n_perm, "aapl_2012_2022": aapl, "dow30_median_ticker": per_ticker, "dow30_portfolio": portfolio,
              "notes": ["Chỉ dùng dữ liệu trước 2023 và tín hiệu ngoài mẫu đã lưu của CPCV.",
                        "alpha, beta: hồi quy lợi suất ngày theo mua và giữ, t dùng sai số Newey-West 20 phiên.",
                        "Bước này là chẩn đoán, không thử cấu hình mới."]}
    write_json(folder / "trend_check.json", report)
    fig = plot_trend({"observed": aapl_obs, "long_all": aapl["long_all"]["sharpe"], "null": aapl_null, "p": aapl["p_value"]},
                     {"observed": port_obs, "long_all": portfolio["long_all"]["sharpe"], "null": port_null, "p": portfolio["p_value"]})
    print(f"    -> {folder}\n    -> {fig}")
    return report
