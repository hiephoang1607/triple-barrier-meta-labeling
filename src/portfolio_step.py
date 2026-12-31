"""Bước 38: đặt size ở cấp danh mục 30 mã, trên tín hiệu đã chọn ở Bước 37.

Bốn cách, cùng một tập lệnh, tối đa 12 lệnh, tổng giá trị không quá 100% vốn:
  - equal    : mỗi lệnh 1/12 vốn;
  - prob     : tăng theo khoảng cách từ xác suất đã hiệu chỉnh tới điểm hòa vốn;
  - risk     : tỷ lệ nghịch với volatility của mã;
  - prob_risk: kết hợp hai cách.
Mỗi cách được chuẩn hóa để size trung bình của các lệnh trong train bằng 1, nên khác biệt trên test không đến từ
việc đặt nhiều vốn hơn. Mỗi cách chạy có phanh và không phanh. Quy tắc chọn, chốt trước khi chạy: appraisal
ratio cao nhất trong bốn cách CÓ phanh, vì giới hạn drawdown là yêu cầu của đề.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src import plotting as pl
from src.calibration_step import calibrate, breakeven, fold_mean_threshold
from src.cpcv_backtest import build_backtest_config
from src.cpcv_runner import BASE_DIR, load_config, resolve_jobs
from src.improve_common import alpha_beta, buy_hold_returns, log_trials, out_dir, p_value, write_json
from src.improve_eval import ratios
from src.pooled_step import load_pool, load_pool_split, pool_folder
from src.portfolio_backtest import simulate_portfolio

LABELS = {"equal": "Size bằng nhau", "prob": "Theo xác suất", "risk": "Theo rủi ro", "prob_risk": "Xác suất và rủi ro"}
_STATE: Dict[str, Any] = {}


def keep_oof(method: str, pred: pd.DataFrame, oof: pd.DataFrame, mm: Dict[str, Any]) -> np.ndarray:
    """Cùng quy tắc vào lệnh của Bước 37, áp dụng lên dự báo OOF của train."""
    if method in ("walk_forward", "fold_mean"):
        thr = float(pred["meta_threshold"].iloc[0]) if method == "walk_forward" else fold_mean_threshold(oof, mm)
        return (oof["meta_prob"] >= thr).to_numpy()
    return calibrate(method, oof, oof["meta_prob"]) > breakeven(oof, oof["side"])


def prob_part(p: np.ndarray, be: np.ndarray, step: float) -> np.ndarray:
    """Size theo xác suất: 0 tại điểm hòa vốn, 1 khi chắc thắng. Lệnh đã được giữ thì tối thiểu một bước."""
    return np.maximum(np.round(np.clip((p - be) / (1.0 - be), 0.0, 1.0) / step) * step, step)


def split_sizes(d: pd.DataFrame, oof: pd.DataFrame, vol: pd.Series, method: str, prob_col: str, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Hai thành phần size (xác suất, rủi ro) cho test, và hệ số chuẩn hóa học từ các lệnh được giữ trong OOF của train."""
    pf = cfg["improve"]["portfolio"]
    step, (lo, hi) = float(pf["prob_step"]), pf["risk_clip"]
    oof = oof[oof["cv_fold"] >= 0]
    kept = oof[keep_oof(method, d, oof, cfg["meta_model"])]
    a_tr = prob_part(calibrate(prob_col, oof, kept["meta_prob"]), breakeven(oof, kept["side"]), step)
    med = float(kept["vol"].median())
    b_tr = np.clip(med / kept["vol"].to_numpy(), lo, hi)
    out = d[["split_id", "group_id", "ticker", "side"]].copy()
    out["keep"] = d[f"keep_{method}"].to_numpy()
    out["edge"] = (d[f"prob_{prob_col}"] - d["breakeven"]).to_numpy()
    out["a"] = prob_part(d[f"prob_{prob_col}"].to_numpy(), d["breakeven"].to_numpy(), step)
    out["b"] = np.clip(med / vol.loc[d.index].to_numpy(), lo, hi)
    out["norm_prob"], out["norm_risk"], out["norm_prob_risk"] = a_tr.mean(), b_tr.mean(), (a_tr * b_tr).mean()
    return out


def raw_size(e: pd.DataFrame, method: str, clip: float) -> np.ndarray:
    if method == "equal":
        return np.ones(len(e))
    x = {"prob": e["a"], "risk": e["b"], "prob_risk": e["a"] * e["b"]}[method] / e[f"norm_{method}"]
    return np.minimum(x.to_numpy(), clip)


def build_panel(cfg: Dict[str, Any], pool: Dict[str, Any]) -> Tuple[pd.DatetimeIndex, Dict[str, np.ndarray], np.ndarray]:
    """Giá của 30 mã trên một trục ngày chung từ sự kiện đầu tiên, và lợi suất mua và giữ chia đều."""
    bars, vol_col, cost = {}, str(cfg["triple_barrier"]["vol_col"]), build_backtest_config(cfg).one_way_cost_rate
    for t, s in pool["sources"].items():
        bars[t] = s["bars"][s["bars"].index >= s["data"].x.index[0]]
    index = pd.DatetimeIndex(sorted(set().union(*[b.index for b in bars.values()])))
    panel = {k: pd.DataFrame({t: b[k] for t, b in bars.items()}).reindex(index).to_numpy(dtype=np.float64) for k in ("Open", "High", "Low", "Close")}
    panel["vol"] = np.nan_to_num(pd.DataFrame({t: b[vol_col] for t, b in bars.items()}).reindex(index).to_numpy(dtype=np.float64))
    market = pd.concat([pd.Series(buy_hold_returns(b, cost), b.index) for b in bars.values()], axis=1).mean(axis=1).reindex(index).to_numpy()
    return index, panel, market


def run_one(size: np.ndarray, edge: np.ndarray, brake: bool, cost: float | None = None) -> Dict[str, Any]:
    s = _STATE
    shape = s["panel"]["Close"].shape
    full, prio = np.zeros(shape), np.zeros(shape)
    full[s["row"], s["col"]], prio[s["row"], s["col"]] = size, edge
    pf = s["pf"]
    return simulate_portfolio(s["panel"], full, prio, s["barrier"], s["vdays"], int(pf["max_positions"]), float(pf["max_gross"]),
                              s["cost"] if cost is None else cost, s["capital"],
                              (float(pf["dd_soft_limit"]), float(pf["dd_hard_limit"]), int(pf["brake_restart_days"]), float(pf["brake_restart_level"])) if brake else None)


def _init(state: Dict[str, Any]) -> None:
    _STATE.update(state)


def _null_chunk(start: int, stop: int) -> np.ndarray:
    """Mốc ngẫu nhiên: giữ số lệnh, chiều và phần size theo xác suất, nhưng gán chúng cho sự kiện bất kỳ. Phần size theo rủi ro đi theo sự kiện."""
    s, out = _STATE, np.empty((stop - start, len(LABELS), 2))
    clip = float(s["pf"]["size_clip"])
    for i, k in enumerate(range(start, stop)):
        perm = np.random.default_rng([s["seed"], 38, k]).permutation(len(s["row"]))
        for j, m in enumerate(LABELS):
            rets = []
            for e in s["paths"]:
                x = e.assign(a=e["a"].to_numpy()[perm], norm_prob=e["norm_prob"].to_numpy()[perm])
                sign = np.where(e["keep"], e["side"], 0).astype(float)[perm]
                rets.append(run_one(sign * raw_size(x, m, clip), e["edge"].to_numpy()[perm], True)["returns"])
            out[i, j] = [np.median(v) for v in ratios(np.array(rets), s["market"])]
    return out


def plot_portfolio(index: pd.DatetimeIndex, daily: Dict[str, np.ndarray], market: np.ndarray, summary: Dict[str, Dict[str, Any]], chosen: str) -> Any:
    pl.apply_style()
    fig, (a, b) = pl.plt.subplots(1, 2, figsize=(10.0, 3.9), gridspec_kw={"width_ratios": [1.35, 1]})
    for m, color in zip(LABELS, (pl.GREY, pl.AQUA, pl.ORANGE, pl.BLUE)):
        a.plot(index, 100 * np.median(np.cumprod(1 + daily[f"{m}_brake"], axis=1), axis=0), lw=1.6, color=color, label=LABELS[m])
    a.plot(index, 100 * np.cumprod(1 + market), lw=1.2, ls="--", color=pl.TEXT, label="Mua và giữ 30 mã")
    a.set_ylabel("Giá trị danh mục (đầu kỳ = 100)")
    a.set_title("Đường vốn trung vị 5 path, có phanh")
    a.legend(fontsize=7.5)
    y = np.arange(len(LABELS))[::-1]
    b.barh(y + 0.19, [100 * summary[f"{m}_no_brake"]["max_drawdown_worst"] for m in LABELS], 0.36, color=pl.GREY, label="Không phanh")
    b.barh(y - 0.19, [100 * summary[f"{m}_brake"]["max_drawdown_worst"] for m in LABELS], 0.36, color=pl.BLUE, label="Có phanh, khởi động lại")
    b.axvline(15, color=pl.ORANGE, ls="--", lw=1.2, label="Giới hạn 15%")
    b.set_yticks(y, [LABELS[m] + (" *" if f"{m}_brake" == chosen else "") for m in LABELS])
    b.set_xlabel("Drawdown sâu nhất trong 5 path (%)")
    b.set_title("Phanh drawdown")
    b.grid(axis="y", visible=False)
    b.set_axisbelow(True)
    b.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.42, -0.16), handlelength=1.4, columnspacing=1.0)
    return pl.save_fig(fig, pl.figure_dir(BASE_DIR, 38), "01_danh_muc_30_ma")


def run_portfolio() -> Dict[str, Any]:
    cfg = load_config()
    imp, pf = cfg["improve"], cfg["improve"]["portfolio"]
    folder = out_dir(cfg, "step37")
    if not (folder / "calibration.json").exists():
        raise FileNotFoundError("Chưa có kết quả Bước 37. Vui lòng chạy steps/step37_calibrate_meta_probability.py trước.")
    prev = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
    method, (barrier, mode) = prev["chosen"], prev["labels"].split("_")
    prob_col = method if method in ("platt", "isotonic") else "platt"      # cách đặt ngưỡng không cho xác suất đã hiệu chỉnh
    print(f"[1/4] Tính size, tín hiệu: {method}, xác suất hiệu chỉnh: {prob_col}...", flush=True)
    pool = load_pool(cfg, barrier)
    n = pool["splitter"].get_n_splits()
    _, oofs, _ = load_pool_split(pool_folder(cfg, barrier, mode, pool), prev["features"], n)
    decisions = pd.read_parquet(folder / "decisions.parquet")
    sizes = pd.concat([split_sizes(d, oofs[oofs["split_id"] == s], pool["vol"], method, prob_col, cfg) for s, d in decisions.groupby("split_id")])
    order, matrix = pool["ticker"].index, pool["splitter"].path_matrix()
    paths: List[pd.DataFrame] = []
    for row in matrix:
        e = sizes[sizes["split_id"].to_numpy() == row[sizes["group_id"].to_numpy()]]
        paths.append(e.loc[order])                                          # lỗi ngay nếu có sự kiện bị thiếu
        if len(paths[-1]) != len(order):
            raise ValueError("Path không phủ đúng một lần mọi sự kiện.")

    index, panel, market = build_panel(cfg, pool)
    base = build_backtest_config(cfg)
    row = index.as_unit("us").searchsorted(order, side="right") - 1
    pt, sl = imp["side_labels"]["barriers"][barrier]
    state = dict(panel=panel, row=row, col=pd.Index(list(pool["sources"])).get_indexer(pool["ticker"]), paths=paths, market=market, pf=pf,
                 barrier=(float(pt), float(sl)), vdays=int(imp["side_labels"]["vertical_days"]), cost=base.one_way_cost_rate,
                 capital=base.initial_capital, seed=int(imp["random_state"]))
    _init(state)

    print("[2/4] Backtest danh mục, 4 cách x có/không phanh x 5 path...", flush=True)
    rows, daily, summary = [], {}, {}
    for m in LABELS:
        for brake in (True, False):
            name = f"{m}_{'brake' if brake else 'no_brake'}"
            res, free = [], []
            for p, e in enumerate(paths):
                size = np.where(e["keep"], e["side"], 0) * raw_size(e, m, float(pf["size_clip"]))
                res.append(run_one(size, e["edge"].to_numpy(), brake))
                free.append(run_one(size, e["edge"].to_numpy(), brake, cost=0.0)["returns"])
                rows.append({"config": name, "path_id": p, "mean_size": float(np.abs(size[size != 0]).mean()),
                             **{k: v for k, v in res[-1].items() if not isinstance(v, np.ndarray)}, "pnl": float(res[-1]["equity"][-1] - base.initial_capital)})
            daily[name] = np.array([r["returns"] for r in res])
            sr, ar = ratios(daily[name], market)
            ab = pd.DataFrame([alpha_beta(x, market, int(imp["trend_check"]["newey_west_lags"])) for x in daily[name]]).median()
            t = pd.DataFrame(rows).query("config == @name")
            for k, v in enumerate(sr):
                rows[len(rows) - len(sr) + k].update(sharpe=float(v), appraisal_ratio=float(ar[k]))
            summary[name] = {"sharpe": float(np.median(sr)), "sharpe_min": float(sr.min()), "sharpe_max": float(sr.max()),
                             "sharpe_before_costs": float(np.median(ratios(np.array(free), market)[0])), "appraisal_ratio": float(np.median(ar)),
                             "alpha_annual": float(ab["alpha_annual"]), "alpha_t": float(ab["alpha_t"]), "beta": float(ab["beta"]),
                             "max_drawdown_median": float(t["max_drawdown"].median()), "max_drawdown_worst": float(t["max_drawdown"].max()),
                             **{k: float(t[k].median()) for k in ("pnl", "costs", "turnover", "exposure", "avg_positions", "n_trades", "signals_skipped", "days_braked", "restarts", "mean_size")},
                             "max_positions": int(t["max_positions"].max())}

    n_perm, jobs = int(imp["trend_check"]["n_permutations"]), resolve_jobs(cfg)
    print(f"[3/4] So với {n_perm} lượt gán tín hiệu ngẫu nhiên...", flush=True)
    edges = np.linspace(0, n_perm, 4 * jobs + 1).astype(int)
    with ProcessPoolExecutor(jobs, initializer=_init, initargs=(state,)) as ex:
        null = np.concatenate(list(ex.map(_null_chunk, edges[:-1], edges[1:])))
    for j, m in enumerate(LABELS):
        s = summary[f"{m}_brake"]
        s.update(null_sharpe_median=float(np.median(null[:, j, 0])), null_appraisal_median=float(np.median(null[:, j, 1])),
                 p_sharpe=p_value(s["sharpe"], null[:, j, 0]), p_appraisal=p_value(s["appraisal_ratio"], null[:, j, 1]))
    chosen = max((f"{m}_brake" for m in LABELS), key=lambda k: summary[k]["appraisal_ratio"])
    bh = {"sharpe": float(ratios(market, market)[0][0]), "total_return": float(np.prod(1 + market) - 1)}
    eq = np.concatenate([[1.0], np.cumprod(1 + market)])
    bh["max_drawdown"] = float((1 - eq / np.maximum.accumulate(eq)).max())
    print(f"\nDanh mục 30 mã, trung vị 5 path (mua và giữ: Sharpe {bh['sharpe']:.2f}, drawdown {bh['max_drawdown']:.0%})")
    print(f"{'Cách đặt size':<32} | {'Sharpe':>6} | {'Trước phí':>9} | {'Appraisal':>9} | {'p':>5} | {'PnL':>9} | {'DD sâu nhất':>11} | {'Tỷ trọng':>8} | {'Khởi động lại':>13}")
    for k, s in summary.items():
        m, b = k.split("_brake")[0].removesuffix("_no"), "không phanh" if "no_brake" in k else "có phanh"
        print(f"{LABELS[m] + ', ' + b:<32} | {s['sharpe']:>6.2f} | {s['sharpe_before_costs']:>9.2f} | {s['appraisal_ratio']:>9.2f} | "
              f"{s.get('p_appraisal', float('nan')):>5.2f} | {s['pnl']:>9,.0f} | {s['max_drawdown_worst']:>11.1%} | {s['exposure']:>8.0%} | {s['restarts']:>13.0f}")
    print(f"Cách được chọn: {LABELS[chosen.removesuffix('_brake')]}")

    print("[4/4] Lưu kết quả...")
    out = out_dir(cfg, "step38")
    pd.DataFrame(rows).to_csv(out / "portfolio_paths.csv", index=False, encoding="utf-8-sig")
    log_trials(cfg, 38, pd.DataFrame({f"{k}|{p}": v[p] for k, v in daily.items() for p in range(len(v))}, index=index))
    pd.DataFrame({"buy_hold": market}, index=index).to_parquet(out / "buy_hold_returns.parquet")
    report = {"chosen": chosen, "signal": method, "probability": prob_col, "labels": prev["labels"], "summary": summary, "buy_hold": bh,
              "notes": ["Phanh giảm size lệnh mới từ drawdown 10%, dừng mở lệnh ở 15%, và đặt lại mốc đỉnh vốn sau 20 phiên liền size còn tối đa 1/4.",
                        "Phanh không đóng lệnh đang mở, nên drawdown tính từ đỉnh thật có thể vượt 15% một ít và tích lũy qua các lần khởi động lại."]}
    write_json(out / "portfolio.json", report)
    print(f"    -> {out}\n    -> {plot_portfolio(index, daily, market, summary, chosen)}")
    return report
