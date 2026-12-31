"""Bước 39: tổng hợp mọi lần thử của Bước 35-38, tính PBO, DSR và so bản cuối với TBL cũ, với mua và giữ.

Mọi cấu hình đã chạy đều được đưa vào, kể cả cấu hình bị loại. Số lần thử N của DSR còn cộng thêm các lần thử ở
Project 3, 13 và 14. Không huấn luyện hay chọn lại gì ở bước này.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src import plotting as pl
from src.backtest import compute_deflated_sharpe_ratio
from src.cpcv_runner import BASE_DIR, load_config
from src.cscv import run_cscv
from src.improve_common import out_dir, write_json
from src.improve_eval import ratios
from src.sizing_compare import block_bootstrap_counts, sharpe_from_counts

STEPS = (35, 36, 37, 38)


def _read(cfg: Dict[str, Any], step: int, name: str) -> Dict[str, Any]:
    file = out_dir(cfg, f"step{step}") / name
    if not file.exists():
        script = next((BASE_DIR / "steps").glob(f"step{step}_*.py"))
        raise FileNotFoundError(f"Chưa có kết quả Bước {step}. Chạy steps/{script.name} trước.")
    return json.loads(file.read_text(encoding="utf-8"))


def load_trials(cfg: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    """cấu hình -> lợi suất ngày (cột là path). Bỏ cấu hình trùng hoàn toàn với một cấu hình của bước trước."""
    out = {}
    for step in STEPS:
        r = pd.read_parquet(out_dir(cfg, "trials") / f"step{step}_returns.parquet")
        info = json.loads((out_dir(cfg, "trials") / f"step{step}_trials.json").read_text(encoding="utf-8"))
        for c in info["configs"]:
            if c != info.get("duplicate_of_step36"):
                x = r[[k for k in r if k.split("|")[0] == c]]
                out[f"{step}:{c}"] = x.set_axis([int(k.split("|")[1]) for k in x], axis=1)
    index = next(iter(out.values())).index
    if any(not v.index.equals(index) or list(v) != list(next(iter(out.values()))) for v in out.values()):
        raise ValueError("Các lần thử không cùng trục ngày hoặc số path.")
    return out


def pbo_by_path(trials: Dict[str, pd.DataFrame], n_blocks: int) -> Dict[str, Any]:
    names, res = list(trials), []
    for p in next(iter(trials.values())):
        res.append(run_cscv(pd.DataFrame({k: v[p] for k, v in trials.items()}), n_blocks))
    picks = Counter(np.concatenate([r.selected for r in res]).tolist())
    total = sum(picks.values())
    return {"n_configs": len(names), "pbo_by_path": [round(r.pbo, 4) for r in res], "pbo_median": float(np.median([r.pbo for r in res])),
            "sharpe_train_median": float(np.median([np.median(r.sharpe_train) for r in res])),
            "sharpe_test_median": float(np.median([np.median(r.sharpe_test) for r in res])),
            "selected_share": {names[i]: round(k / total, 4) for i, k in picks.most_common()}}


def deflated(returns: pd.DataFrame, n_trials: int, variance: float) -> Dict[str, float]:
    """DSR của từng path rồi lấy trung vị. SR* đổi ra Sharpe năm hóa."""
    x = np.array([compute_deflated_sharpe_ratio(returns[p], n_trials, variance) for p in returns])
    return {"dsr_median": float(np.median(x[:, 0])), "dsr_min": float(x[:, 0].min()), "dsr_max": float(x[:, 0].max()),
            "sharpe_needed_annual": float(np.median(x[:, 1]) * np.sqrt(252))}


def bootstrap_sharpe(series: Dict[str, np.ndarray], o_cfg: Dict[str, Any], seed: int) -> Dict[str, np.ndarray]:
    """Sharpe trung vị các path trong từng lượt bốc khối ngày. Mọi chuỗi dùng chung các ngày được bốc."""
    n = len(next(iter(series.values())))
    counts = block_bootstrap_counts(n, int(o_cfg["bootstrap_block"]), int(o_cfg["n_bootstrap"]), seed)
    return {k: np.median(sharpe_from_counts(counts, np.asarray(v).reshape(n, -1), 252.0), axis=1) for k, v in series.items()}


def _ci(x: np.ndarray) -> List[float]:
    return [round(float(v), 4) for v in np.quantile(x, [0.025, 0.975])]


def plot_journey(rows: pd.DataFrame, buy_hold: float) -> Any:
    pl.apply_style()
    fig, ax = pl.plt.subplots(figsize=(7.8, 0.52 * len(rows) + 1.5))
    y = np.arange(len(rows))[::-1]
    ax.hlines(y, rows["ci_low"], rows["ci_high"], color=pl.BLUE, lw=2, alpha=0.45, label="Khoảng tin cậy 95%")
    ax.scatter(rows["sharpe"], y, s=46, color=pl.BLUE, zorder=3, label="Sharpe sau phí")
    ax.scatter(rows["appraisal_ratio"], y, s=40, marker="D", color=pl.ORANGE, zorder=3, label="Appraisal ratio (đã trừ thị trường)")
    ax.axvline(0, color=pl.TEXT, lw=0.8)
    ax.axvline(buy_hold, color=pl.GREY, ls="--", lw=1.3, label=f"Mua và giữ 30 mã ({pl.vn_number(buy_hold)})")
    ax.set_yticks(y, rows["label"])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_title("Danh mục 30 mã qua từng bước cải tiến (giai đoạn phát triển, trung vị 5 path)")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.09))
    path = pl.figure_dir(BASE_DIR, 39) / "01_hanh_trinh_cai_tien.png"
    fig.tight_layout()
    fig.savefig(path, dpi=pl.FIG_DPI, bbox_inches="tight")
    pl.plt.close(fig)
    return path


def run_report() -> Dict[str, Any]:
    cfg = load_config()
    o_cfg, seed = cfg["improve"]["overfit"], int(cfg["improve"]["random_state"])
    print("[1/3] Gom mọi lần thử...", flush=True)
    s35, s36, s37, s38 = (_read(cfg, s, f) for s, f in zip(STEPS, ("side_labels.json", "pooled.json", "calibration.json", "portfolio.json")))
    trials = load_trials(cfg)
    index = next(iter(trials.values())).index
    old = pd.read_parquet(out_dir(cfg, "step35") / "old_tbl_portfolio_returns.parquet")
    bh = pd.read_parquet(out_dir(cfg, "step38") / "buy_hold_returns.parquet")["buy_hold"]
    if not (old.index.equals(index) and bh.index.equals(index)):
        raise ValueError("Mốc so sánh không cùng trục ngày với các lần thử.")
    final = f"38:{s38['chosen']}"

    print(f"[2/3] PBO, DSR trên {len(trials)} cấu hình mới và {o_cfg['prior_trials']} lần thử trước đó...", flush=True)
    pbo = pbo_by_path(trials, int(o_cfg["n_blocks"]))
    daily_sr = np.array([np.median([v[p].mean() / v[p].std() if v[p].std() > 0 else 0.0 for p in v]) for v in trials.values()])
    n_trials, variance = len(trials) + int(o_cfg["prior_trials"]), float(daily_sr.var(ddof=1))
    dsr = {"n_trials": n_trials, "trial_sharpe_std_annual": float(np.sqrt(variance * 252)), **deflated(trials[final], n_trials, variance)}
    psr = deflated(trials[final], 1, variance)["dsr_median"]

    k37 = s37["chosen"]
    stages: List[Tuple[str, pd.DataFrame]] = [("TBL cũ", old), ("Bước 2: nhãn riêng từng chiều", trials[f"35:{s35['chosen']}"]),
                                              ("Bước 3: học chung 30 mã", trials[f"36:{s36['chosen']}"]),
                                              ("Bước 4: ngưỡng và hiệu chỉnh", trials[f"36:{s36['chosen']}"] if k37 == "walk_forward" else trials[f"37:{k37}"]),
                                              ("Bước 5: size cấp danh mục", trials[final])]
    boot = bootstrap_sharpe({**{k: v.to_numpy() for k, v in stages}, "bh": bh.to_numpy()}, o_cfg, seed)
    rows = []
    for name, r in stages:
        sr, ar = ratios(r.to_numpy().T, bh.to_numpy())
        lo, hi = _ci(boot[name])
        rows.append({"label": name, "sharpe": float(np.median(sr)), "ci_low": lo, "ci_high": hi, "appraisal_ratio": float(np.median(ar))})
    table = pd.DataFrame(rows)
    last = stages[-1][0]
    compare = {"final_minus_old_tbl": {"sharpe": float(table["sharpe"].iloc[-1] - table["sharpe"].iloc[0]), "ci95": _ci(boot[last] - boot["TBL cũ"])},
               "final_minus_buy_hold": {"sharpe": float(table["sharpe"].iloc[-1] - ratios(bh.to_numpy(), bh.to_numpy())[0][0]), "ci95": _ci(boot[last] - boot["bh"])}}
    buy_hold = float(ratios(bh.to_numpy(), bh.to_numpy())[0][0])
    print(f"\n{'Danh mục 30 mã':<34} | {'Sharpe':>6} | {'KTC 95%':>15} | {'Appraisal':>9}")
    for r in rows:
        print(f"{r['label']:<34} | {r['sharpe']:>6.2f} | {r['ci_low']:>6.2f} đến {r['ci_high']:>4.2f} | {r['appraisal_ratio']:>9.2f}")
    print(f"Mua và giữ: Sharpe {buy_hold:.2f}")
    for k, v in (("Bản cuối so với TBL cũ", compare["final_minus_old_tbl"]), ("Bản cuối so với mua và giữ", compare["final_minus_buy_hold"])):
        print(f"{k}: chênh lệch Sharpe {v['sharpe']:+.2f}, KTC 95% từ {v['ci95'][0]:.2f} đến {v['ci95'][1]:.2f}")
    print(f"PBO trung vị {pbo['pbo_median']:.0%} trên {pbo['n_configs']} cấu hình. DSR bản cuối {dsr['dsr_median']:.2f} với N = {n_trials} "
          f"(cần trên 0,95; Sharpe tối thiểu {dsr['sharpe_needed_annual']:.2f}). PSR không trừ số lần thử {psr:.2f}")

    print("[3/3] Lưu kết quả...")
    out = out_dir(cfg, "step39")
    table.to_csv(out / "journey.csv", index=False, encoding="utf-8-sig")
    report = {"final": final, "stages": rows, "comparison": compare, "buy_hold_sharpe": buy_hold, "pbo": pbo, "dsr_final": dsr, "psr_final_median": psr,
              "trial_list": list(trials), "choices": {"step35": s35["chosen"], "step36": s36["chosen"], "step37": k37, "step38": s38["chosen"]},
              "notes": ["Chỉ dùng dữ liệu trước cv.oos_start_date. Dữ liệu 2023-2025 không được mở.",
                        "Danh sách 30 mã là Dow Jones hiện tại nên có thiên lệch sống sót; mua và giữ cũng hưởng thiên lệch này.",
                        "Phương sai Sharpe giữa các lần thử chỉ tính trên các cấu hình mới, vì các lần thử cũ chạy trên AAPL."]}
    write_json(out / "summary.json", report)
    print(f"    -> {out}\n    -> {plot_journey(table, buy_hold)}")
    return report
