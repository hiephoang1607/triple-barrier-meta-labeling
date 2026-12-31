"""Bước 29 (13.5): kiểm soát rủi ro cho mọi cách đặt size.

- Tối đa 12 lệnh cùng mở.
- Chỉ đổi size của lệnh đang mở khi lệch quá ngưỡng min_resize (chỉ ảnh hưởng hai cách size động).
- Drawdown vượt 10%: size giảm tuyến tính, về 0 tại 15%, tức ngừng mở lệnh. Drawdown tính từ giá đóng
  cửa phiên trước. Lệnh size cố định đang mở vẫn giữ tới khi chạm rào, nên drawdown có thể vượt 15%.
  Không có quy tắc khởi động lại: khi đã dừng, chỉ các lệnh còn mở mới đưa drawdown về dưới 15%.

Chạy ở hai mức vốn: mức thật của Bước 25-28, và mức thử với vốn mỗi lệnh lớn hơn để xem phanh hoạt động.
File này không chạy trực tiếp, hãy chạy steps/step29_control_sizing_risk.py.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any, Dict, List, Tuple

import pandas as pd

from src.backtest import BacktestConfig
from src.cpcv_backtest import _session_date, dev_bars
from src.cpcv_runner import BASE_DIR, load_config, resolve_jobs
from src.sizing_backtest import METHOD_LABELS, backtest_sizing, load_path_signals
from src.sizing_methods import all_methods, build_method
from src.sizing_probability import attach_train_win_rate

# (kịch bản, nhân vốn mỗi lệnh, bật kiểm soát)
SCENARIOS = {
    "actual_off": (False, False),
    "actual_on": (False, True),
    "stress_off": (True, False),
    "stress_on": (True, True),
}
_DATA: Dict[str, Any] = {}


def with_risk_controls(config: BacktestConfig, cfg: Dict[str, Any]) -> BacktestConfig:
    r = cfg["sizing"]["risk"]
    return replace(
        config,
        min_resize=float(r["min_resize"]),
        dd_soft_limit=float(r["dd_soft_limit"]),
        dd_hard_limit=float(r["dd_hard_limit"]),
    )


def scenario_config(config: BacktestConfig, scenario: str, cfg: Dict[str, Any]) -> BacktestConfig:
    stress, controls = SCENARIOS[scenario]
    if stress:
        scaled = config.unit_fraction * float(cfg["sizing"]["risk"]["stress_scale"])
        config = replace(config, position_fraction=min(1.0, scaled))
    return with_risk_controls(config, cfg) if controls else config


def _load() -> None:
    cfg = load_config()
    _DATA.update(
        cfg=cfg,
        paths=attach_train_win_rate(load_path_signals(cfg), cfg),
        bars=dev_bars(pd.read_parquet(BASE_DIR / cfg["data"]["volatility_path"]), cfg),
    )


def _run_method(method: str) -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]:
    """Tiến trình con: một cách đặt size ở cả bốn kịch bản."""
    cfg, bars = _DATA["cfg"], _DATA["bars"]
    signals, config, resize = build_method(_DATA["paths"], method, cfg)
    vol_col = str(cfg["triple_barrier"]["vol_col"])
    return {
        s: backtest_sizing(signals, bars, scenario_config(config, s, cfg), vol_col, make_resize=resize)
        for s in SCENARIOS
    }


def _print_scenarios(table: pd.DataFrame, methods: List[str], prefix: str) -> None:
    print("-" * 98)
    print(f"{'':<22} | {'Drawdown lớn nhất (trung vị / tệ nhất)':^39} | {'PnL trung vị ($)':^19} | {'Path bị':>8}")
    print(f"{'Cách đặt size':<22} | {'chưa kiểm soát':>19} {'có kiểm soát':>19} | {'chưa':>9} {'có':>9} | "
          f"{'phanh':>8}")
    print("-" * 98)
    for m in methods:
        off, on = table.loc[(f"{prefix}_off", m)], table.loc[(f"{prefix}_on", m)]
        dd = [f"{t['max_drawdown'].median():.1%} / {t['max_drawdown'].max():.1%}" for t in (off, on)]
        print(f"{METHOD_LABELS[m]:<22} | {dd[0]:>19} {dd[1]:>19} | {off['net_pnl'].median():>9,.0f} "
              f"{on['net_pnl'].median():>9,.0f} | {int(on['days_braked'].gt(0).sum()):>5}/{len(on)}")
    print("-" * 98)


def run_risk_controls() -> pd.DataFrame:
    cfg = load_config()
    p13, methods = cfg["sizing"], all_methods(cfg)
    r = p13["risk"]
    jobs = min(resolve_jobs(cfg), len(methods))
    print(f"[1/3] Backtest {len(methods)} cách đặt size x {len(SCENARIOS)} kịch bản, {jobs} tiến trình",
          flush=True)
    with ProcessPoolExecutor(max_workers=jobs, initializer=_load) as pool:
        results = dict(zip(methods, pool.map(_run_method, methods)))
    ordered = pd.concat(
        {(s, m): results[m][s][0] for s in SCENARIOS for m in methods}, names=["scenario", "method"]
    )
    table = ordered.sort_index()

    print(f"\n[2/3] MỨC VỐN THẬT (Bước 25-28), ngưỡng đổi size {r['min_resize']}, "
          f"drawdown {r['dd_soft_limit']:.0%} / {r['dd_hard_limit']:.0%}")
    _print_scenarios(table, methods, "actual")
    turnover = table["annual_turnover"].groupby(level=["scenario", "method"]).median()
    resizes = table["n_resizes"].groupby(level=["scenario", "method"]).sum()
    for m in p13["dynamic_methods"]:
        print(f"{METHOD_LABELS[m]}: số lần đổi size {resizes['actual_off', m]:,.0f} -> "
              f"{resizes['actual_on', m]:,.0f}, turnover {turnover['actual_off', m]:.2f} -> "
              f"{turnover['actual_on', m]:.2f} lần/năm")
    print(f"\nBẢN THỬ PHANH: vốn mỗi lệnh x{r['stress_scale']}, không đòn bẩy")
    _print_scenarios(table, methods, "stress")
    print(f"Số lệnh mở cuối phiên nhiều nhất ở mọi kịch bản: {int(table['max_active_bets'].max())} "
          f"(giới hạn {p13['max_concurrent_positions']})")

    print("\n[3/3] Lưu bảng, lợi suất ngày và báo cáo")
    table_file, report_file = BASE_DIR / p13["risk_table_path"], BASE_DIR / p13["risk_report_path"]
    table_file.parent.mkdir(parents=True, exist_ok=True)
    ordered.to_csv(table_file, encoding="utf-8-sig")  # utf-8-sig để Excel mở đúng
    for m in methods:
        results[m]["actual_on"][1].to_parquet(BASE_DIR / p13["risk_returns_path"].format(method=m))
    summary: Dict[str, Any] = {}
    for s in SCENARIOS:
        summary[s] = {}
        for m in methods:
            t = table.loc[(s, m)]
            summary[s][m] = {
                "median_net_pnl": round(float(t["net_pnl"].median()), 2),
                "median_sharpe": round(float(t["sharpe"].median()), 4),
                "median_max_drawdown": round(float(t["max_drawdown"].median()), 6),
                "worst_max_drawdown": round(float(t["max_drawdown"].max()), 6),
                "paths_drawdown_above_hard_limit": int(t["max_drawdown"].gt(float(r["dd_hard_limit"])).sum()),
                "median_annual_turnover": round(float(t["annual_turnover"].median()), 4),
                "max_active_bets": int(t["max_active_bets"].max()),
            }
            if SCENARIOS[s][1]:
                summary[s][m].update(
                    paths_braked=int(t["days_braked"].gt(0).sum()),
                    paths_stopped=int(t["days_stopped"].gt(0).sum()),
                    median_days_braked=float(t["days_braked"].median()),
                )
    bars_index = results[methods[0]]["actual_on"][1].index
    report = {
        "controls": {**r, "max_concurrent_positions": int(p13["max_concurrent_positions"])},
        "period": {"start": _session_date(bars_index[0]), "end": _session_date(bars_index[-1]),
                   "trading_days": len(bars_index)},
        "n_paths": int(table.index.get_level_values("path_id").nunique()),
        "summary": summary,
        "notes": [
            "actual: vốn mỗi lệnh như Bước 25-28. stress: vốn mỗi lệnh nhân stress_scale, chỉ để thử phanh.",
            "off: chưa kiểm soát. on: có ngưỡng đổi size và phanh drawdown.",
            "Phanh không đóng lệnh đang mở của các cách size cố định, nên drawdown có thể vượt 15%.",
            "Các path dùng chung dữ liệu nên không phải quan sát độc lập.",
        ],
    }
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"      -> {table_file}\n      -> {report_file}")
    print(f"      -> {BASE_DIR / p13['risk_returns_path'].format(method='*')} ({len(methods)} file)")
    return table
