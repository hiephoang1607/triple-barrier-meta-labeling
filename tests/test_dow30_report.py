from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.dow30_report as rep
from src.cpcv_runner import load_config


@pytest.fixture(scope="module")
def loaded():
    try:
        return rep._load(load_config())
    except FileNotFoundError as e:
        pytest.skip(str(e))


def test_summary_matches_path_table(loaded):
    s, p = rep.build_summary(loaded), loaded["paths"]
    med = p.groupby("ticker")["sharpe"].median()
    assert s["net_sharpe_positive"]["positive"] == (med > 0).sum()
    assert s["ticker_median_sharpe"]["median"] == pytest.approx(med.median(), abs=1e-4)
    assert s["reference"]["rank"] == med.rank(ascending=False)["AAPL"]
    assert s["reference"]["others_median"] == pytest.approx(med.drop("AAPL").median(), abs=1e-4)
    # Số path hơn mua và giữ, đếm lại từ Sharpe của từng path
    bh = {t: v["buy_and_hold"]["annualized_sharpe"] for t, v in loaded["report"]["tickers"].items()}
    assert s["buy_and_hold"]["paths_beating"] == (p["sharpe"] > p["ticker"].map(bh)).sum()
    json.dumps(s, allow_nan=False)


def test_sign_test_direction():
    assert rep._share_positive(pd.Series([1.0] * 10))["sign_test_p_greater"] == pytest.approx(0.5**10, abs=1e-4)
    assert rep._share_positive(pd.Series([-1.0] * 10))["sign_test_p_greater"] == 1.0


def test_mixed_runs_and_oos_periods_are_refused(loaded, tmp_path, monkeypatch):
    cfg = load_config()
    monkeypatch.setattr(rep, "BASE_DIR", tmp_path)
    cfg["dow30"] = {**cfg["dow30"], "path_table_path": "p.csv", "cpcv_report_path": "r.json"}

    def save(paths, report):
        paths.to_csv(tmp_path / "p.csv", index=False)
        (tmp_path / "r.json").write_text(json.dumps(report), encoding="utf-8")

    save(loaded["paths"], loaded["report"])
    rep._load(cfg)
    save(loaded["paths"].assign(sharpe=lambda x: x["sharpe"] + 0.1), loaded["report"])
    with pytest.raises(RuntimeError, match="cùng một lần chạy"):
        rep._load(cfg)
    save(loaded["paths"][loaded["paths"]["ticker"] != "IBM"], loaded["report"])
    with pytest.raises(RuntimeError, match="không khớp"):
        rep._load(cfg)
    late = copy.deepcopy(loaded["report"])
    late["tickers"]["KO"]["period"]["end"] = "2023-01-03"
    save(loaded["paths"], late)
    with pytest.raises(RuntimeError, match="OOS"):
        rep._load(cfg)


def test_figures_are_written(loaded, tmp_path):
    files = rep.plot_report(loaded, rep.build_summary(loaded), tmp_path)
    assert len(files) == 2 and all(f.stat().st_size > 10_000 for f in files)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))