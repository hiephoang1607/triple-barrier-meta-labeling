from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.sizing_compare import (
    block_bootstrap_counts,
    compare_methods,
    pnl_from_counts,
    sharpe_from_counts,
    sizing_pbo,
    view_scale,
)


@pytest.fixture(scope="module")
def cfg():
    c = yaml.safe_load((PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    c["sizing"]["compare"]["n_bootstrap"] = 300
    return c


@pytest.fixture(scope="module")
def data():
    """fixed; double = đúng fixed nhân 2; better = fixed cộng thêm lãi đều; các path khác nhau."""
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2015-01-01", periods=800, tz="America/New_York")
    base = pd.DataFrame(rng.normal(3e-5, 4e-4, (800, 5)), index=idx, columns=[f"path_{i:02d}" for i in range(5)])
    returns = {"fixed": base, "budget": base * 2, "ef3m": base + 1e-4}
    exposure = {"fixed": 0.004, "budget": 0.008, "ef3m": 0.004}
    table = pd.concat({
        m: pd.DataFrame({"avg_gross_exposure": e, "max_gross_exposure": 5 * e}, index=pd.RangeIndex(5, name="path_id"))
        for m, e in exposure.items()
    }, names=["method"])
    return table, returns


def test_bootstrap_draws_whole_blocks():
    w = block_bootstrap_counts(100, 10, 50, 0)
    assert w.shape == (50, 100) and (w.sum(axis=1) == 100).all()
    np.testing.assert_array_equal(w, block_bootstrap_counts(100, 10, 50, 0))
    single = block_bootstrap_counts(100, 100, 5, 1)  # Một khối phủ hết thì trả về đúng dữ liệu gốc
    assert (single == 1).all()


def test_pnl_and_sharpe_match_direct_computation(data):
    r = data[1]["fixed"].to_numpy()
    once = np.ones((1, len(r)))
    np.testing.assert_allclose(pnl_from_counts(once, r, 1e5)[0], 1e5 * (np.prod(1 + r, axis=0) - 1))
    np.testing.assert_allclose(
        sharpe_from_counts(once, r, 252)[0], r.mean(axis=0) / r.std(axis=0, ddof=1) * np.sqrt(252)
    )


def test_bigger_bets_alone_are_not_an_improvement(data, cfg):
    """Nhân đôi mọi lệnh: PnL thô tăng gấp đôi, nhưng ở cùng vốn hoặc cùng rủi ro thì không hơn gì."""
    out = compare_methods(*data, cfg).loc["budget"]
    assert out.loc["raw", "gain"] > 0.5
    for view in ("exposure", "risk"):
        assert out.loc[view, "median_scale"] == pytest.approx(0.5)
        assert out.loc[view, ["gain", "gain_ci_low", "gain_ci_high"]].to_numpy() == pytest.approx(0, abs=1e-9)
    assert out["sharpe_change"].to_numpy() == pytest.approx(0, abs=1e-9)


def test_a_real_improvement_is_detected(data, cfg):
    out = compare_methods(*data, cfg).loc["ef3m"]
    for view in ("raw", "exposure", "risk"):
        assert out.loc[view, "gain_ci_low"] > 0
        assert out.loc[view, "gain_ci_low"] <= out.loc[view, "gain"] <= out.loc[view, "gain_ci_high"]
        assert out.loc[view, "paths_above_baseline"] == 5
    assert out["sharpe_change_ci_low"].min() > 0


def test_unused_method_gets_zero_scale(data):
    table, returns = data
    idle = {**returns, "budget": returns["fixed"] * 0}
    assert (view_scale("risk", "budget", table, idle) == 0).all()
    with pytest.raises(ValueError):
        view_scale("other", "budget", table, returns)


def test_pbo_is_low_when_one_method_is_truly_better(data):
    out = sizing_pbo(data[1], data[1]["fixed"].index[40], n_blocks=8, ann=252)
    assert out["pbo_median"] == 0 and out["n_configs"] == 3
    assert out["selected_share"]["ef3m"] == 1
    assert out["n_combinations_per_path"] == 70

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))