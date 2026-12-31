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

from src.ef3m import GaussianMixture2, fit_ef3m, mixture_moments
from src.sizing_concurrency import budget_position, concurrency_signals, count_open_bets, ef3m_position


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load((PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))


def make_path(side, hold=2, path_id=0) -> pd.DataFrame:
    idx = pd.bdate_range("2015-01-01", periods=len(side) + hold, tz="America/New_York")
    return pd.DataFrame(
        {"path_id": path_id, "raw_bet_signal": np.asarray(side, dtype=float), "t1": idx[hold:]},
        index=idx[: len(side)],
    )


@pytest.fixture(scope="module")
def long_path():
    rng = np.random.default_rng(2)
    return make_path(rng.choice([1, 1, 1, -1, 0], 260), hold=3)


@pytest.mark.parametrize("true", [(-2.0, 1.5, 0.7, 1.0, 0.3), (-1.0, 1.3, 0.5, 0.6, 0.25), (0.0, 3.0, 1.0, 1.0, 0.6)])
def test_ef3m_recovers_a_known_mixture(true):
    mu1, mu2, s1, s2, p = true
    rng, n = np.random.default_rng(0), 200_000
    x = np.where(rng.random(n) < p, rng.normal(mu1, s1, n), rng.normal(mu2, s2, n))
    fit = fit_ef3m(x)
    np.testing.assert_allclose([fit.mu1, fit.mu2, fit.sigma1, fit.sigma2, fit.p], true, atol=0.06)
    fitted = mixture_moments(fit.mu1, fit.mu2, fit.sigma1**2, fit.sigma2**2, fit.p)
    np.testing.assert_allclose(fitted[:4], [np.mean(x**k) for k in range(1, 5)], rtol=1e-6)


def test_ef3m_returns_none_without_variation():
    assert fit_ef3m(np.ones(50)) is None


def test_bets_are_open_from_t0_until_before_t1():
    path = make_path([1, 1, -1, 1], hold=2)
    c_long, c_short = count_open_bets(path["raw_bet_signal"].to_numpy(), path.index, path["t1"])
    assert c_long.tolist() == [1, 2, 1, 1]
    assert c_short.tolist() == [0, 0, 1, 1]


def test_budget_uses_only_the_maximum_seen_so_far():
    m = budget_position(np.array([1, 2, 1, 4, 2]), np.array([0, 0, 1, 0, 2]))
    np.testing.assert_allclose(m, [1, 1, 0.5 - 1, 1, 0.5 - 1])


def test_ef3m_position_follows_the_book_formula():
    rng = np.random.default_rng(3)
    c = rng.choice([-1, 0, 1, 2, 3], 121, p=[0.2, 0.1, 0.4, 0.2, 0.1])
    m, n_fits = ef3m_position(c, np.zeros(121), min_events=120, refit_every=20)
    mix = fit_ef3m(c[:120])
    f0, fc = mix.cdf(0), mix.cdf(float(c[120]))
    assert n_fits == 1 and (m[:120] == 0).all()
    assert m[120] == pytest.approx((fc - f0) / (1 - f0) if c[120] >= 0 else (fc - f0) / f0)


def test_mixture_cdf_is_a_distribution():
    mix = GaussianMixture2(-1.0, 1.0, 0.5, 0.5, 0.4)
    assert mix.cdf(-50) == pytest.approx(0) and mix.cdf(50) == pytest.approx(1)
    assert mix.cdf(0) == pytest.approx(0.4, abs=0.02)


@pytest.mark.parametrize("method", ["budget", "ef3m"])
def test_size_does_not_depend_on_later_events(long_path, cfg, method):
    full, cut = concurrency_signals(long_path, method, cfg), concurrency_signals(long_path.iloc[:200], method, cfg)
    pd.testing.assert_frame_equal(full.iloc[:200], cut, check_freq=False)


@pytest.mark.parametrize("method", ["budget", "ef3m"])
def test_bets_follow_the_signal_or_are_skipped(long_path, cfg, method):
    sig = concurrency_signals(long_path, method, cfg)
    side = np.sign(sig["raw_bet_signal"])
    assert sig["bet_size"].between(0, 1).all()
    assert (sig["bet_signal"] == side * sig["bet_size"]).all()
    against = side * sig["net_position"] <= 0
    assert against.any() and (sig.loc[against, "bet_size"] == 0).all()


def test_paths_are_sized_separately(long_path, cfg):
    other = make_path(np.ones(150), hold=5, path_id=1)
    both = concurrency_signals(pd.concat([long_path, other]), "ef3m", cfg)
    pd.testing.assert_frame_equal(
        both[both["path_id"] == 0], concurrency_signals(long_path, "ef3m", cfg), check_freq=False
    )

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))