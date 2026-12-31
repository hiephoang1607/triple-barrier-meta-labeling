from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fast_sfi import SingleFeatureForest


def make_forest(classes=(-1, 1), max_samples=0.42, n=260):
    rng = np.random.default_rng(1)
    y = rng.choice(classes, n)
    return SingleFeatureForest(y, rng.exponential(1, n), 60, 3, 0.05, max_samples, 907), y, rng


@pytest.mark.parametrize("classes, max_samples", [((-1, 1), 0.42), ((-1, 0, 1), 0.42), ((-1, 1), None)])
def test_fast_forest_equals_random_forest_bit_for_bit(classes, max_samples):
    forest, y, rng = make_forest(classes, max_samples)
    for k in range(12):
        # Cột liên tục, cột nhiều giá trị trùng nhau, cột hằng số và cột có tín hiệu
        a = np.zeros(len(y)) if k == 5 else np.round(rng.normal(size=len(y)), k % 4) + 0.4 * y * (k % 3 == 0)
        b = np.round(rng.normal(size=70), k % 4)
        assert np.array_equal(forest.predict_proba(a, b), forest._sklearn(a, b))
    assert forest.use_fast is True


def test_falls_back_when_fast_path_breaks_or_disagrees(monkeypatch):
    for broken in (lambda self, a, b: np.zeros((len(b), 2)), lambda self, a, b: 1 / 0):
        monkeypatch.setattr(SingleFeatureForest, "_fast", broken)
        forest, y, rng = make_forest()
        a, b = rng.normal(size=len(y)), rng.normal(size=50)
        for _ in range(2):
            assert np.array_equal(forest.predict_proba(a, b), forest._sklearn(a, b))
        assert forest.use_fast is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
