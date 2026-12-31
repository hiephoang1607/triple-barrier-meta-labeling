from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cpcv import CombinatorialPurgedCV, audit_cpcv
from src.cpcv_embargo import RandomDropSplitter, compare_with_placebo, dropped_by_embargo
from src.cpcv_runner import load_config, run_fingerprint


def make_cv(embargo_days: int) -> CombinatorialPurgedCV:
    bars = pd.bdate_range("2015-01-01", periods=600, tz="UTC")
    start = np.arange(0, 590, 3)
    t1 = pd.Series(bars[start + 5], index=bars[start])
    return CombinatorialPurgedCV(6, 2, t1, bars, purge_days=5, embargo_days=embargo_days)


def test_longer_embargo_passes_audit_and_only_removes_events_after_test():
    a, b = make_cv(1), make_cv(20)
    assert audit_cpcv(b).passed
    drops = dropped_by_embargo(a, b)
    assert drops[-1] == 0 and min(drops[:-1]) > 0  # test ở cuối chuỗi thì không có gì phía sau để bỏ
    for s in range(a.get_n_splits()):
        (tr_a, te), (tr_b, _) = a.split_indices(s), b.split_indices(s)
        ends = [a.t1_pos_[te[np.isin(a.group_ids[te], blk)]].max() for blk in a.test_blocks(s)]
        for i in np.setdiff1d(tr_a, tr_b):
            assert any(6 < a.t0_pos_[i] - e <= 25 for e in ends)


def test_random_drop_removes_exact_count_from_train_only():
    cv = make_cv(1)
    tr, te = cv.split_indices(4)
    one, one_te = RandomDropSplitter(cv, 7, [42, 4, 0]).split_indices(4)
    again, _ = RandomDropSplitter(cv, 7, [42, 4, 0]).split_indices(4)
    other, _ = RandomDropSplitter(cv, 7, [42, 4, 1]).split_indices(4)
    assert len(one) == len(tr) - 7 and np.isin(one, tr).all() and (np.diff(one) > 0).all()
    assert np.array_equal(one_te, te) and np.array_equal(one, again) and not np.array_equal(one, other)


def test_placebo_range_flags_only_changes_beyond_noise():
    noise = 0.5 + np.linspace(-0.01, 0.01, 21)
    assert not compare_with_placebo(0.5, 0.505, noise)["outside_placebo_range"]
    far = compare_with_placebo(0.5, 0.45, noise)
    assert far["outside_placebo_range"] and far["change"] == pytest.approx(-0.05)


def test_embargo_override_gets_its_own_folder_and_keeps_the_original():
    cfg = load_config()
    assert run_fingerprint(load_config(20), "pilot") != run_fingerprint(cfg, "pilot")
    assert run_fingerprint(load_config(cfg["cpcv"]["embargo_days"]), "pilot") == run_fingerprint(cfg, "pilot")

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))