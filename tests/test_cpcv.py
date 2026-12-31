from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cpcv import CombinatorialPurgedCV, audit_cpcv
from src.cpcv_pipeline import (
    assemble_path_signals,
    lookup_meta_labels,
    make_splitter,
    prepare_cpcv_data,
    run_cpcv_split,
)
from src.cpcv_runner import data_digest
from src.cv import get_train_times
from src.models import derive_meta_labels


@pytest.fixture(scope="module")
def events_t1():
    """860 sự kiện, nhãn dài ngẫu nhiên 1-20 phiên nên chồng lấn nhiều."""
    rng = np.random.default_rng(0)
    bars = pd.bdate_range("2014-01-02", periods=2400, tz="America/New_York")
    pos = np.sort(rng.choice(2370, size=860, replace=False))
    t1 = pd.Series(bars[pos + rng.integers(1, 21, size=860)], index=bars[pos], name="t1")
    return t1, bars


def test_full_configuration_has_3003_splits_and_1001_paths(events_t1):
    t1, bars = events_t1
    cv = CombinatorialPurgedCV(15, 5, t1, bars, purge_days=5, embargo_days=1)
    report = audit_cpcv(cv)
    assert report.n_splits == 3003
    assert report.n_paths == 1001
    assert report.overlap_violations == 0
    assert report.purge_gap_violations == 0
    assert report.embargo_violations == 0
    assert report.predictions_per_event_min == report.predictions_per_event_max == 1001
    assert report.paths_cover_all_groups and report.each_prediction_used_once
    assert report.passed


def test_matches_independent_afml_purge(events_t1):
    """Với purge = embargo = 0, train phải trùng kết quả purge."""
    t1, bars = events_t1
    t1 = t1.iloc[:240]
    cv = CombinatorialPurgedCV(6, 2, t1, bars, purge_days=0, embargo_days=0)
    for sid in (0, 6, 14):
        tr, te = cv.split_indices(sid)
        expected = get_train_times(t1.drop(t1.index[te]), t1.iloc[te])
        # Bộ chia purge theo cả khối nên chỉ có thể chặt hơn, không bao giờ lỏng hơn
        assert set(t1.index[tr]) <= set(expected.index)
        extra = expected.index.difference(t1.index[tr])
        blocks = [np.isin(cv.group_ids, b) for b in cv.test_blocks(sid)]
        for t0 in extra:
            assert any(t0 <= t1[m].max() and t1[t0] >= t1.index[m].min() for m in blocks)


def test_purge_and_embargo_boundaries_are_exact():
    """Nhãn dài đúng 1 phiên, mỗi phiên một sự kiện: đếm được chính xác số mẫu bị loại."""
    bars = pd.bdate_range("2020-01-01", periods=101)
    t1 = pd.Series(bars[1:], index=bars[:-1])
    cv = CombinatorialPurgedCV(5, 1, t1, bars, purge_days=5, embargo_days=2)
    tr, te = cv.split_indices(2)  # test phủ sự kiện 40..59, nhãn kết thúc ở phiên 60
    assert (te[0], te[-1]) == (40, 59)
    # Trước: cần t1 < 40 - 5 -> t0 <= 33. Sau: cần t0 > 60 + 5 + 2 -> t0 >= 68
    assert tr.tolist() == list(range(0, 34)) + list(range(68, 100))


def test_train_between_separate_test_blocks_is_kept(events_t1):
    """Purge từ đầu khối đầu đến cuối khối cuối sẽ xóa sạch train ở giữa; ở đây thì không."""
    t1, bars = events_t1
    cv = CombinatorialPurgedCV(6, 2, t1, bars)
    sid = cv.test_combinations.index((0, 5))
    assert cv.test_blocks(sid) == [(0,), (5,)]
    tr, _ = cv.split_indices(sid)
    assert set(cv.group_ids[tr]) == {1, 2, 3, 4}
    assert len(tr) > 0.9 * np.isin(cv.group_ids, [1, 2, 3, 4]).sum()
    assert cv.test_blocks(cv.test_combinations.index((2, 3))) == [(2, 3)]


def test_audit_detects_a_leaky_splitter(events_t1):
    """Bộ kiểm tra phải bắt được lỗi, không chỉ luôn báo đạt."""
    t1, bars = events_t1

    class NoPurge(CombinatorialPurgedCV):
        def split_indices(self, split_id):
            test = np.isin(self.group_ids, self.test_combinations[split_id])
            return np.flatnonzero(~test), np.flatnonzero(test)

    report = audit_cpcv(NoPurge(6, 2, t1, bars))
    assert report.overlap_violations > 0 and not report.passed


def test_invalid_inputs_are_rejected(events_t1):
    t1, bars = events_t1
    with pytest.raises(ValueError):
        CombinatorialPurgedCV(5, 5, t1, bars)
    with pytest.raises(ValueError):
        CombinatorialPurgedCV(6, 2, t1.iloc[::-1], bars)
    with pytest.raises(ValueError):
        CombinatorialPurgedCV(6, 2, t1, bars[:100])


# Pipeline học lại trong từng lần chia (dữ liệu tổng hợp, mô hình thu nhỏ)

@pytest.fixture(scope="module")
def small_cfg():
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    cfg = copy.deepcopy(cfg)
    cfg["selection"].update(onc_n_init=1, rf_n_estimators=8, sfi_n_estimators=3, max_num_clusters=5)
    cfg["cv"].update(n_splits=3, min_embargo_bars=3)
    cfg["cpcv"]["primary_rf_params"]["n_estimators"] = 15
    cfg["cpcv"]["primary_xgb_params"]["optimal_n_estimators"] = 10
    return cfg


@pytest.fixture(scope="module")
def raw_inputs():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2019-01-01", "2023-06-30", tz="America/New_York")
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(idx))))
    open_ = close * np.exp(rng.normal(0, 0.003, len(idx)))
    bars = pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(open_, close) * 1.006,
            "Low": np.minimum(open_, close) * 0.994,
            "Close": close,
            "vol_yang_zhang": 0.015,
        },
        index=idx,
    )
    t0 = idx[30:-30:3]
    lab = derive_meta_labels(
        bars["Close"], pd.Series(1, index=t0), bars["vol_yang_zhang"], (2.0, 1.0), 20, 1e-5,
        bars[["Open", "High", "Low", "Close"]], "next_open",
    )
    feats = pd.DataFrame(
        rng.normal(size=(len(lab), 26)), index=lab.index, columns=[f"tech_{i}" for i in range(26)]
    )
    events = pd.concat(
        [
            pd.DataFrame(
                {
                    "t1": lab["t1"], "trgt": lab["trgt"], "barrier_type": lab["barrier_type"],
                    "ret": lab["meta_ret"], "bin": np.where(lab["meta_label"] == 1, 1, -1),
                    "avg_uniqueness": 0.5, "ret_weight": 1.0, "time_decay": 1.0,
                    "sample_weight": 1.0,
                }
            ),
            feats,
        ],
        axis=1,
    )
    return events, bars


@pytest.fixture(scope="module")
def cpcv_data(raw_inputs, small_cfg):
    return prepare_cpcv_data(*raw_inputs, small_cfg)


def test_prepare_data_locks_oos_and_purges_on_latest_side(cpcv_data):
    cutoff = pd.Timestamp("2023-01-01", tz="America/New_York")
    assert (cpcv_data.events.index < cutoff).all() and (cpcv_data.events["t1"] < cutoff).all()
    # Nhãn của lệnh bán có thể dài hơn nhãn gốc; t1 dùng để purge phải bao trùm cả hai
    short_t1 = cpcv_data.side_labels[-1]["t1"]
    assert (short_t1 > cpcv_data.events["t1"]).any()
    assert (cpcv_data.t1_purge >= short_t1).all()
    assert (cpcv_data.t1_purge >= cpcv_data.events["t1"]).all()


def test_precomputed_side_labels_equal_direct_labels(cpcv_data, raw_inputs):
    _, bars = raw_inputs
    rng = np.random.default_rng(2)
    side = pd.Series(rng.choice([-1, 0, 1], size=len(cpcv_data.events)), index=cpcv_data.events.index)
    direct = derive_meta_labels(
        bars["Close"], side, bars["vol_yang_zhang"], (2.0, 1.0), 20, 1e-5,
        bars[["Open", "High", "Low", "Close"]], "next_open",
    )
    looked_up = lookup_meta_labels(cpcv_data, side).drop(columns="usable")
    pd.testing.assert_frame_equal(looked_up, direct, check_freq=False)


def test_split_prediction_ignores_test_labels_and_paths_are_complete(cpcv_data, small_cfg):
    """Xáo nhãn và lợi suất của tập test không được làm đổi dự báo; path phủ đủ sự kiện."""
    splitter = make_splitter(cpcv_data, 3, 1, purge_days=5, embargo_days=1)
    preds, infos = zip(*(run_cpcv_split(cpcv_data, splitter, s, small_cfg) for s in range(3)))
    model_cols = ["prob_-1", "prob_1", "primary_side", "meta_prob", "meta_threshold", "raw_bet_signal"]

    tampered = copy.deepcopy(cpcv_data)
    _, te = splitter.split_indices(1)
    bin_col = tampered.events.columns.get_loc("bin")
    tampered.events.iloc[te, bin_col] = -tampered.events.iloc[te, bin_col]
    for lab in tampered.side_labels.values():
        lab.iloc[te, lab.columns.get_loc("meta_label")] = 1 - lab["meta_label"].iloc[te]
        lab.iloc[te, lab.columns.get_loc("meta_ret")] *= -1
    again, _ = run_cpcv_split(tampered, splitter, 1, small_cfg)
    pd.testing.assert_frame_equal(again[model_cols], preds[1][model_cols])

    paths = assemble_path_signals(pd.concat(preds), splitter)
    assert paths["path_id"].nunique() == splitter.n_paths == 1
    assert paths.index.equals(cpcv_data.events.index)
    kept = paths["raw_bet_signal"] != 0
    assert (paths.loc[~kept, "bet_signal"] == 0).all()
    assert (np.sign(paths.loc[kept, "bet_signal"]) == paths.loc[kept, "primary_side"]).all()
    assert all(i["n_train"] > 0 for i in infos)

    with pytest.raises(ValueError):
        assemble_path_signals(pd.concat(preds[:2]), splitter)


def test_data_digest_ignores_float_noise_but_detects_real_changes(raw_inputs):
    events, bars = raw_inputs
    for df in (events, bars):
        num = df.select_dtypes("float").columns
        noisy = df.copy()
        noisy[num] = noisy[num] * (1 + 1e-15)
        assert data_digest(noisy) == data_digest(df)
        changed = df.copy()
        changed.iloc[5, changed.columns.get_loc(num[0])] *= 1.001
        assert data_digest(changed) != data_digest(df)
        assert data_digest(df.iloc[:-1]) != data_digest(df)
    shifted = events.copy()
    shifted["t1"] = shifted["t1"] + pd.Timedelta(days=1)
    assert data_digest(shifted) != data_digest(events)

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))