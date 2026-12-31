"""Combinatorial Purged Cross-Validation (AFML Chương 12).

Chia N nhóm sự kiện liên tục theo thời gian, mỗi lần lấy k nhóm làm test:
  - Số lần chia : C(N, k)
  - Số path     : C(N, k) * k / N = C(N-1, k-1); mỗi path phủ đủ N nhóm đúng một lần.

Khác với PurgedKFold (src/cv.py), tập test ở đây gồm nhiều khối rời nhau, nên purge và
embargo được áp dụng quanh TỪNG khối test liên tục, không phải từ đầu khối đầu tới cuối
khối cuối.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from math import comb
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd


class CombinatorialPurgedCV:
    """Bộ chia CPCV có purge và embargo tính theo phiên giao dịch.

    Tham số
    -------
    n_groups, n_test_groups : N và k.
    t1 : thời điểm kết thúc nhãn, index là t0 (tăng dần). Nếu nhãn có thể kéo dài khác nhau
        tùy chiều lệnh (meta-labeling), hãy truyền t1 muộn nhất của hai chiều.
    bar_index : trục phiên giao dịch, dùng để đếm số phiên.
    purge_days : đệm thêm quanh hai phía của mỗi khối test, ngoài phần nhãn chồng lấn.
    embargo_days : cách ly thêm phía SAU mỗi khối test, cộng dồn với purge_days.

    Với khối test phủ các phiên [lo, hi] (lo = t0 nhỏ nhất, hi = t1 lớn nhất), mẫu i được
    giữ trong train khi:  t1_i < lo - purge_days   hoặc   t0_i > hi + purge_days + embargo_days.
    """

    def __init__(
        self,
        n_groups: int,
        n_test_groups: int,
        t1: pd.Series,
        bar_index: pd.DatetimeIndex,
        purge_days: int = 5,
        embargo_days: int = 1,
    ) -> None:
        if not isinstance(t1, pd.Series):
            raise ValueError("t1 phải là pd.Series được đánh chỉ mục theo t0.")
        if not 1 <= int(n_test_groups) < int(n_groups):
            raise ValueError("Cần 1 <= n_test_groups < n_groups.")
        if len(t1) < int(n_groups):
            raise ValueError(f"n_groups={n_groups} lớn hơn số sự kiện ({len(t1)}).")
        if t1.isna().any():
            raise ValueError("t1 không được chứa NaT.")
        if not (t1.index.is_monotonic_increasing and t1.index.is_unique):
            raise ValueError("Index t0 phải tăng dần và không trùng.")
        if purge_days < 0 or embargo_days < 0:
            raise ValueError("purge_days và embargo_days phải >= 0.")

        self.n_groups = int(n_groups)
        self.n_test_groups = int(n_test_groups)
        self.t1 = t1
        self.bar_index = pd.DatetimeIndex(bar_index)
        self.purge_days = int(purge_days)
        self.embargo_days = int(embargo_days)

        self.t0_pos_ = self.bar_index.get_indexer(t1.index)
        self.t1_pos_ = self.bar_index.get_indexer(pd.DatetimeIndex(t1))
        if (self.t0_pos_ < 0).any() or (self.t1_pos_ < 0).any():
            raise ValueError("Mọi t0 và t1 phải nằm trên trục phiên bar_index.")
        if (self.t1_pos_ < self.t0_pos_).any():
            raise ValueError("Có sự kiện với t1 < t0.")

        self.group_ids = np.empty(len(t1), dtype=np.int64)
        for g, idx in enumerate(np.array_split(np.arange(len(t1)), self.n_groups)):
            self.group_ids[idx] = g
        self.test_combinations: List[Tuple[int, ...]] = list(
            combinations(range(self.n_groups), self.n_test_groups)
        )

    @property
    def n_paths(self) -> int:
        return comb(self.n_groups - 1, self.n_test_groups - 1)

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return len(self.test_combinations)

    def test_blocks(self, split_id: int) -> List[Tuple[int, ...]]:
        """Gộp các nhóm test liền kề thành từng khối liên tục."""
        blocks: List[List[int]] = []
        for g in self.test_combinations[split_id]:
            if blocks and g == blocks[-1][-1] + 1:
                blocks[-1].append(g)
            else:
                blocks.append([g])
        return [tuple(b) for b in blocks]

    def split_indices(self, split_id: int) -> Tuple[np.ndarray, np.ndarray]:
        """Chỉ số (train, test) của một lần chia; cho phép chạy lại từng lần chia độc lập."""
        test_mask = np.isin(self.group_ids, self.test_combinations[split_id])
        train_mask = ~test_mask
        for block in self.test_blocks(split_id):
            in_block = (self.group_ids >= block[0]) & (self.group_ids <= block[-1])
            lo = self.t0_pos_[in_block].min()
            hi = self.t1_pos_[in_block].max()
            before = self.t1_pos_ < lo - self.purge_days
            after = self.t0_pos_ > hi + self.purge_days + self.embargo_days
            train_mask &= before | after
        return np.flatnonzero(train_mask), np.flatnonzero(test_mask)

    def split(
        self, X: Optional[pd.DataFrame] = None, y: Any = None, groups: Any = None
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        if X is not None and not X.index.equals(self.t1.index):
            raise ValueError("Index của X và t1 phải khớp nhau hoàn toàn.")
        for split_id in range(self.get_n_splits()):
            yield self.split_indices(split_id)

    def path_matrix(self) -> np.ndarray:
        """Ma trận (n_paths, n_groups): path p lấy dự báo nhóm g từ lần chia nào.

        Với mỗi nhóm g, path p dùng lần chia thứ p trong số các lần chia có g ở tập test
        (cách gán của AFML Hình 12.1). Mỗi cặp (lần chia, nhóm test) được dùng đúng một lần.
        """
        out = np.empty((self.n_paths, self.n_groups), dtype=np.int64)
        for g in range(self.n_groups):
            out[:, g] = [s for s, c in enumerate(self.test_combinations) if g in c]
        return out


@dataclass
class CPCVAuditReport:
    n_events: int
    n_groups: int
    n_test_groups: int
    purge_days: int
    embargo_days: int
    n_splits: int
    n_paths: int
    expected_splits: int
    expected_paths: int
    overlap_violations: int
    purge_gap_violations: int
    embargo_violations: int
    predictions_per_event_min: int
    predictions_per_event_max: int
    paths_cover_all_groups: bool
    each_prediction_used_once: bool
    train_size_min: int
    train_size_median: float
    train_size_max: int
    removed_median: float
    passed: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def audit_cpcv(cv: CombinatorialPurgedCV) -> CPCVAuditReport:
    """Kiểm tra độc lập toàn bộ lần chia và path.

    Kiểm tra so từng mẫu train với TỪNG sự kiện test (không dùng lại khái niệm khối của bộ
    chia), nên lỗi trong cách gộp khối hoặc tính biên sẽ bị phát hiện.
    """
    n = len(cv.t1)
    s, e = cv.t0_pos_, cv.t1_pos_
    # Ma trận [i, j]: i là mẫu train, j là sự kiện test
    overlap = (s[:, None] <= e[None, :]) & (e[:, None] >= s[None, :])
    near_before = (e[:, None] < s[None, :]) & (s[None, :] - e[:, None] <= cv.purge_days)
    gap_after = s[:, None] - e[None, :]
    near_after = (gap_after > 0) & (gap_after <= cv.purge_days)
    in_embargo = (gap_after > cv.purge_days) & (gap_after <= cv.purge_days + cv.embargo_days)
    near = near_before | near_after

    n_overlap = n_gap = n_embargo = 0
    pred_count = np.zeros(n, dtype=np.int64)
    train_sizes, removed = [], []
    for tr, te in cv.split():
        cells = np.ix_(tr, te)
        n_overlap += int(overlap[cells].any(axis=1).sum())
        n_gap += int(near[cells].any(axis=1).sum())
        n_embargo += int(in_embargo[cells].any(axis=1).sum())
        pred_count[te] += 1
        train_sizes.append(len(tr))
        removed.append(n - len(tr) - len(te))

    paths = cv.path_matrix()
    covers = all(
        g in cv.test_combinations[sid] for row in paths for g, sid in enumerate(row)
    )
    pairs = {(int(sid), g) for row in paths for g, sid in enumerate(row)}
    n_pairs = cv.get_n_splits() * cv.n_test_groups
    used_once = len(pairs) == paths.size == n_pairs

    exp_splits = comb(cv.n_groups, cv.n_test_groups)
    exp_paths = exp_splits * cv.n_test_groups // cv.n_groups
    passed = (
        n_overlap == 0
        and n_gap == 0
        and n_embargo == 0
        and cv.get_n_splits() == exp_splits
        and paths.shape == (exp_paths, cv.n_groups)
        and covers
        and used_once
        and int(pred_count.min()) == int(pred_count.max()) == exp_paths
    )
    return CPCVAuditReport(
        n_events=n,
        n_groups=cv.n_groups,
        n_test_groups=cv.n_test_groups,
        purge_days=cv.purge_days,
        embargo_days=cv.embargo_days,
        n_splits=cv.get_n_splits(),
        n_paths=int(paths.shape[0]),
        expected_splits=exp_splits,
        expected_paths=exp_paths,
        overlap_violations=n_overlap,
        purge_gap_violations=n_gap,
        embargo_violations=n_embargo,
        predictions_per_event_min=int(pred_count.min()),
        predictions_per_event_max=int(pred_count.max()),
        paths_cover_all_groups=bool(covers),
        each_prediction_used_once=bool(used_once),
        train_size_min=int(min(train_sizes)),
        train_size_median=float(np.median(train_sizes)),
        train_size_max=int(max(train_sizes)),
        removed_median=float(np.median(removed)),
        passed=bool(passed),
    )
