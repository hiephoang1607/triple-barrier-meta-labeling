"""Combinatorially Symmetric Cross-Validation và xác suất overfit PBO.

Đầu vào là ma trận lợi suất ngày T x N, mỗi cột một cấu hình đã thử. Chia T ngày thành S khối
liên tục, xét mọi cách lấy S/2 khối làm train và S/2 khối còn lại làm test:
  1. Chọn cấu hình có Sharpe cao nhất trên train.
  2. Xem cấu hình đó xếp hạng thứ mấy trên test: omega = hạng / (N + 1).
  3. lambda = ln(omega / (1 - omega)). PBO là tỷ lệ tổ hợp có lambda <= 0, tức là cấu hình
     "tốt nhất" không hơn được trung vị trên test.

CSCV đo rủi ro của việc CHỌN cấu hình, khác với CPCV đo phân phối kết quả của MỘT
cấu hình.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Dict

import numpy as np
import pandas as pd
from scipy.stats import rankdata


@dataclass
class CSCVResult:
    selected: np.ndarray        # chỉ số cấu hình được chọn ở mỗi tổ hợp
    sharpe_train: np.ndarray    # Sharpe năm hóa của cấu hình được chọn trên train
    sharpe_test: np.ndarray     # Sharpe năm hóa của chính cấu hình đó trên test
    omega: np.ndarray
    logit: np.ndarray
    n_configs: int
    n_blocks: int

    @property
    def pbo(self) -> float:
        return float(np.mean(self.logit <= 0.0))

    @property
    def prob_loss(self) -> float:
        """Tỷ lệ tổ hợp mà cấu hình được chọn có Sharpe âm trên test."""
        return float(np.mean(self.sharpe_test < 0.0))

    @property
    def overfitting_ratio(self) -> float:
        """Trung vị của Sharpe train / Sharpe test (1 = không suy giảm, càng lớn càng overfit).

        Khi Sharpe test <= 0 thì tỷ số thô thành âm và trông như "tốt", nên tính là vô cực.
        """
        ok = self.sharpe_test > 0.0
        ratio = np.full(len(ok), np.inf)
        ratio[ok] = self.sharpe_train[ok] / self.sharpe_test[ok]
        return float(np.median(ratio))

    def summary(self) -> Dict[str, Any]:
        ratio = self.overfitting_ratio
        return {
            "n_combinations": int(len(self.logit)),
            "pbo": round(self.pbo, 4),
            "prob_loss": round(self.prob_loss, 4),
            "overfitting_ratio": round(ratio, 4) if np.isfinite(ratio) else None,
            "sharpe_train_median": round(float(np.median(self.sharpe_train)), 4),
            "sharpe_test_median": round(float(np.median(self.sharpe_test)), 4),
        }


def _sharpe_from_sums(n: np.ndarray, s1: np.ndarray, s2: np.ndarray, ann: float) -> np.ndarray:
    mean = s1 / n
    var = np.maximum((s2 - n * mean**2) / (n - 1.0), 0.0)
    std = np.sqrt(var)
    # Không giao dịch thì lợi suất bằng 0 và Sharpe được tính là 0
    return np.where(std > 1e-12, mean / np.where(std > 1e-12, std, 1.0), 0.0) * np.sqrt(ann)


def run_cscv(
    returns: pd.DataFrame | np.ndarray, n_blocks: int = 16, annualization: float = 252.0
) -> CSCVResult:
    """Chạy CSCV trên ma trận lợi suất ngày (hàng = ngày, cột = cấu hình)."""
    r = np.asarray(returns, dtype=np.float64)
    if r.ndim != 2 or r.shape[1] < 2:
        raise ValueError("Cần ma trận 2 chiều với ít nhất 2 cấu hình.")
    if n_blocks < 2 or n_blocks % 2:
        raise ValueError("n_blocks phải là số chẵn >= 2.")
    if r.shape[0] < 2 * n_blocks:
        raise ValueError("Mỗi khối cần ít nhất 2 ngày.")
    if not np.isfinite(r).all():
        raise ValueError("Ma trận lợi suất không được chứa NaN hoặc vô cực.")

    # Sharpe của mọi tổ hợp tính được từ tổng theo khối, không cần ghép lại chuỗi ngày
    blocks = np.array_split(np.arange(r.shape[0]), n_blocks)
    n = np.array([len(b) for b in blocks], dtype=np.float64)
    s1 = np.vstack([r[b].sum(axis=0) for b in blocks])
    s2 = np.vstack([(r[b] ** 2).sum(axis=0) for b in blocks])
    combos = np.array(list(combinations(range(n_blocks), n_blocks // 2)))
    train = np.zeros((len(combos), n_blocks))
    np.put_along_axis(train, combos, 1.0, axis=1)
    test = 1.0 - train

    sr_train = _sharpe_from_sums((train @ n)[:, None], train @ s1, train @ s2, annualization)
    sr_test = _sharpe_from_sums((test @ n)[:, None], test @ s1, test @ s2, annualization)

    rows = np.arange(len(combos))
    best = sr_train.argmax(axis=1)
    # Hạng tăng dần: cấu hình tốt nhất trên test có hạng N. Hạng trung bình nếu bằng nhau.
    rank = rankdata(sr_test, axis=1)[rows, best]
    omega = rank / (r.shape[1] + 1.0)
    return CSCVResult(
        selected=best,
        sharpe_train=sr_train[rows, best],
        sharpe_test=sr_test[rows, best],
        omega=omega,
        logit=np.log(omega / (1.0 - omega)),
        n_configs=r.shape[1],
        n_blocks=n_blocks,
    )
