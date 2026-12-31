"""EF3M: khớp hỗn hợp hai phân phối chuẩn bằng moment (López de Prado và Foreman, 2014).

Bốn moment đầu được khớp chính xác, moment thứ 5 dùng để chọn nghiệm. Với mỗi giá trị thử của mu2:
mu1, sigma2, sigma1 suy ra từ p qua ba moment đầu, rồi tìm p sao cho moment thứ 4 cũng khớp.
Bài báo tìm p bằng vòng lặp thay thế. Vòng lặp đó có thể phân kỳ dù nghiệm tồn tại, nên ở đây tìm p
bằng cách quét và chia đôi khoảng trên cùng hệ phương trình.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class GaussianMixture2:
    """Hỗn hợp p * N(mu1, sigma1) + (1 - p) * N(mu2, sigma2)."""

    mu1: float
    mu2: float
    sigma1: float
    sigma2: float
    p: float

    def cdf(self, x: float) -> float:
        return float(
            self.p * norm.cdf(x, self.mu1, self.sigma1) + (1 - self.p) * norm.cdf(x, self.mu2, self.sigma2)
        )


def mixture_moments(mu1, mu2, var1, var2, p) -> np.ndarray:
    """Năm moment gốc đầu tiên của hỗn hợp."""
    def raw(mu, v):
        return np.array([
            mu, v + mu**2, 3 * v * mu + mu**3, 3 * v**2 + 6 * v * mu**2 + mu**4,
            15 * v**2 * mu + 10 * v * mu**3 + mu**5,
        ])
    return p * raw(mu1, var1) + (1 - p) * raw(mu2, var2)


def _solve_three_moments(m: np.ndarray, mu2: np.ndarray, p: np.ndarray):
    """mu1 và hai phương sai khớp đúng ba moment đầu, với mu2 và p cho trước."""
    q = 1 - p
    mu1 = (m[0] - q * mu2) / p
    v2 = (m[2] + 2 * p * mu1**3 - q * mu2**3 - 3 * mu1 * (m[1] - q * mu2**2)) / (3 * q * (mu2 - mu1))
    v1 = (m[1] - q * (v2 + mu2**2)) / p - mu1**2
    return mu1, v1, v2


def _fourth_moment_gap(m: np.ndarray, mu2: np.ndarray, p: np.ndarray) -> np.ndarray:
    mu2, p = np.broadcast_arrays(mu2, p)
    mu1, v1, v2 = _solve_three_moments(m, mu2, p)
    return mixture_moments(mu1, mu2, v1, v2, p)[3] - m[3]


def fit_ef3m(x: np.ndarray, grid_step: float = 0.02, max_width: float = 5.0) -> Optional[GaussianMixture2]:
    """Trả về None khi dữ liệu không đổi hoặc không có nghiệm hợp lệ."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 5 or x.std() < 1e-9:
        return None
    loc, scale = x.mean(), x.std()
    z = (x - loc) / scale  # Chuẩn hóa để lưới mu2 không phụ thuộc đơn vị
    m = np.array([np.mean(z**k) for k in range(1, 6)])

    # Quét mu2 từ giá trị trung bình lên 5 độ lệch chuẩn. Đổi dấu theo p nghĩa là có nghiệm ở giữa
    mu2_grid = np.arange(1, int(round(max_width / grid_step)) + 1) * grid_step
    p_grid = np.linspace(0.005, 0.995, 199)
    gap = _fourth_moment_gap(m, mu2_grid[:, None], p_grid[None, :])
    i, j = np.nonzero(np.sign(gap[:, :-1]) * np.sign(gap[:, 1:]) < 0)
    if len(i) == 0:
        return None
    mu2, low, high, sign_low = mu2_grid[i], p_grid[j], p_grid[j + 1], np.sign(gap[i, j])
    for _ in range(50):
        mid = (low + high) / 2
        same = np.sign(_fourth_moment_gap(m, mu2, mid)) == sign_low
        low, high = np.where(same, mid, low), np.where(same, high, mid)
    p = (low + high) / 2
    mu1, v1, v2 = _solve_three_moments(m, mu2, p)
    valid = (v1 >= 0) & (v2 >= 0)
    if not valid.any():
        return None
    mu1, mu2, v1, v2, p = (a[valid] for a in (mu1, mu2, v1, v2, p))
    best = int(np.argmin(np.abs(mixture_moments(mu1, mu2, v1, v2, p)[4] - m[4])))
    floor = 1e-6  # Thành phần có phương sai 0 vẫn tính được CDF
    return GaussianMixture2(
        mu1=float(loc + scale * mu1[best]), mu2=float(loc + scale * mu2[best]),
        sigma1=float(scale * max(np.sqrt(v1[best]), floor)), sigma2=float(scale * max(np.sqrt(v2[best]), floor)),
        p=float(p[best]),
    )
