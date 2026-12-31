"""Nhãn riêng cho lệnh mua và lệnh bán (Bước 35-38).

Project 3 gán nhãn primary theo rào của lệnh MUA: nhãn -1 nghĩa là lệnh mua chạm cắt lỗ 1 sigma, không có
nghĩa lệnh bán chạm chốt lời 2 sigma. Ở đây mỗi sự kiện có hai nhãn, một cho lệnh mua và một cho lệnh bán,
mỗi nhãn dùng đúng rào của chiều đó. Nhãn bằng 1 khi lệnh có lãi sau phí (kể cả khi đóng ở rào dọc).

Quy ước khớp lệnh giống src/labeling.py và src/backtest.py: vào ở Open[t0+1], quét High/Low, chạm cả hai rào
thì tính cắt lỗ trước. Giá truyền vào đã cắt ở mốc OOS, nên nhãn không thể dùng giá 2023-2025: lệnh chưa
đóng trước mốc đó có usable = False và không được dùng để học hay chấm điểm.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.fast_backtest import njit
from src.weights import compute_sample_weights


@njit(cache=False)
def _touch(o, h, l, c, vol, pos, side, pt_mult, sl_mult, vdays):
    m, n = len(pos), len(c)
    end, ret, usable = np.empty(m, np.int64), np.empty(m), np.zeros(m, np.bool_)
    for e in range(m):
        i0 = pos[e]
        last = min(i0 + vdays, n - 1)
        if i0 + 1 >= n:
            end[e], ret[e] = n - 1, 0.0
            continue
        entry = o[i0 + 1]
        pt = entry * (1.0 + side * pt_mult * vol[i0])
        sl = entry * (1.0 - side * sl_mult * vol[i0])
        px, j_end = c[last], last
        done = i0 + vdays <= n - 1
        for j in range(i0 + 1, last + 1):
            if j > i0 + 1 and ((side > 0 and (o[j] <= sl or o[j] >= pt)) or (side < 0 and (o[j] >= sl or o[j] <= pt))):
                px, j_end, done = o[j], j, True
                break
            if (side > 0 and l[j] <= sl) or (side < 0 and h[j] >= sl):
                px, j_end, done = sl, j, True
                break
            if (side > 0 and h[j] >= pt) or (side < 0 and l[j] <= pt):
                px, j_end, done = pt, j, True
                break
        end[e], ret[e], usable[e] = j_end, side * (px / entry - 1.0), done
    return end, ret, usable


def side_labels(bars: pd.DataFrame, events: pd.DatetimeIndex, side: int, barrier: Tuple[float, float],
                vertical_days: int, one_way_cost: float, weights_cfg: Dict[str, Any], vol_col: str) -> pd.DataFrame:
    """Nhãn và trọng số của một chiều lệnh. `bars` phải chỉ gồm giai đoạn phát triển."""
    o, h, l, c, vol = (bars[k].to_numpy(dtype=np.float64) for k in ("Open", "High", "Low", "Close", vol_col))
    pos = bars.index.get_indexer(events)
    if (pos < 0).any():
        raise ValueError("Có sự kiện không nằm trên trục giá.")
    end, ret, usable = _touch(o, h, l, c, vol, pos, float(side), float(barrier[0]), float(barrier[1]), int(vertical_days))
    net = ret - one_way_cost * (2.0 + side * ret)   # phí vào lệnh + phí ra lệnh theo giá trị lúc ra
    out = pd.DataFrame({"t1": bars.index[end], "net_ret": net, "label": (net > 0).astype(np.int64), "usable": usable},
                       index=pd.DatetimeIndex(events, name="t0"))
    # Trọng số tính theo t1 của ĐÚNG chiều này (Project 3 dùng trọng số của lệnh mua cho cả lệnh bán)
    w, _, _ = compute_sample_weights(close=bars["Close"], labels_df=out, clf_last_w=float(weights_cfg["time_decay_last_w"]),
                                     normalize=True, min_weight=float(weights_cfg["min_weight"]))
    out["avg_uniqueness"], out["sample_weight"] = w["avg_uniqueness"], w["sample_weight"]
    meta = (w["avg_uniqueness"] * w["time_decay"]).astype(float)
    out["meta_weight"] = meta / meta.mean()
    return out
