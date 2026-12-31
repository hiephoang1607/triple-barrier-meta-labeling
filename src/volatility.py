from typing import Dict, Tuple
import numpy as np
import pandas as pd


def get_yang_zhang_vol(
    df: pd.DataFrame, window: int = 20, shift_periods: int = 1
) -> pd.Series:
    """Tính toán Yang-Zhang Volatility theo công thức:

    σ²_YZ = σ²_overnight + k * σ²_open_close + (1 - k) * σ²_RS Trong đó:
    - σ²_overnight: Phương sai log return từ Close(t-1) đến Open(t)
    - σ²_open_close: Phương sai log return từ Open(t) đến Close(t)
    - σ²_RS: Phương sai Rogers-Satchell dựa trên High, Low, Open, Close
    - k = 0.34 / (1.34 + (n + 1) / (n - 1))

    Tham số:
    --------
    df : pd.DataFrame
        Dataframe chứa các cột ['Open', 'High', 'Low', 'Close']
    window : int
        Cửa sổ thời gian n (mặc định 20)
    shift_periods : int
        Số chu kỳ shift để tránh rò rỉ thông tin tương lai (mặc định 1)

    Trả về:
    -------
    pd.Series : Chuỗi độ lệch chuẩn Yang-Zhang Volatility (độ đo theo ngày)
    """
    req_cols = ["Open", "High", "Low", "Close"]
    for col in req_cols:
        if col not in df.columns:
            raise KeyError(
                f"Cột {col} không tồn tại trong Dataframe đầu vào."
            )

    open_price = df["Open"]
    high_price = df["High"]
    low_price = df["Low"]
    close_price = df["Close"]
    prev_close = close_price.shift(1)

    # 1. Tỷ lệ log return
    log_f = np.log(open_price / prev_close)  # Overnight (Close_t-1 -> Open_t)
    log_c = np.log(close_price / open_price)  # Open -> Close
    log_u = np.log(high_price / open_price)  # High -> Open
    log_d = np.log(low_price / open_price)  # Low -> Open

    # 2. Thành phần Overnight Variance
    var_overnight = log_f.rolling(window=window).var(ddof=1)

    # 3. Thành phần Open-to-Close Variance
    var_open_close = log_c.rolling(window=window).var(ddof=1)

    # 4. Thành phần Rogers-Satchell Variance
    rs_element = log_u * (log_u - log_c) + log_d * (log_d - log_c)
    var_rs = rs_element.rolling(window=window).mean()

    # 5. Hệ số k tối ưu hóa
    k = 0.34 / (1.34 + (window + 1) / (window - 1))

    # 6. Tổng hợp Yang-Zhang Variance và lấy căn bậc hai
    var_yz = var_overnight + k * var_open_close + (1 - k) * var_rs
    # Đảm bảo không có giá trị âm do sai số số học
    var_yz = np.maximum(var_yz, 0.0)
    vol_yz = np.sqrt(var_yz)

    vol_yz.name = "vol_yang_zhang"

    # Shift(1) bắt buộc để σ tại thời điểm t chỉ dùng dữ liệu đến t-1
    if shift_periods > 0:
        vol_yz = vol_yz.shift(shift_periods)

    return vol_yz


def get_daily_vol_afml(
    close: pd.Series, lookback: int = 100, shift_periods: int = 1
) -> pd.Series:
    """Hàm tính Daily Volatility sử dụng EWM Std.
    Dùng làm benchmark đối chiếu tính hợp lý với Yang-Zhang Volatility.
    """
    # Tính log return theo chu kỳ daily
    returns = np.log(close / close.shift(1))

    # Tính độ lệch chuẩn Exponential Weighted Moving (EWM)
    df_vol = returns.ewm(span=lookback).std()
    df_vol.name = "vol_ewm_afml"

    if shift_periods > 0:
        df_vol = df_vol.shift(shift_periods)

    return df_vol


def compare_volatilities(
    vol_yz: pd.Series, vol_ewm: pd.Series
) -> Dict[str, float]:
    """Đối chiếu hai chuỗi Volatility để kiểm tra tính hợp lý (Sanity Check):

    - Tương quan Pearson & Spearman.
    - Sai số tuyệt đối trung bình (MAE).
    - Tỷ lệ trung bình Vol_YZ / Vol_EWM.
    """
    combined = pd.concat([vol_yz, vol_ewm], axis=1).dropna()
    if combined.empty:
        raise ValueError("Không có đủ dữ liệu chung để đối chiếu Volatility.")

    s_yz = combined.iloc[:, 0]
    s_ewm = combined.iloc[:, 1]

    pearson_corr = float(s_yz.corr(s_ewm, method="pearson"))
    spearman_corr = float(s_yz.corr(s_ewm, method="spearman"))
    mae = float((s_yz - s_ewm).abs().mean())
    mean_ratio = float((s_yz / s_ewm).replace([np.inf, -np.inf], np.nan).mean())

    return {
        "pearson_correlation": round(pearson_corr, 4),
        "spearman_correlation": round(spearman_corr, 4),
        "mae": round(mae, 6),
        "mean_ratio_yz_to_ewm": round(mean_ratio, 4),
    }