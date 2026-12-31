import os
from typing import Optional
import numpy as np
import pandas as pd
import yfinance as yf


def fetch_market_data(
    ticker: str = "AAPL",
    start_date: str = "2012-01-01",
    end_date: str = "2025-12-31",
    interval: str = "1d",
) -> pd.DataFrame:
    """Tải dữ liệu OHLCV lịch sử từ Yahoo Finance."""
    df = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        interval=interval,
        auto_adjust=False,
    )
    if df.empty:
        raise ValueError(
            f"Không thể tải dữ liệu cho mã {ticker} trong khoảng {start_date} đến {end_date}."
        )

    # Xử lý MultiIndex columns nếu có từ yfinance
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    return df


def adjust_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """
    Điều chỉnh các cột Open, High, Low theo tỷ lệ Adj Close / Close để loại
    bỏ tác động của chia tách cổ phiếu (stock splits) và cổ tức.
    """
    df = df.copy()
    if "Adj Close" not in df.columns:
        raise KeyError("Cột 'Adj Close' không tồn tại trong dữ liệu đầu vào.")

    # Tỷ lệ điều chỉnh = Adj Close / Close
    adj_factor = df["Adj Close"] / df["Close"]

    df["Open"] = df["Open"] * adj_factor
    df["High"] = df["High"] * adj_factor
    df["Low"] = df["Low"] * adj_factor
    df["Close"] = df["Adj Close"]

    cols = ["Open", "High", "Low", "Close", "Volume"]
    return df[cols]


def clean_bar_data(
    df: pd.DataFrame, tz: str = "America/New_York"
) -> pd.DataFrame:
    """
    Làm sạch dữ liệu bar: chuẩn hóa múi giờ, lọc trùng timestamp, xử lý NaN
    và kiểm tra logic OHLC.
    """
    df = df.copy()

    # 1. Chuẩn hóa index thời gian & múi giờ
    df.index = pd.to_datetime(df.index)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(tz)
    else:
        df.index = df.index.tz_convert(tz)

    # 2. Loại bỏ timestamp bị trùng và sắp xếp tăng dần
    df = df[~df.index.duplicated(keep="first")].sort_index()

    # 3. Loại bỏ dòng rỗng & nội suy giá trị thiếu (NaN)
    df = df.dropna(how="all").ffill().bfill()

    # 4. Đảm bảo tính hợp lệ logic của giá OHLC
    df["High"] = np.maximum.reduce(
        [df["Open"], df["High"], df["Low"], df["Close"]]
    )
    df["Low"] = np.minimum.reduce(
        [df["Open"], df["High"], df["Low"], df["Close"]]
    )

    return df


def validate_bar_data(df: pd.DataFrame) -> bool:
    """Bộ kiểm thử kiểm tra chất lượng dữ liệu (Data Sanity Checks)."""
    assert not df.isna().any().any(), (
        "LỖI VALIDATION: Dữ liệu vẫn còn chứa giá trị khuyết (NaN)!"
    )
    assert not np.isinf(df.to_numpy()).any(), (
        "LỖI VALIDATION: Dữ liệu chứa giá trị vô cùng (Inf)!"
    )
    assert df.index.is_monotonic_increasing, (
        "LỖI VALIDATION: Timestamp không được sắp xếp tăng dần theo thời gian!"
    )
    assert not df.index.has_duplicates, (
        "LỖI VALIDATION: Tồn tại các timestamp bị trùng lặp!"
    )

    # Logic OHLCV
    assert (df["High"] >= df["Low"]).all(), (
        "LỖI VALIDATION: Tồn tại bar có High < Low!"
    )
    assert (df["High"] >= df["Open"]).all(), (
        "LỖI VALIDATION: Tồn tại bar có High < Open!"
    )
    assert (df["High"] >= df["Close"]).all(), (
        "LỖI VALIDATION: Tồn tại bar có High < Close!"
    )
    assert (df["Low"] <= df["Open"]).all(), (
        "LỖI VALIDATION: Tồn tại bar có Low > Open!"
    )
    assert (df["Low"] <= df["Close"]).all(), (
        "LỖI VALIDATION: Tồn tại bar có Low > Close!"
    )
    assert (df["Volume"] >= 0).all(), (
        "LỖI VALIDATION: Tồn tại Volume bị âm (< 0)!"
    )

    return True


def save_to_parquet(df: pd.DataFrame, file_path: str) -> None:
    """Lưu dữ liệu đã làm sạch ra định dạng Parquet."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    df.to_parquet(file_path, engine="pyarrow", compression="snappy")
    print(
        f"[INFO] Đã xuất thành công file Parquet tại: {os.path.abspath(file_path)}"
    )