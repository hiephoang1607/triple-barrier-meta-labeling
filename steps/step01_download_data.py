import os
from pathlib import Path
import sys
import yaml

# Đảm bảo import được module từ thư mục src trong PythonProject/Project/TBL
BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.data import (
    adjust_ohlc,
    clean_bar_data,
    fetch_market_data,
    save_to_parquet,
    validate_bar_data,
)


def run_step_1():
    print("=" * 60)
    print("BẮT ĐẦU BƯỚC 1: XỬ LÝ DỮ LIỆU & BAR (PythonProject/Project/TBL)")
    print("=" * 60)

    # 1. Đọc file cấu hình config.yaml
    config_path = BASE_DIR / "configs" / "config.yaml"

    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)["data"]
    else:
        # Đường dẫn dự phòng nếu chưa tạo file config.yaml
        config = {
            "ticker": "AAPL",
            "start_date": "2012-01-01",
            "end_date": "2025-12-31",
            "interval": "1d",
            "timezone": "America/New_York",
            "processed_path": str(
                BASE_DIR / "data" / "processed" / "AAPL_ohlcv_cleaned.parquet"
            ),
        }

    # Đảm bảo đường dẫn file đầu ra chuẩn theo BASE_DIR
    processed_path = BASE_DIR / "data" / "processed" / "AAPL_ohlcv_cleaned.parquet"

    # 2. Tải dữ liệu thô
    print(
        f"[1/5] Tải dữ liệu thô cho {config['ticker']} ({config['start_date']} -> {config['end_date']})"
    )
    df_raw = fetch_market_data(
        ticker=config["ticker"],
        start_date=config["start_date"],
        end_date=config["end_date"],
        interval=config["interval"],
    )
    print(f"    -> Đã tải {len(df_raw)} dòng dữ liệu.")

    # 3. Điều chỉnh giá phân tách cổ phiếu & Cổ tức
    print("[2/5] Điều chỉnh giá OHLC theo Split & Cổ tức (Adjusted Prices)")
    df_adj = adjust_ohlc(df_raw)

    # 4. Làm sạch dữ liệu và chuẩn hóa timezone
    print(
        f"[3/5] Làm sạch dữ liệu và chuẩn hóa múi giờ ({config['timezone']})"
    )
    df_clean = clean_bar_data(df_adj, tz=config["timezone"])

    # 5. Chạy các bài test kiểm tra chất lượng dữ liệu
    print("[4/5] Chạy bộ kiểm thử Validation Tests (NaN, Inf, Timestamp)")
    if validate_bar_data(df_clean):
        print("    -> PASS: Dữ liệu chuẩn xác, không chứa NaN hay lệch mốc thời gian.")

    # 6. Xuất ra file Parquet trong đường dẫn PythonProject/Project/TBL/data/processed/
    print(f"[5/5] Xuất file Parquet")
    save_to_parquet(df_clean, str(processed_path))

    print("=" * 60)
    print("HOÀN THÀNH BƯỚC 1 THÀNH CÔNG!")
    print("=" * 60)

    # Vẽ biểu đồ vào figures/step01/
    print("[Biểu đồ] Vẽ biểu đồ kết quả Bước 1")
    plot_step_1()


def plot_step_1(base_dir: Path = BASE_DIR) -> list:
    """
    Vẽ biểu đồ (Bước 1: dữ liệu sau làm sạch).

    Chỉ đọc file đầu ra của Bước 1 (AAPL_ohlcv_cleaned.parquet), không tải lại dữ liệu.
    Hình được lưu vào figures/step01/:
      - 01_gia_dong_cua_log.png : giá đóng cửa điều chỉnh (thang log), đường đứt nét
                                   là ngày bắt đầu giai đoạn kiểm thử khóa (OOS).
      - 02_thay_doi_gia_theo_nam.png : % thay đổi giá đóng cửa trong từng năm.
    """
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    from src import plotting as pl

    pl.apply_style()
    cfg = pl.load_config(base_dir)
    paths = pl.data_paths(base_dir, cfg)
    out_dir = pl.figure_dir(base_dir, 1)
    oos = pl.oos_start(base_dir, cfg)
    close = pl.read_parquet_utc(paths["processed_path"])["Close"]
    saved = []

    # (1) Giá đóng cửa điều chỉnh, thang log để so sánh mức tăng tương đối qua các năm
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.plot(close.index, close, color=pl.BLUE, lw=1.4)
    ax.set_yscale("log")
    ticks = [t for t in (5, 10, 20, 50, 100, 200, 500) if close.min() * 0.9 <= t <= close.max() * 1.1]
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.axvline(oos, color=pl.GREY, ls="--", lw=1)
    ax.text(oos, ax.get_ylim()[1] * 0.8, f" OOS {oos.year}-{close.index.max().year}",
            color=pl.TEXT_2, fontsize=8)
    ax.set_ylabel("USD (thang log)")
    saved.append(pl.save_fig(fig, out_dir, "01_gia_dong_cua_log"))

    # (2) Thay đổi giá trong năm = giá đóng cửa phiên cuối / phiên đầu của năm - 1
    yearly = close.groupby(close.index.year).agg(["first", "last"])
    change = (yearly["last"] / yearly["first"] - 1) * 100
    fig, ax = plt.subplots(figsize=(7, 2.4))
    ax.bar(change.index, change.values, width=0.7,
           color=[pl.BLUE if x >= 0 else pl.ORANGE for x in change.values])
    for x, y in zip(change.index, change.values):
        ax.text(x, y + (2 if y >= 0 else -7), f"{y:.0f}", ha="center", fontsize=7, color=pl.TEXT)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_ylabel("% thay đổi giá trong năm")
    ax.set_xticks(change.index)
    ax.tick_params(axis="x", labelsize=7)
    saved.append(pl.save_fig(fig, out_dir, "02_thay_doi_gia_theo_nam"))

    print(f"    -> Đã lưu {len(saved)} biểu đồ vào {out_dir}")
    return saved


if __name__ == "__main__":
    # python step01_download_data.py              -> chạy Bước 1 rồi vẽ biểu đồ
    # python step01_download_data.py --plots-only -> chỉ vẽ lại biểu đồ từ file đầu ra đã có
    if "--plots-only" in sys.argv:
        plot_step_1()
    else:
        run_step_1()
