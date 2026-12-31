from pathlib import Path
import sys
import pandas as pd
import yaml

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.labeling import evaluate_cusum_sampling, get_cusum_events_df


def run_step_3():
    print("=" * 60)
    print("BẮT ĐẦU BƯỚC 3: LẤY MẪU SỰ KIỆN SYMMETRIC CUSUM FILTER")
    print("=" * 60)

    # 1. Đọc file cấu hình
    config_path = BASE_DIR / "configs" / "config.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            data_cfg = cfg["data"]
            cusum_cfg = cfg.get("cusum", {})
    else:
        data_cfg = {
            "volatility_path": "data/processed/AAPL_ohlcv_volatility.parquet",
            "events_path": "data/processed/AAPL_cusum_events.parquet",
        }
        cusum_cfg = {
            "vol_col": "vol_yang_zhang",
            "threshold_multiplier": 1.0,
            "use_log_returns": True,
            "min_vol": 1e-5,
        }

    input_file = BASE_DIR / data_cfg.get(
        "volatility_path", "data/processed/AAPL_ohlcv_volatility.parquet"
    )
    output_file = BASE_DIR / data_cfg.get(
        "events_path", "data/processed/AAPL_cusum_events.parquet"
    )

    if not input_file.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu từ Bước 2: {input_file}. "
            f"Vui lòng chạy 'python step02_compute_volatility.py' trước."
        )

    # 2. Đọc dữ liệu OHLCV + Volatility từ Bước 2
    print(f"[1/4] Đọc dữ liệu từ: {input_file.name}")
    df = pd.read_parquet(input_file)
    vol_col = cusum_cfg.get("vol_col", "vol_yang_zhang")
    if vol_col not in df.columns:
        raise KeyError(f"Không tìm thấy cột '{vol_col}' trong dữ liệu đầu vào.")
    print(f"    -> Đã tải {len(df)} phiên giao dịch.")

    # 3. Thiết lập ngưỡng động h_t = k * σ_t và chạy Symmetric CUSUM Filter
    mult = float(cusum_cfg.get("threshold_multiplier", 1.0))
    use_log = bool(cusum_cfg.get("use_log_returns", True))
    min_vol = float(cusum_cfg.get("min_vol", 1e-5))

    dynamic_threshold = mult * df[vol_col]

    print(
        f"[2/4] Chạy Symmetric CUSUM Filter (Ngưỡng h_t = {mult} * {vol_col}, "
        f"Log-returns={use_log})"
    )
    events_df = get_cusum_events_df(
        close=df["Close"],
        threshold=dynamic_threshold,
        use_log_returns=use_log,
        min_threshold=min_vol,
    )

    # Gắn thêm cột volatility gốc tại thời điểm t0 để phục vụ trực tiếp Bước 4 (Triple Barrier)
    events_df[vol_col] = df.loc[events_df.index, vol_col]

    # 4. Đánh giá thống kê lấy mẫu (Sanity Check)
    print("[3/4] Thống kê kết quả lấy mẫu sự kiện CUSUM:")
    stats = evaluate_cusum_sampling(df, events_df, vol_col=vol_col)

    print("    --------------------------------------------------")
    print(f"    - Tổng số bar hợp lệ sau warmup   : {stats['total_valid_bars']}")
    print(f"    - Tổng số sự kiện (t0) được chọn  : {stats['num_events']}")
    print(f"    - Tỷ lệ lấy mẫu (Sampling Ratio)  : {stats['sampling_ratio_pct']}%")
    print(f"    - Khoảng cách TB giữa 2 sự kiện   : {stats['avg_bars_between_events']} phiên")
    print(f"    - Khoảng cách trung vị / tối đa   : {stats['median_bars_between_events']} / {stats['max_bars_between_events']} phiên")
    print(f"    - Số lần kích hoạt Tăng / Giảm    : {stats['up_triggers']} (+1) / {stats['down_triggers']} (-1)")
    print("    --------------------------------------------------")

    if not (200 <= stats["num_events"] <= 3000):
        print(
            "    [CẢNH BÁO] Số sự kiện nằm ngoài khoảng kỳ vọng (vài trăm đến vài nghìn). "
            "Hãy cân nhắc điều chỉnh 'threshold_multiplier' trong configs/config.yaml."
        )

    # 5. Lưu danh sách sự kiện ra file Parquet
    print("[4/4] Xuất danh sách sự kiện ra file Parquet...")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    events_df.to_parquet(output_file, engine="pyarrow", compression="snappy")
    print(f"[SUCCESS] Đã lưu {len(events_df)} sự kiện tại: {output_file.resolve()}")

    print("=" * 60)
    print("HOÀN THÀNH BƯỚC 3 THÀNH CÔNG!")
    print("=" * 60)

    # Vẽ biểu đồ vào figures/step03/
    print("[Biểu đồ] Vẽ biểu đồ kết quả Bước 3")
    plot_step_3()


def plot_step_3(base_dir: Path = BASE_DIR, zoom_year: int = 2020) -> list:
    """
    Vẽ biểu đồ (Bước 3: sự kiện CUSUM).

    Đọc AAPL_cusum_events.parquet + AAPL_ohlcv_volatility.parquet, lưu vào figures/step03/:
      - 01_su_kien_theo_nam.png : số sự kiện theo năm và hướng kích hoạt (S+ > h / S- < -h).
      - 02_su_kien_nam_<zoom_year>.png : sự kiện tăng/giảm đánh dấu trên đường giá một năm.
    """
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import pandas as pd
    from src import plotting as pl

    pl.apply_style()
    paths = pl.data_paths(base_dir)
    out_dir = pl.figure_dir(base_dir, 3)
    events = pl.read_parquet_utc(paths["events_path"])
    close = pl.read_parquet_utc(paths["volatility_path"])["Close"]
    saved = []

    # (1) Số sự kiện mỗi năm, tách theo hướng
    counts = pd.crosstab(events.index.year, events["cusum_trigger_side"])
    x = counts.index.to_numpy()
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.bar(x - 0.18, counts.get(1, 0), 0.34, color=pl.BLUE, label="Sự kiện tăng (S+ > h)")
    ax.bar(x + 0.18, counts.get(-1, 0), 0.34, color=pl.ORANGE, label="Sự kiện giảm (S− < −h)")
    ax.set_xticks(x)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_ylim(0, counts.to_numpy().max() * 1.3)  # chừa chỗ cho chú giải
    ax.set_ylabel("Số sự kiện")
    ax.legend(loc="upper left", ncol=2)
    saved.append(pl.save_fig(fig, out_dir, "01_su_kien_theo_nam"))

    # (2) Minh họa trên đường giá một năm (mặc định 2020: biến động mạnh nên sự kiện dày)
    year = str(zoom_year)
    price = close.loc[year]
    ev = events.loc[year]
    up = ev[ev["cusum_trigger_side"] == 1]
    down = ev[ev["cusum_trigger_side"] == -1]
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.plot(price.index, price, color=pl.GREY, lw=1.1)
    ax.scatter(up.index, price.reindex(up.index), marker="^", s=28, color=pl.BLUE, zorder=3,
               edgecolor="white", lw=0.6, label=f"Sự kiện tăng ({len(up)})")
    ax.scatter(down.index, price.reindex(down.index), marker="v", s=28, color=pl.ORANGE, zorder=3,
               edgecolor="white", lw=0.6, label=f"Sự kiện giảm ({len(down)})")
    ax.set_ylabel("Giá đóng cửa (USD)")
    ax.legend(loc="upper left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    saved.append(pl.save_fig(fig, out_dir, f"02_su_kien_nam_{zoom_year}"))

    print(f"    -> Đã lưu {len(saved)} biểu đồ vào {out_dir}")
    return saved


if __name__ == "__main__":
    # python step03_sample_cusum_events.py              -> chạy Bước 3 rồi vẽ biểu đồ
    # python step03_sample_cusum_events.py --plots-only -> chỉ vẽ lại biểu đồ từ file đầu ra đã có
    if "--plots-only" in sys.argv:
        plot_step_3()
    else:
        run_step_3()
