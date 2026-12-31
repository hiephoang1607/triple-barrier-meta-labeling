from pathlib import Path
import sys
import pandas as pd
import yaml

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.volatility import (
    compare_volatilities,
    get_daily_vol_afml,
    get_yang_zhang_vol,
)


def run_step_2():
    print("=" * 60)
    print("BẮT ĐẦU BƯỚC 2: TÍNH VOLATILITY YANG-ZHANG & ĐỐI CHIẾU AFML")
    print("=" * 60)

    # 1. Đọc file cấu hình
    config_path = BASE_DIR / "configs" / "config.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            data_cfg = cfg["data"]
            vol_cfg = cfg.get("volatility", {})
    else:
        data_cfg = {
            "processed_path": "data/processed/AAPL_ohlcv_cleaned.parquet",
            "volatility_path": "data/processed/AAPL_ohlcv_volatility.parquet",
        }
        vol_cfg = {"window": 20, "lookback_ewm": 100, "shift_periods": 1}

    input_file = BASE_DIR / data_cfg["processed_path"]
    output_file = BASE_DIR / data_cfg.get(
        "volatility_path", "data/processed/AAPL_ohlcv_volatility.parquet"
    )

    if not input_file.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file dữ liệu đầu vào từ Bước 1: {input_file}. "
            f"Vui lòng chạy 'python step01_download_data.py' trước."
        )

    # 2. Đọc dữ liệu OHLCV sạch từ Bước 1
    print(f"[1/4] Đọc dữ liệu từ: {input_file.name}")
    df = pd.read_parquet(input_file)
    print(f"    -> Đã tải {len(df)} dòng dữ liệu.")

    # 3. Tính Yang-Zhang Volatility với shift(1)
    window_yz = vol_cfg.get("window", 20)
    shift_p = vol_cfg.get("shift_periods", 1)
    print(
        f"[2/4] Tính Yang-Zhang Volatility (Window={window_yz}, Shift={shift_p})"
    )
    df["vol_yang_zhang"] = get_yang_zhang_vol(
        df, window=window_yz, shift_periods=shift_p
    )

    # 4. Tính AFML getDailyVol (EWM Std) để đối chiếu
    lookback_ewm = vol_cfg.get("lookback_ewm", 100)
    print(
        f"[3/4] Tính EWM Volatility AFML Snippet 3.1 (Lookback={lookback_ewm}, Shift={shift_p})"
    )
    df["vol_ewm_afml"] = get_daily_vol_afml(
        df["Close"], lookback=lookback_ewm, shift_periods=shift_p
    )

    # 5. Đối chiếu hai độ đo Volatility
    print("[4/4] Báo cáo kết quả kiểm tra & đối chiếu (Sanity Check):")
    metrics = compare_volatilities(df["vol_yang_zhang"], df["vol_ewm_afml"])

    print("    --------------------------------------------------")
    print(f"    - Tương quan Pearson (Pearson Corr) : {metrics['pearson_correlation']}")
    print(f"    - Tương quan Hạng (Spearman Corr)  : {metrics['spearman_correlation']}")
    print(f"    - Sai số tuyệt đối (MAE)           : {metrics['mae']}")
    print(f"    - Tỷ lệ trung bình (YZ / EWM)     : {metrics['mean_ratio_yz_to_ewm']}")
    print("    --------------------------------------------------")

    # 6. Lưu file Parquet kết quả
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_file, engine="pyarrow", compression="snappy")
    print(
        f"[SUCCESS] Đã xuất dữ liệu Volatility ra file: {output_file.resolve()}"
    )

    print("=" * 60)
    print("HOÀN THÀNH BƯỚC 2 THÀNH CÔNG!")
    print("=" * 60)

    # Vẽ biểu đồ vào figures/step02/
    print("[Biểu đồ] Vẽ biểu đồ kết quả Bước 2")
    plot_step_2()


def plot_step_2(base_dir: Path = BASE_DIR) -> list:
    """
    Vẽ biểu đồ (Bước 2: độ biến động).

    Đọc AAPL_ohlcv_volatility.parquet và lưu vào figures/step02/:
      - 01_yang_zhang_vs_ewm.png : độ biến động ngày theo Yang-Zhang (20 phiên) và EWM (span 100).
      - 02_doi_chieu_tung_phien.png : đối chiếu từng phiên hai ước lượng, đường y = x.
    """
    import matplotlib.pyplot as plt
    from src import plotting as pl

    pl.apply_style()
    cfg = pl.load_config(base_dir)
    paths = pl.data_paths(base_dir, cfg)
    out_dir = pl.figure_dir(base_dir, 2)
    vol_cfg = cfg.get("volatility", {})
    window = vol_cfg.get("window", 20)
    span = vol_cfg.get("lookback_ewm", 100)
    df = pl.read_parquet_utc(paths["volatility_path"])
    saved = []

    # (1) Hai chuỗi độ biến động theo thời gian (% mỗi ngày)
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.plot(df.index, df["vol_yang_zhang"] * 100, color=pl.BLUE, lw=0.9,
            label=f"Yang-Zhang ({window} phiên)")
    ax.plot(df.index, df["vol_ewm_afml"] * 100, color=pl.ORANGE, lw=1.3,
            label=f"EWM AFML (span {span})")
    ax.set_ylabel("% mỗi ngày")
    ax.legend(loc="upper left")
    saved.append(pl.save_fig(fig, out_dir, "01_yang_zhang_vs_ewm"))

    # (2) Phân tán từng phiên: điểm nằm trên đường y = x nghĩa là Yang-Zhang cao hơn EWM
    both = df[["vol_yang_zhang", "vol_ewm_afml"]].dropna() * 100
    corr = both.corr().iloc[0, 1]
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.scatter(both["vol_ewm_afml"], both["vol_yang_zhang"], s=4, color=pl.BLUE, alpha=0.35, lw=0)
    upper = float(both.max().max()) * 1.05
    ax.plot([0, upper], [0, upper], color=pl.GREY, lw=1, ls="--")
    ax.set_xlim(0, both["vol_ewm_afml"].max() * 1.1)
    ax.set_ylim(0, upper)
    ax.text(0.03, 0.95, f"Pearson = {pl.vn_number(corr, 3)}", transform=ax.transAxes,
            fontsize=8, va="top", color=pl.TEXT_2)
    ax.set_xlabel("σ EWM (%)")
    ax.set_ylabel("σ Yang-Zhang (%)")
    saved.append(pl.save_fig(fig, out_dir, "02_doi_chieu_tung_phien"))

    print(f"    -> Đã lưu {len(saved)} biểu đồ vào {out_dir}")
    return saved


if __name__ == "__main__":
    # python step02_compute_volatility.py              -> chạy Bước 2 rồi vẽ biểu đồ
    # python step02_compute_volatility.py --plots-only -> chỉ vẽ lại biểu đồ từ file đầu ra đã có
    if "--plots-only" in sys.argv:
        plot_step_2()
    else:
        run_step_2()
