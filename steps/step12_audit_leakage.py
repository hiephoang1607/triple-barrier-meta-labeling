from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import yaml

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.audit import (
    audit_train_test_interval_overlap,
    make_production_model_factory,
    run_full_leakage_audit,
)
from src.cv import PurgedKFold, audit_purged_splits


def _load_daily_feature_matrix(
    base_dir: Path,
    data_cfg: dict,
    feature_cols: list[str],
) -> pd.DataFrame:
    features_file = base_dir / data_cfg.get(
        "features_all_path", "data/processed/AAPL_features_all.parquet"
    )
    if not features_file.exists():
        raise FileNotFoundError(
            f"Không tìm thấy ma trận feature theo bar: {features_file}. "
            "Vui lòng chạy step06_build_features.py trước."
        )

    daily_features = pd.read_parquet(features_file).sort_index()
    missing_cols = [col for col in feature_cols if col not in daily_features.columns]
    if missing_cols:
        raise ValueError(
            f"Ma trận feature theo bar thiếu {len(missing_cols)} cột cần kiểm toán: "
            f"{missing_cols}"
        )
    return daily_features.loc[:, feature_cols]


def run_step_12() -> dict:
    print("=" * 76)
    print("BƯỚC 12: KIỂM TOÁN RÒ RỈ DỮ LIỆU TOÀN DIỆN (LEAKAGE AUDIT)")
    print("=" * 76)

    config_path = BASE_DIR / "configs" / "config.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}

    data_cfg = cfg.get("data", {})
    cv_cfg = cfg.get("cv", {})
    audit_cfg = cfg.get("leakage_audit", {})

    vol_file = BASE_DIR / data_cfg.get(
        "volatility_path", "data/processed/AAPL_ohlcv_volatility.parquet"
    )
    locked_dev_file = BASE_DIR / data_cfg.get(
        "locked_dev_path", "data/processed/AAPL_locked_dev_dataset.parquet"
    )
    locked_oos_file = BASE_DIR / data_cfg.get(
        "locked_oos_path", "data/processed/AAPL_locked_oos_dataset.parquet"
    )
    primary_oof_file = BASE_DIR / data_cfg.get(
        "primary_oof_path", "data/processed/AAPL_primary_oof.parquet"
    )
    meta_oof_file = BASE_DIR / data_cfg.get(
        "meta_oof_path", "data/processed/AAPL_meta_oof.parquet"
    )
    primary_model_file = BASE_DIR / data_cfg.get(
        "primary_model_path", "models/AAPL_primary_model.joblib"
    )
    audit_report_out = BASE_DIR / data_cfg.get(
        "leakage_audit_report_path", "data/processed/AAPL_leakage_audit_report.json"
    )

    for req_file, hint in [
        (vol_file, "step02_compute_volatility.py"),
        (locked_dev_file, "step09_purged_cv_lock_oos.py"),
        (locked_oos_file, "step09_purged_cv_lock_oos.py"),
    ]:
        if not req_file.exists():
            raise FileNotFoundError(
                f"Không tìm thấy tệp dữ liệu bắt buộc: {req_file}. Vui lòng chạy {hint} trước."
            )

    print("[1/5] Đang nạp dữ liệu Development (Train), Holdout OOS (Test) và thanh giá")
    df_bars = pd.read_parquet(vol_file)
    df_dev = pd.read_parquet(locked_dev_file)
    df_oos = pd.read_parquet(locked_oos_file)

    meta_cols = {"t1", "bin", "sample_weight"}
    feature_cols = [c for c in df_dev.columns if c not in meta_cols]

    X_train = df_dev[feature_cols]
    y_train = df_dev["bin"].astype(int)
    t1_train = df_dev["t1"]
    w_train = df_dev["sample_weight"].astype(float)

    X_test = df_oos[feature_cols]
    t1_test = df_oos["t1"]

    # Dùng ma trận theo từng bar để phép trễ trong audit đúng một phiên giao dịch.
    X_daily_bars = _load_daily_feature_matrix(BASE_DIR, data_cfg, feature_cols)

    # Nạp mô hình sản xuất nếu đã lưu từ Bước 8 để kiểm toán trực tiếp bộ chuẩn hóa
    prod_model = joblib.load(primary_model_file) if primary_model_file.exists() else None

    print("[2/5] Kiểm toán nội bộ PurgedKFold + Embargo & ranh giới Out-of-Fold")
    n_splits = int(cv_cfg.get("n_splits", 5))
    pct_embargo = float(cv_cfg.get("pct_embargo", 0.015))
    min_embargo_bars = int(cv_cfg.get("min_embargo_bars", 20))

    pkf = PurgedKFold(
        n_splits=n_splits,
        t1=t1_train,
        pct_embargo=pct_embargo,
        min_embargo_bars=min_embargo_bars,
        bar_index=pd.DatetimeIndex(df_bars.index),
    )
    cv_audit = audit_purged_splits(X=X_train, t1=t1_train, cv_gen=pkf)
    assert cv_audit.passed, (
        f"Phát hiện rò rỉ trong PurgedKFold: overlap={cv_audit.total_overlap_violations}, "
        f"embargo={cv_audit.total_embargo_violations}"
    )

    oof_boundary_checks: dict[str, dict] = {}
    oos_start = pd.Timestamp(cv_cfg.get("oos_start_date", "2023-01-01"))
    if X_train.index.tz is not None and oos_start.tz is None:
        oos_start = oos_start.tz_localize(X_train.index.tz)

    for label_name, oof_path in [
        ("primary_oof", primary_oof_file),
        ("meta_oof", meta_oof_file),
    ]:
        if oof_path.exists():
            df_oof = pd.read_parquet(oof_path)
            valid_oof = df_oof[df_oof["cv_fold"] >= 0] if "cv_fold" in df_oof.columns else df_oof
            if "t1" in valid_oof.columns:
                res_oof = audit_train_test_interval_overlap(
                    t0_train=pd.DatetimeIndex(valid_oof.index),
                    t1_train=valid_oof["t1"],
                    t0_test=pd.DatetimeIndex(X_test.index),
                    t1_test=t1_test,
                )
                oof_boundary_checks[label_name] = res_oof.to_dict()
            else:
                no_oos_leak = bool((valid_oof.index < oos_start).all())
                oof_boundary_checks[label_name] = {
                    "passed": no_oos_leak,
                    "n_oof_rows": int(len(valid_oof)),
                }

    print("[3/5] Đang chạy 5 bài kiểm toán rò rỉ dữ liệu chính")
    # Sharpe của audit chỉ tính trên các phiên của giai đoạn OOS. Truyền cả chuỗi 2012–2025 sẽ
    # chèn ~2.770 ngày lợi suất 0 trước 2023 và làm Sharpe bị pha loãng (~x0.46).
    bars_audit = df_bars[df_bars.index >= X_test.index.min()].copy()

    # Audit 1-3 huấn luyện lại đúng cấu hình Primary production (cùng quy tắc ra tín hiệu
    # high-recall) thay vì RF mặc định, để Sharpe audit đo cùng mô hình với Bước 10-11.
    use_prod_factory = bool(audit_cfg.get("use_production_model", True)) and prod_model is not None
    model_factory = (
        make_production_model_factory(prod_model, t1_train) if use_prod_factory else None
    )
    print(
        f"      -> Thanh giá audit: {bars_audit.index.min().date()} -> {bars_audit.index.max().date()} "
        f"({len(bars_audit)} phiên) | Mô hình: "
        f"{'Primary production' if use_prod_factory else 'RF mặc định'}"
    )

    report = run_full_leakage_audit(
        X_train=X_train,
        y_train=y_train,
        t1_train=t1_train,
        X_test=X_test,
        t1_test=t1_test,
        bars_df=bars_audit,
        trgt=df_bars.get("vol_yang_zhang"),
        sample_weight_train=w_train,
        X_full_daily_bars=X_daily_bars,
        fitted_production_model=prod_model,
        audit_cfg=audit_cfg,
        random_state=int(audit_cfg.get("random_state", 42)),
        model_factory=model_factory,
    )
    report["purged_cv_internal_audit"] = cv_audit.to_dict()
    report["oof_boundary_checks"] = oof_boundary_checks

    print("\n[4/5] KẾT QUẢ CHI TIẾT TỪNG HẠNG MỤC KIỂM TOÁN:")
    for check_key, res in report["checks"].items():
        status = (
            "INCONCLUSIVE" if not res.get("conclusive", True) else ("PASS" if res["passed"] else "FAIL")
        )
        print(f"  - [{status}] {check_key}: {res['details']}")
        print(f"           Metrics: {res['metrics']}")

    # Lưu biên bản kiểm toán JSON và xác nhận trạng thái tổng thể
    audit_report_out.parent.mkdir(parents=True, exist_ok=True)
    with open(audit_report_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n[5/5] Đã lưu báo cáo kiểm toán tại: {audit_report_out}")
    print(
        f"TỔNG KẾT BƯỚC 12: {report['n_checks_passed']}/{report['n_checks_total']} hạng mục đạt chuẩn "
        f"(overall_passed={report['overall_passed']})."
    )

    if bool(audit_cfg.get("strict_fail_on_leakage", False)) and not report["overall_passed"]:
        raise AssertionError("CẢNH BÁO NGHIÊM TRỌNG: Hệ thống không vượt qua kiểm toán rò rỉ dữ liệu!")

    # Vẽ biểu đồ vào figures/step12/
    print("[Biểu đồ] Vẽ biểu đồ kết quả Bước 12")
    plot_step_12()

    return report


def plot_step_12(base_dir: Path = BASE_DIR) -> list:
    """
    Vẽ biểu đồ (Bước 12: kiểm toán rò rỉ).

    Đọc AAPL_leakage_audit_report.json, lưu vào figures/step12/:
      - 01_sharpe_cac_bai_kiem_toan.png : Sharpe kiểm toán của mô hình gốc so với sau từng can
        thiệp (hoán vị nhãn: trung bình, thanh là min-max của các lần hoán vị; trễ đặc trưng
        1 phiên; bỏ đặc trưng top-1), kèm kết quả PASS/FAIL của 5 bài.
    """
    import json

    import matplotlib.pyplot as plt
    from src import plotting as pl

    pl.apply_style()
    paths = pl.data_paths(base_dir)
    out_dir = pl.figure_dir(base_dir, 12)
    with open(paths["leakage_audit_report_path"], "r", encoding="utf-8") as f:
        report = json.load(f)
    checks = report["checks"]
    perm = checks["1_label_permutation_sharpe_zero"]["metrics"]
    lag = checks["2_one_bar_feature_lag_stability"]["metrics"]
    abl = checks["3_top1_feature_ablation"]["metrics"]
    saved = []

    names = ["Mô hình gốc",
             f"Hoán vị nhãn\n(TB {perm['n_permutations']} lần)",
             "Trễ đặc trưng\n1 phiên",
             f"Bỏ {abl['top_feature_dropped']}"]
    values = [perm["original_oos_sharpe"], perm["permuted_mean_sharpe"],
              lag["lagged_1bar_sharpe"], abl["ablated_model_sharpe"]]
    colors = [pl.BLUE, pl.ORANGE, pl.AQUA, pl.AQUA]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7, 2.8), gridspec_kw={"width_ratios": [1.7, 1]})
    a1.bar(range(4), values, color=colors, width=0.6)
    # Thanh min-max của các lần hoán vị nhãn
    a1.errorbar(1, perm["permuted_mean_sharpe"],
                yerr=[[perm["permuted_mean_sharpe"] - perm["permuted_min_sharpe"]],
                      [perm["permuted_max_sharpe"] - perm["permuted_mean_sharpe"]]],
                color=pl.TEXT, capsize=4, lw=1)
    for i, v in enumerate(values):
        a1.text(i + 0.33, v, pl.vn_number(v, 3), va="center", fontsize=7)
    a1.axhline(0, color="#999999", lw=0.8)
    a1.axhline(perm["max_mean_perm_sharpe_one_sided"], color=pl.ORANGE, ls=":", lw=0.9,
               label="Ngưỡng tối đa của Sharpe hoán vị TB")
    a1.legend(loc="lower right", fontsize=7)
    a1.set_xticks(range(4))
    a1.set_xticklabels(names, fontsize=7)
    a1.set_ylabel("Sharpe kiểm toán (năm hóa)")

    # Bảng tóm tắt 5 bài kiểm toán
    a2.axis("off")
    labels = ["1. Hoán vị nhãn", "2. Trễ đặc trưng 1 phiên", "3. Bỏ đặc trưng top-1",
              "4. Chồng lấn [t0, t1]", "5. Scaler chỉ fit train"]
    for i, (key, label) in enumerate(zip(checks, labels)):
        ok = checks[key]["passed"]
        y = 0.88 - i * 0.18
        a2.text(0.0, y, label, fontsize=8, transform=a2.transAxes)
        a2.text(1.0, y, "PASS" if ok else "FAIL", fontsize=8, fontweight="bold", ha="right",
                color=pl.BLUE if ok else pl.ORANGE, transform=a2.transAxes)
    a2.set_title(f"Kết quả: {report['n_checks_passed']}/{report['n_checks_total']} bài đạt", fontsize=9)
    saved.append(pl.save_fig(fig, out_dir, "01_sharpe_cac_bai_kiem_toan"))

    print(f"    -> Đã lưu {len(saved)} biểu đồ vào {out_dir}")
    return saved


if __name__ == "__main__":
    # python step12_audit_leakage.py              -> chạy Bước 12 rồi vẽ biểu đồ
    # python step12_audit_leakage.py --plots-only -> chỉ vẽ lại biểu đồ từ file đầu ra đã có
    if "--plots-only" in sys.argv:
        plot_step_12()
    else:
        run_step_12()
