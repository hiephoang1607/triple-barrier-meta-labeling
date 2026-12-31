"""Bước 36: một mô hình học chung 30 mã Dow Jones, thay cho 30 mô hình học riêng.

Dùng kiểu nhãn và rào đã chọn ở Bước 35. Hai bộ đặc trưng chốt trước:
  - base : đặc trưng cũ, bỏ những cột chủ yếu phản ánh "đây là mã nào" (mức giá, thanh khoản riêng của mã);
  - cross: thêm hạng của mã trong rổ 30 mã tại cùng ngày (động lượng, volatility, khối lượng).
Các mã biến động cùng nhau, nên nhóm CPCV được chia theo NGÀY chung và purge áp dụng cho sự kiện của mọi mã:
nếu một ngày nằm trong test thì không mã nào có nhãn chạm tới ngày đó trong train.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src import cpcv_runner as runner
from src.cpcv import CombinatorialPurgedCV
from src.cpcv_runner import load_config
from src.improve_common import log_trials, out_dir, write_json
from src.improve_eval import Book, best_config, evaluate, make_book, path_sides, print_summary
from src.improve_model import SplitData, run_split
from src.improve_train import config_hash, input_frames, latest_t1, load_predictions, load_source, progress, save_split, source_book_folder
from src.side_label_step import LABELS as OLD_LABELS, OLD, old_sides, plot_configs

LABELS = {OLD: "TBL cũ", "rieng": "Nhãn mới, mỗi mã học riêng", "pooled_base": "Học chung, đặc trưng cũ",
          "pooled_cross": "Học chung, thêm hạng trong rổ"}
DAY_END = pd.Timedelta("1ms")
_CACHE: Dict[str, Any] = {}


class PooledPurgedCV(CombinatorialPurgedCV):
    """CPCV cho nhiều mã: nhóm là các khoảng ngày liên tục có số sự kiện gần bằng nhau, một ngày chỉ thuộc một nhóm."""

    def __init__(self, n_groups: int, n_test_groups: int, t0_pos: np.ndarray, t1_pos: np.ndarray, purge_days: int, embargo_days: int) -> None:
        order = pd.RangeIndex(len(t0_pos))
        super().__init__(n_groups, n_test_groups, pd.Series(pd.to_datetime(order), index=pd.to_datetime(order)),
                         pd.DatetimeIndex(pd.to_datetime(order)), purge_days, embargo_days)
        if (np.diff(t0_pos) < 0).any() or (t1_pos < t0_pos).any():
            raise ValueError("Sự kiện phải xếp theo thời gian và có t1 >= t0.")
        self.t0_pos_, self.t1_pos_ = np.asarray(t0_pos), np.asarray(t1_pos)
        first = np.searchsorted(self.t0_pos_, self.t0_pos_, side="left")   # số sự kiện trước ngày này
        self.group_ids = np.minimum(first * n_groups // len(t0_pos), n_groups - 1)
        if len(np.unique(self.group_ids)) != n_groups:
            raise ValueError("Có nhóm rỗng.")


def audit_pooled(cv: PooledPurgedCV) -> Dict[str, Any]:
    """Kiểm tra độc lập: đánh dấu mọi ngày bị một nhãn test phủ, rồi đếm sự kiện train chạm vào các ngày đó."""
    n_days, bad, sizes = int(cv.t1_pos_.max()) + 2, 0, []
    for tr, te in cv.split():
        mark = np.zeros(n_days + 1)
        np.add.at(mark, cv.t0_pos_[te], 1)
        np.add.at(mark, cv.t1_pos_[te] + 1, -1)
        covered = np.concatenate([[0], np.cumsum(np.cumsum(mark[:-1]) > 0)])
        lo = np.maximum(cv.t0_pos_[tr] - cv.purge_days, 0)
        hi = np.minimum(cv.t1_pos_[tr] + cv.purge_days, n_days - 1)
        bad += int((covered[hi + 1] - covered[lo] > 0).sum())
        sizes.append(len(tr))
    return {"n_events": len(cv.t0_pos_), "n_splits": cv.get_n_splits(), "n_paths": cv.n_paths, "overlap_or_purge_violations": bad,
            "train_size_min": min(sizes), "train_size_max": max(sizes), "passed": bad == 0}


def cross_features(bars: Dict[str, pd.DataFrame], windows: List[int], vol_col: str) -> Dict[str, pd.DataFrame]:
    """Hạng (0-1) của mỗi mã trong rổ tại từng ngày, chỉ dùng giá tới Close của ngày đó."""
    close = pd.DataFrame({t: b["Close"] for t, b in bars.items()})
    dollar = pd.DataFrame({t: b["Close"] * b["Volume"] for t, b in bars.items()})
    raw = {f"xs_rank_ret_{w}": close.pct_change(w, fill_method=None) for w in windows}
    raw["xs_rank_vol"] = pd.DataFrame({t: b[vol_col] for t, b in bars.items()})
    raw["xs_rank_volume_surge"] = dollar.rolling(5).mean() / dollar.rolling(60).mean()
    ranks = {k: v.rank(axis=1, pct=True) for k, v in raw.items()}
    breadth = (close > close.rolling(50).mean()).where(close.rolling(50).mean().notna()).mean(axis=1)
    return {t: pd.DataFrame({**{k: v[t] for k, v in ranks.items()}, "xs_breadth_50": breadth}) for t in bars}


def ticker_share(x: pd.DataFrame, ticker: np.ndarray) -> pd.Series:
    """Phần phương sai của mỗi đặc trưng chỉ do khác biệt trung bình giữa các mã."""
    g = x.groupby(ticker)
    n = g.size()
    var = x.var(ddof=0)
    between = (g.mean().sub(x.mean()) ** 2).mul(n, axis=0).sum() / len(x)
    return (between / var.where(var > 0)).fillna(0.0)


def load_pool(cfg: Dict[str, Any], barrier: str) -> Dict[str, Any]:
    """Gộp sự kiện của 30 mã. Cộng thêm vài micro giây theo mã để t0 không trùng, thứ tự ngày giữ nguyên."""
    imp, tickers = cfg["improve"], list(cfg["dow30"]["tickers"])
    src = {t: load_source(cfg, t) for t in tickers}
    cross = cross_features({t: s["bars"] for t, s in src.items()}, list(imp["pooled"]["cross_windows"]), str(cfg["triple_barrier"]["vol_col"]))
    xs, crosses, vols, t1s, names, labels = [], [], [], [], [], {(barrier, 1): [], (barrier, -1): []}
    for i, t in enumerate(tickers):
        d, days = src[t]["data"], src[t]["data"].x.index
        index = pd.DatetimeIndex(days).as_unit("us") + pd.Timedelta(i, "us")
        xs.append(d.x.set_axis(index))
        crosses.append(cross[t].reindex(days).set_axis(index))
        vols.append(d.vol.set_axis(index))
        t1s.append(latest_t1(d.labels).set_axis(index))
        names.append(pd.Series(t, index=index))
        for k in labels:
            lab = d.labels[k].set_axis(index)
            # t1 lùi về cuối ngày, để sự kiện bắt đầu đúng ngày t1 của một mã khác vẫn bị coi là chồng lấn
            labels[k].append(lab.assign(t1=pd.DatetimeIndex(lab["t1"]).as_unit("us") + DAY_END))
    order = pd.concat(names).sort_index().index
    x = pd.concat(xs).loc[order]
    calendar = pd.DatetimeIndex(sorted(set().union(*[s["bars"].index for s in src.values()]))).as_unit("us")
    t1 = pd.concat(t1s).loc[order]
    t0_pos = calendar.searchsorted(order, side="right") - 1
    t1_pos = calendar.get_indexer(pd.DatetimeIndex(t1))
    cp = cfg["cpcv"]
    splitter = PooledPurgedCV(t0_pos=t0_pos, t1_pos=t1_pos, purge_days=int(cp["purge_days"]), embargo_days=int(cp["embargo_days"]), **cp["pilot"])
    return {"x": {"base": x, "cross": pd.concat([x, pd.concat(crosses).loc[order]], axis=1)},
            "labels": {k: pd.concat(v).loc[order] for k, v in labels.items()}, "vol": pd.concat(vols).loc[order],
            "ticker": pd.concat(names).loc[order], "splitter": splitter, "sources": src}


def chosen_labels(cfg: Dict[str, Any]) -> Tuple[str, str]:
    """(rào, kiểu chiều lệnh) đã chọn ở Bước 35."""
    file = out_dir(cfg, "step35") / "side_labels.json"
    if not file.exists():
        raise FileNotFoundError("Chưa có kết quả Bước 35. Vui lòng chạy steps/step35_train_side_labels.py trước.")
    barrier, mode = json.loads(file.read_text(encoding="utf-8"))["chosen"].split("_")
    return barrier, mode


def pool_folder(cfg: Dict[str, Any], barrier: str, mode: str, pool: Dict[str, Any]) -> Path:
    frames = [f for s in pool["sources"].values() for f in input_frames(s["events"], s["bars"])]
    extra = {"side_labels": cfg["improve"]["side_labels"], "pooled": cfg["improve"]["pooled"], "barrier": barrier, "mode": mode}
    return out_dir(cfg, "step36", f"pooled_{config_hash(cfg, extra, frames)}")


def _init(mode: str, embargo_days: Any = None) -> None:
    warnings.filterwarnings("ignore")


def _worker(feature_set: str, split_id: int, barrier: str, mode: str, folder: str) -> Dict[str, Any]:
    cfg = load_config()
    if not _CACHE:
        _CACHE.update(load_pool(cfg, barrier))
    p = _CACHE
    tr, te = p["splitter"].split_indices(split_id)
    x = p["x"][feature_set]
    share = ticker_share(x.iloc[tr], p["ticker"].iloc[tr].to_numpy())
    drop = share.index[share > float(cfg["improve"]["pooled"]["max_ticker_share"])].tolist()
    pred, oof, info = run_split(SplitData(x, p["labels"], p["vol"]), tr, te, [barrier], [mode], cfg, drop=drop)
    name = f"pooled_{feature_set}"
    pred, oof = pred.assign(config=name), oof.assign(config=name)
    pred.insert(0, "split_id", split_id)
    pred.insert(1, "group_id", p["splitter"].group_ids[te])
    pred.insert(2, "ticker", p["ticker"].iloc[te])
    oof.insert(0, "ticker", p["ticker"].loc[oof.index])
    info["configs"] = {name: info["configs"][f"{barrier}_{mode}"]}
    info = {"source": feature_set, "split_id": split_id, "dropped_ticker_features": drop, **info}
    save_split(Path(folder) / f"{feature_set}_split_{split_id:04d}", pred, oof, info)
    return info


def train_pool(cfg: Dict[str, Any], barrier: str, mode: str) -> Tuple[Dict[str, Any], Path]:
    pool = load_pool(cfg, barrier)
    audit = audit_pooled(pool["splitter"])
    if not audit["passed"]:
        raise RuntimeError(f"Bộ chia chung không đạt kiểm tra: {audit}")
    pool["audit"] = audit
    folder = pool_folder(cfg, barrier, mode, pool)
    n = pool["splitter"].get_n_splits()
    tasks = [(f, s, barrier, mode, str(folder)) for f in cfg["improve"]["pooled"]["feature_sets"] for s in range(n)
             if not (folder / f"{f}_split_{s:04d}.json").exists()]
    jobs = runner.resolve_jobs(cfg)
    print(f"    {audit['n_events']:,} sự kiện, bộ chia PASS: 0 sự kiện train chạm ngày test ở mọi mã | còn {len(tasks)} lần chia, {jobs} tiến trình", flush=True)
    if tasks:
        progress(runner.run_in_pool(_worker, tasks, "", jobs, initializer=_init), len(tasks))
    return pool, folder


def pooled_sides(pool: Dict[str, Any], preds: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Chiều lệnh theo path của từng mã từ dự báo chung."""
    out, matrix = {}, pool["splitter"].path_matrix()
    for i, (t, s) in enumerate(pool["sources"].items()):
        df = preds[preds["ticker"] == t]
        days = pd.DatetimeIndex(s["data"].x.index)
        out[t] = path_sides(df.set_axis(df.index - pd.Timedelta(i, "us")), matrix, days.as_unit("us"))
    return out


def load_pool_split(folder: Path, feature_set: str, n: int) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, Any]]]:
    stems = [folder / f"{feature_set}_split_{i:04d}" for i in range(n)]
    preds = pd.concat([pd.read_parquet(f"{s}.parquet") for s in stems])
    oof = pd.concat([pd.read_parquet(f"{s}_oof.parquet").assign(split_id=i) for i, s in enumerate(stems)])
    return preds, oof, [json.loads(Path(f"{s}.json").read_text(encoding="utf-8")) for s in stems]


def ticker_books(cfg: Dict[str, Any], pool: Dict[str, Any], sides: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, Book]:
    """sides: cấu hình -> mã -> (path x sự kiện)."""
    return {t: make_book(cfg, s["bars"], pd.DatetimeIndex(s["data"].x.index), {c: v[t] for c, v in sides.items()}) for t, s in pool["sources"].items()}


def run_pooled() -> Dict[str, Any]:
    cfg = load_config()
    imp, n_perm = cfg["improve"], int(cfg["improve"]["trend_check"]["n_permutations"])
    barrier, mode = chosen_labels(cfg)
    print(f"[1/4] Gộp 30 mã, nhãn đã chọn ở Bước 35: {OLD_LABELS[f'{barrier}_{mode}']}", flush=True)
    pool, folder = train_pool(cfg, barrier, mode)

    print("[2/4] Ghép path", flush=True)
    n, tickers = pool["splitter"].get_n_splits(), list(pool["sources"])
    sides: Dict[str, Dict[str, np.ndarray]] = {OLD: {}, "rieng": {}}
    for t in tickers:
        s = pool["sources"][t]
        days = pd.DatetimeIndex(s["data"].x.index)
        sides[OLD][t] = old_sides(cfg, t, days)
        own, _ = load_predictions(source_book_folder(cfg, t), s["splitter"].get_n_splits())
        sides["rieng"][t] = path_sides(own[own["config"] == f"{barrier}_{mode}"], s["splitter"].path_matrix(), days)
    auc, info = {}, {}
    for f in imp["pooled"]["feature_sets"]:
        preds, _, infos = load_pool_split(folder, f, n)
        name = f"pooled_{f}"
        sides[name], info[name] = pooled_sides(pool, preds), infos
        keys = [k for k in ("meta_auc_test", "long_auc_test", "short_auc_test") if infos[0]["configs"][name][k] is not None]
        auc[name] = {k: round(float(np.mean([i["configs"][name][k] for i in infos])), 4) for k in keys}

    print(f"[3/4] Backtest và so với {n_perm} lượt chọn ngẫu nhiên", flush=True)
    barriers = {OLD: "b2", **{c: barrier for c in sides if c != OLD}}
    res = evaluate(cfg, ticker_books(cfg, pool, sides), barriers, n_perm)
    print_summary(res["summary"], LABELS, res["buy_hold_sharpe"], "Danh mục 30 mã, trung vị 5 path")
    new = [f"pooled_{f}" for f in imp["pooled"]["feature_sets"]]
    chosen = best_config(res["summary"], new, imp)
    for c, a in auc.items():
        print(f"{LABELS[c]}: AUC test primary mua {a['long_auc_test']:.3f}, meta {a['meta_auc_test']:.3f}")
    print(f"Cấu hình đi tiếp: {LABELS[chosen]}")

    print("[4/4] Lưu kết quả")
    out = out_dir(cfg, "step36")
    res["table"].to_csv(out / "pooled_paths.csv", index=False, encoding="utf-8-sig")
    log_trials(cfg, 36, res["daily"][[c for c in res["daily"] if c.split("|")[0] in new]])
    features = {c: pd.Series([f for i in v for f in i[f"features_{barrier}"]["1"]]).value_counts().head(15).to_dict() for c, v in info.items()}
    report = {"chosen": chosen, "labels": f"{barrier}_{mode}", "folder": folder.name, "audit": pool["audit"], "dow30_portfolio": res["summary"],
              "buy_hold_sharpe": res["buy_hold_sharpe"], "auc_test": auc, "top_long_features_out_of_15_splits": features,
              "dropped_ticker_features": sorted(set(f for v in info.values() for i in v for f in i["dropped_ticker_features"])),
              "notes": ["Nhóm CPCV chia theo ngày chung, purge áp dụng cho sự kiện của mọi mã.",
                        "Siêu tham số vẫn là bộ cố định từ AAPL, không tune lại."]}
    write_json(out / "pooled.json", report)
    fig = plot_configs({"Danh mục 30 mã": res}, LABELS, 36, "01_hoc_chung", chosen)
    print(f"    -> {out}\n    -> {fig}")
    return report
