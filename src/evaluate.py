"""Đánh giá dự đoán so với thực tế (mục 2.4(b), K1b, issue #22): tỉ lệ 7:3, dạng 33 chiều ("full").

Luồng: với mỗi mô hình trong `MODELS` và mỗi seed, `fit_run` đọc tham số tốt nhất của kịch bản K1 từ
`results/results_<mô hình>.csv`, fit lại pipeline CHỈ trên train, chấm điểm validation và kiểm tra PR-AUC khớp
CSV (chứng minh tái lập). Kết quả là một `Run` mỗi (mô hình, seed); mọi bảng/hình bên dưới nhận `runs`
= {tên mô hình: {seed: Run}} do `evaluate_models` trả về.

Móc mở rộng: thêm mô hình = thêm 1 dòng vào `MODELS` (hoặc truyền `models=` riêng), ví dụ SVM RBF khi #20/#49 xong:
`MODELS["svm_rbf"] = ModelSpec(build_svm_rbf, "svm_rbf", score_kind="decision", calibrate=True)`.
`calibrate=True` bọc estimator bằng `CalibratedClassifierCV(method="sigmoid", cv=5, ensemble=False)` (Platt
scaling) NẰM TRONG pipeline, nên calibrator chỉ fit trên train (cross-fit trong train), không nhìn validation.
`ensemble=False`: bộ Platt học từ dự đoán out-of-fold nhưng estimator cuối vẫn là SVC fit trên TOÀN train, nên
score = hàm đơn điệu của decision_function và AUC bằng AUC trong CSV. SVM sẽ dùng cách này vì decision_function
không phải xác suất.

Ngưỡng: "mặc định" = 0,5 với xác suất, 0 với decision_function (`models.score_function`); "oof" = ngưỡng F1 tốt
nhất trên dự đoán out-of-fold của train (cùng cách `run_classification(thr_source="oof")`), không nhìn nhãn
validation. Nhãn dự đoán = score >= ngưỡng. Hình lưu vào `results/figures/k1b_*.png` qua `eda.save_fig`.
"""
from dataclasses import dataclass
from typing import Callable, Optional

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.config import RESULTS_DIR
from src.data import TARGET
from src.eda import EDU_NAMES, FIG_DIR, MAR_NAMES, SEX_NAMES, save_fig
from src.models import build_logistic, build_naive_bayes, build_pipeline, choose_threshold, score_function

RATIO = "7:3"
FORM = "full"
THRESHOLDS = ("default", "oof")  # hai kiểu ngưỡng; "default" = 0,5 (xác suất) hoặc 0 (decision_function)
THR_LABEL = {"default": "ngưỡng mặc định", "oof": "ngưỡng oof"}
FN_FEATURES = ["PAY_1", "N_LATE", "LIMIT_BAL", "BILL_AMT1", "PAY_AMT1", "UTIL_RATIO", "AGE"]
_PALETTE = ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#9d755d"]


@dataclass(frozen=True)
class ModelSpec:
    """Mô tả 1 mô hình cho K1b.

    factory: callable(params: dict) -> estimator MỚI (vd `build_naive_bayes`).
    results_name: đọc tham số từ `results/results_<results_name>.csv` (kịch bản K1); None nếu dùng `params_fn`.
    score_kind: "auto" | "proba" | "decision" (xem `models.score_function`).
    calibrate: True -> Platt scaling (`CalibratedClassifierCV(method="sigmoid", cv=calibrate_cv, ensemble=False)`) bên
        trong pipeline,
        chỉ fit trên train; score thành xác suất (cần cho SVM).
    params_fn: tùy chọn callable(ratio, form, seed) -> (params, val_pr_auc hoặc None) thay cho đọc CSV.
    """
    factory: Callable
    results_name: Optional[str] = None
    score_kind: str = "auto"
    calibrate: bool = False
    calibrate_cv: int = 5
    params_fn: Optional[Callable] = None


MODELS = {
    "naive_bayes": ModelSpec(build_naive_bayes, "naive_bayes"),
    "logistic": ModelSpec(build_logistic, "logistic"),
    # SVM RBF: thêm khi #20 (PR #49) merge, một dòng:
    # "svm_rbf": ModelSpec(build_svm_rbf, "svm_rbf", score_kind="decision", calibrate=True),
}


@dataclass
class Run:
    """Kết quả fit lại 1 (mô hình, seed): pipeline đã fit trên train + điểm validation + hai ngưỡng."""
    name: str
    seed: int
    pipeline: object
    X_va: pd.DataFrame
    y_va: pd.Series
    score: np.ndarray
    kind: str            # "proba" | "decision" (loại score thật sự dùng)
    thr_default: float
    thr_oof: float
    csv_pr_auc: Optional[float] = None   # val_pr_auc ghi trong CSV (None nếu không có)
    refit_pr_auc: Optional[float] = None  # val_pr_auc khi fit lại (pipeline gốc, chưa Platt)
    params: Optional[dict] = None

    @property
    def is_proba(self) -> bool:
        return self.kind == "proba"

    def threshold(self, which="oof") -> float:
        if which == "oof":
            return self.thr_oof
        if which == "default":
            return self.thr_default
        raise ValueError(f"ngưỡng không hợp lệ: {which!r} (chọn 'default' hoặc 'oof')")

    def pred(self, which="oof") -> np.ndarray:
        """Nhãn dự đoán 0/1 = score >= ngưỡng."""
        return (self.score >= self.threshold(which)).astype(int)


# ---------------------------------------------------------------- fit lại từ CSV
def best_params(spec: ModelSpec, ratio, form, seed, scenario="K1", results_dir=RESULTS_DIR, use_derived=True):
    """(params, val_pr_auc) của lượt K1 khớp (ratio, form, seed) trong `results_<spec.results_name>.csv`.

    Lọc thêm balancing B0_none và `derived`; phải khớp đúng 1 dòng, nếu không ValueError.
    """
    if spec.params_fn is not None:
        return spec.params_fn(ratio, form, seed)
    if spec.results_name is None:
        raise ValueError("ModelSpec cần `results_name` hoặc `params_fn`")
    path = f"{results_dir}/results_{spec.results_name}.csv"
    d = pd.read_csv(path, encoding="utf-8")
    m = ((d["scenario"] == scenario) & (d["ratio"] == ratio) & (d["data_form"] == form) & (d["seed"] == seed)
         & (d["balancing"] == "B0_none") & (d["derived"].astype(str) == str(use_derived)))
    d = d[m]
    if len(d) != 1:
        raise ValueError(f"{path}: cần đúng 1 dòng ({scenario}, {ratio}, {form}, seed={seed}), thấy {len(d)}")
    row = d.iloc[0]
    return json.loads(row["params"]), float(row["val_pr_auc"])


def _make_estimator(spec: ModelSpec, params: dict):
    est = spec.factory(dict(params))
    if spec.calibrate:
        est = CalibratedClassifierCV(est, method="sigmoid", cv=spec.calibrate_cv, ensemble=False)
    return est


def _oof_threshold(pipe, X_tr, y_tr, kind, cfg, seed, n_jobs=1):
    """Ngưỡng F1 tốt nhất trên dự đoán out-of-fold của train (cùng CV/seed với `run_classification`)."""
    cv = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=seed)
    oof = cross_val_predict(clone(pipe), X_tr, y_tr, cv=cv, n_jobs=n_jobs,
                            method="predict_proba" if kind == "proba" else "decision_function")
    return choose_threshold(y_tr, oof[:, 1] if oof.ndim == 2 else oof)


def fit_run(name, spec, df, splits, cfg, seed, ratio=RATIO, form=FORM, results_dir=RESULTS_DIR,
            scenario="K1", check=True, atol=1e-6, n_jobs=1) -> Run:
    """Fit lại mô hình tốt nhất của (ratio, form, seed) trên train, chấm validation, tính 2 ngưỡng.

    `df`: dữ liệu sau add_derived_features (có TARGET); `splits`: make_splits (nhãn index, `.loc`).
    `check=True`: so val PR-AUC fit lại với `val_pr_auc` trong CSV (sai lệch > atol -> AssertionError). Với
    `calibrate=True` điểm đã qua Platt nên so trên bản pipeline GỐC (không bọc), fit thêm một lần.
    """
    params, csv_pr = best_params(spec, ratio, form, seed, scenario, results_dir, cfg["use_derived"])
    X, y = df.drop(columns=TARGET), df[TARGET]
    tr, va = splits[(ratio, seed)]
    X_tr, y_tr, X_va, y_va = X.loc[tr], y.loc[tr], X.loc[va], y.loc[va]
    pipe = build_pipeline(_make_estimator(spec, params), form, cfg, seed).fit(X_tr, y_tr)
    fn, thr0 = score_function(pipe, "proba" if spec.calibrate else spec.score_kind)
    kind = "proba" if thr0 == 0.5 else "decision"
    s_va = np.asarray(fn(pipe, X_va), dtype=float)
    refit_pr = float(average_precision_score(y_va, s_va))
    if spec.calibrate:  # điểm sau Platt khác điểm trong CSV: so trên pipeline gốc
        base = build_pipeline(spec.factory(dict(params)), form, cfg, seed).fit(X_tr, y_tr)
        bfn, _ = score_function(base, spec.score_kind)
        refit_pr = float(average_precision_score(y_va, bfn(base, X_va)))
    if check and csv_pr is not None and not np.isclose(refit_pr, csv_pr, rtol=0, atol=atol):
        raise AssertionError(f"{name} seed={seed}: val PR-AUC fit lại {refit_pr:.8f} khác CSV {csv_pr:.8f} "
                             f"(atol={atol}); không tái lập được lượt K1")
    thr_oof = _oof_threshold(pipe, X_tr, y_tr, kind, cfg, seed, n_jobs)
    return Run(name, seed, pipe, X_va, y_va, s_va, kind, float(thr0), float(thr_oof),
               csv_pr_auc=csv_pr, refit_pr_auc=refit_pr, params=params)


def evaluate_models(df, splits, cfg, models=None, ratio=RATIO, form=FORM, seeds=None, results_dir=RESULTS_DIR,
                    scenario="K1", check=True, n_jobs=1, verbose=True) -> dict:
    """{tên mô hình: {seed: Run}} cho mọi mô hình trong `models` (mặc định `MODELS`) và mọi seed (mặc định cfg['seeds'])."""
    models = MODELS if models is None else models
    seeds = list(cfg["seeds"]) if seeds is None else list(seeds)
    runs = {}
    for name, spec in models.items():
        runs[name] = {}
        for seed in seeds:
            runs[name][seed] = fit_run(name, spec, df, splits, cfg, seed, ratio, form, results_dir, scenario,
                                       check, n_jobs=n_jobs)
            if verbose:
                r = runs[name][seed]
                print(f"{name} seed={seed} {r.params} val PR-AUC={r.refit_pr_auc:.6f} (CSV {r.csv_pr_auc}) "
                      f"thr oof={r.thr_oof:.4f}")
    return runs


def reproduction_table(runs) -> pd.DataFrame:
    """Bảng đối chiếu val PR-AUC (CSV vs fit lại) mỗi (mô hình, seed) và chênh lệch tuyệt đối."""
    rows = [{"model": n, "seed": s, "params": json.dumps(r.params, ensure_ascii=False), "csv_pr_auc": r.csv_pr_auc,
             "refit_pr_auc": r.refit_pr_auc,
             "abs_diff": abs(r.refit_pr_auc - r.csv_pr_auc) if r.csv_pr_auc is not None else np.nan}
            for n, d in runs.items() for s, r in d.items()]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- confusion matrix
def confusion_counts(y_true, score, threshold) -> np.ndarray:
    """[[TN, FP], [FN, TP]]; nhãn dự đoán = score >= threshold."""
    pred = (np.asarray(score, dtype=float) >= threshold).astype(int)
    return confusion_matrix(np.asarray(y_true), pred, labels=[0, 1])


def confusion_table(runs, stat="mean") -> pd.DataFrame:
    """Confusion matrix + precision/recall (lớp vỡ nợ) theo (mô hình, ngưỡng), trung bình (`stat="mean"`) hoặc độ lệch
    chuẩn (`"std"`, ddof=1) trên các seed. Cột TN, FP, FN, TP là SỐ ĐẾM trên validation; precision/recall tính
    từng seed rồi mới gộp."""
    if stat not in ("mean", "std"):
        raise ValueError("stat phải là 'mean' hoặc 'std'")
    rows = {}
    for name, d in runs.items():
        for which in THRESHOLDS:
            recs = []
            for r in d.values():
                (tn, fp), (fn, tp) = confusion_counts(r.y_va, r.score, r.threshold(which))
                recs.append({"TN": tn, "FP": fp, "FN": fn, "TP": tp,
                             "precision": tp / (tp + fp) if tp + fp else 0.0,
                             "recall": tp / (tp + fn) if tp + fn else 0.0})
            t = pd.DataFrame(recs)
            rows[(name, which)] = t.mean() if stat == "mean" else t.std(ddof=1)
    out = pd.DataFrame(rows).T
    out.index.names = ["model", "threshold"]
    return out


def plot_confusion(runs, seed=0, path=FIG_DIR / "k1b_confusion.png"):
    """Lưới confusion matrix (hàng = mô hình, cột = ngưỡng mặc định / oof) cho 1 seed; ô ghi số đếm và % theo hàng."""
    names = list(runs)
    fig, axes = plt.subplots(len(names), 2, figsize=(7, 3.2 * len(names)), squeeze=False)
    for i, name in enumerate(names):
        r = runs[name][seed]
        for j, which in enumerate(THRESHOLDS):
            ax = axes[i, j]
            cm = confusion_counts(r.y_va, r.score, r.threshold(which))
            pct = cm / cm.sum(axis=1, keepdims=True)
            ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, f"{cm[a, b]}\n({pct[a, b]:.0%})", ha="center", va="center",
                            color="white" if pct[a, b] > 0.5 else "black")
            ax.set_xticks([0, 1], ["dự đoán 0", "dự đoán 1"])
            ax.set_yticks([0, 1], ["thực tế 0", "thực tế 1"])
            ax.set_title(f"{name}, {THR_LABEL[which]} = {r.threshold(which):.3g}", fontsize=9)
    return save_fig(fig, path)


# ---------------------------------------------------------------- ROC / PR
def plot_roc_pr(runs, seed=0, path=FIG_DIR / "k1b_roc_pr.png"):
    """ROC (trái) và Precision-Recall (phải) chồng các mô hình, 1 seed; legend ghi AUC / AP, kèm đường cơ sở
    (đường chéo cho ROC; tỉ lệ vỡ nợ trên validation cho PR). Dùng score thô nên không cần là xác suất."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    prev = None
    for k, (name, d) in enumerate(runs.items()):
        r = d[seed]
        y = np.asarray(r.y_va)
        prev = y.mean()
        fpr, tpr, _ = roc_curve(y, r.score)
        prec, rec, _ = precision_recall_curve(y, r.score)
        c = _PALETTE[k % len(_PALETTE)]
        a1.plot(fpr, tpr, color=c, label=f"{name} (AUC = {roc_auc_score(y, r.score):.3f})")
        a2.plot(rec, prec, color=c, label=f"{name} (PR-AUC = {average_precision_score(y, r.score):.3f})")
    a1.plot([0, 1], [0, 1], "k--", lw=1, label="ngẫu nhiên")
    a1.set(xlabel="FPR", ylabel="TPR", title=f"ROC (7:3, seed {seed})")
    if prev is not None:
        a2.axhline(prev, color="k", ls="--", lw=1, label=f"tỉ lệ vỡ nợ = {prev:.3f}")
    a2.set(xlabel="Recall", ylabel="Precision", title=f"Precision-Recall (7:3, seed {seed})", ylim=(0, 1.02))
    a1.legend(loc="lower right")
    a2.legend(loc="upper right")
    return save_fig(fig, path)


# ---------------------------------------------------------------- calibration
def calibration_bins(y_true, prob, n_bins=10) -> pd.DataFrame:
    """Bảng reliability theo bin phân vị (quantile, xấp xỉ cùng số mẫu; bin trùng biên được gộp).

    Cột: n, mean_pred (xác suất dự đoán trung bình), frac_pos (tỉ lệ vỡ nợ thực tế). Bin rỗng không xuất hiện.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(prob, dtype=float)
    if p.min() < 0 or p.max() > 1:
        raise ValueError("calibration cần xác suất trong [0, 1] (decision_function phải qua Platt, calibrate=True)")
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))  # biên trùng (nhiều điểm bằng nhau) bị gộp
    b = np.searchsorted(edges[1:-1], p, side="left")  # bin dạng (a, b], bin đầu gồm cả cận dưới
    g = pd.DataFrame({"y": y, "p": p, "bin": b}).groupby("bin")
    return pd.DataFrame({"n": g.size(), "mean_pred": g["p"].mean(), "frac_pos": g["y"].mean()}).reset_index(drop=True)


def expected_calibration_error(y_true, prob, n_bins=10) -> float:
    """ECE = sum_b (n_b / N) * |frac_pos_b - mean_pred_b| trên bin phân vị của `calibration_bins`."""
    t = calibration_bins(y_true, prob, n_bins)
    return float((t["n"] * (t["frac_pos"] - t["mean_pred"]).abs()).sum() / t["n"].sum())


def calibration_table(runs, n_bins=10) -> pd.DataFrame:
    """Brier và ECE (mean, std ddof=1 trên seed) theo mô hình, cùng Brier của mô hình hằng p(1-p) (p = tỉ lệ vỡ nợ
    validation) và Brier skill score = 1 - Brier / Brier_hằng. Chỉ nhận mô hình có xác suất."""
    rows = {}
    for name, d in runs.items():
        if not all(r.is_proba for r in d.values()):
            raise ValueError(f"{name}: score không phải xác suất; cần calibrate=True (Platt)")
        br = np.array([brier_score_loss(r.y_va, r.score) for r in d.values()])
        ece = np.array([expected_calibration_error(r.y_va, r.score, n_bins) for r in d.values()])
        base = np.array([r.y_va.mean() * (1 - r.y_va.mean()) for r in d.values()])
        rows[name] = {"brier_mean": br.mean(), "brier_std": br.std(ddof=1) if len(br) > 1 else np.nan,
                      "baseline_brier": base.mean(), "skill": float(np.mean(1 - br / base)),
                      "ece_mean": ece.mean(), "ece_std": ece.std(ddof=1) if len(ece) > 1 else np.nan}
    return pd.DataFrame(rows).T


def plot_calibration(runs, seed=0, n_bins=10, path=FIG_DIR / "k1b_calibration.png"):
    """Hàng trên: reliability diagram (bin phân vị, đường chéo = hiệu chỉnh hoàn hảo); hàng dưới: histogram xác suất
    dự đoán (trục y log để thấy cả đuôi). Mỗi cột một mô hình, 1 seed."""
    names = list(runs)
    fig, axes = plt.subplots(2, len(names), figsize=(4.2 * len(names), 7), squeeze=False)
    for k, name in enumerate(names):
        r = runs[name][seed]
        t = calibration_bins(r.y_va, r.score, n_bins)
        c = _PALETTE[k % len(_PALETTE)]
        top, bot = axes[0, k], axes[1, k]
        top.plot([0, 1], [0, 1], "k--", lw=1, label="hiệu chỉnh hoàn hảo")
        top.plot(t["mean_pred"], t["frac_pos"], "o-", color=c, label=name)
        top.set(xlim=(0, 1), ylim=(0, 1), xlabel="xác suất dự đoán (TB theo bin)", ylabel="tỉ lệ vỡ nợ thực tế",
                title=f"{name}: Brier {brier_score_loss(r.y_va, r.score):.3f}, "
                      f"ECE {expected_calibration_error(r.y_va, r.score, n_bins):.3f}")
        top.legend(loc="upper left", fontsize=8)
        bot.hist(r.score, bins=np.linspace(0, 1, 21), color=c)
        bot.set(xlim=(0, 1), yscale="log", xlabel="xác suất dự đoán", ylabel="số mẫu (log)")
    return save_fig(fig, path)


# ---------------------------------------------------------------- phân tích false negative
def _val_frame(run: Run, df: pd.DataFrame, which="oof") -> pd.DataFrame:
    """Thuộc tính thô (đã làm sạch, trước transform) của các dòng validation + nhãn thật + nhãn dự đoán."""
    out = df.loc[run.y_va.index].copy()
    out["_y"] = run.y_va.to_numpy()
    out["_pred"] = run.pred(which)
    return out


def fn_mask(run: Run, which="oof") -> pd.Series:
    """Series bool (index = nhãn index validation): vỡ nợ thật mà dự đoán 0 (false negative)."""
    return pd.Series((run.y_va.to_numpy() == 1) & (run.pred(which) == 0), index=run.y_va.index)


def fn_profile(run: Run, df: pd.DataFrame, which="oof", features=FN_FEATURES) -> pd.DataFrame:
    """So FN với TP TRONG nhóm vỡ nợ thật (validation, `df` là dữ liệu đã clean + dẫn xuất, chưa transform).

    Dòng: các `features` số, `PAY_1<=0` (tỉ lệ không trễ hạn tháng gần nhất) và tỉ lệ từng nhóm SEX/EDUCATION/MARRIAGE
    (`SEX=Nam`, ...; với dòng tỉ lệ, giá trị là tỉ lệ trong nhóm). Cột: mean_FN, mean_TP, median_FN, median_TP,
    std_diff = (mean_FN - mean_TP) / độ lệch chuẩn gộp, p_mwu (Mann-Whitney hai phía). `attrs["n_FN"]`, `["n_TP"]`.
    """
    v = _val_frame(run, df, which)
    v = v[v["_y"] == 1]
    cols = {f: v[f].astype(float) for f in features}
    cols["PAY_1<=0"] = (v["PAY_1"] <= 0).astype(float)
    for col, names in (("SEX", SEX_NAMES), ("EDUCATION", EDU_NAMES), ("MARRIAGE", MAR_NAMES)):
        for code, label in names.items():
            cols[f"{col}={label}"] = (v[col] == code).astype(float)
    fnm, tpm = (v["_pred"] == 0).to_numpy(), (v["_pred"] == 1).to_numpy()
    rows = {}
    for k, s in cols.items():
        a, b = s[fnm], s[tpm]
        sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2)) \
            if len(a) > 1 and len(b) > 1 else np.nan
        try:
            p = mannwhitneyu(a, b, alternative="two-sided").pvalue if len(a) and len(b) else np.nan
        except ValueError:  # mọi giá trị bằng nhau
            p = np.nan
        rows[k] = {"mean_FN": a.mean(), "mean_TP": b.mean(), "median_FN": a.median(), "median_TP": b.median(),
                   "std_diff": (a.mean() - b.mean()) / sd if sd and sd > 0 else np.nan, "p_mwu": p}
    out = pd.DataFrame(rows).T
    out.attrs.update(n_FN=int(fnm.sum()), n_TP=int(tpm.sum()))
    return out


def fn_rate_by(run: Run, df: pd.DataFrame, col: str, bins=None, which="oof") -> pd.DataFrame:
    """Tỉ lệ FN trong nhóm vỡ nợ thật theo giá trị của `col` (hoặc theo `pd.cut(col, bins)`): n_defaulters, n_FN, fn_rate."""
    v = _val_frame(run, df, which)
    v = v[v["_y"] == 1]
    key = pd.cut(v[col], bins) if bins is not None else v[col]
    g = v.assign(_fn=(v["_pred"] == 0).astype(int)).groupby(key, observed=True)["_fn"]
    return pd.DataFrame({"n_defaulters": g.size(), "n_FN": g.sum(), "fn_rate": g.mean()})


def fn_overlap(runs_seed: dict, which="oof") -> pd.DataFrame:
    """Ma trận số FN chung giữa các mô hình trên cùng split: `runs_seed` = {tên: Run} (cùng seed). Đường chéo = số FN
    của mô hình; ô (a, b) = số vỡ nợ mà CẢ a và b bỏ sót. Cột cuối `moi_mo_hinh` = số bị mọi mô hình bỏ sót."""
    masks = {n: fn_mask(r, which) for n, r in runs_seed.items()}
    names = list(masks)
    mat = pd.DataFrame([[int((masks[a] & masks[b]).sum()) for b in names] for a in names], index=names, columns=names)
    allm = np.logical_and.reduce([m.to_numpy() for m in masks.values()])
    mat["moi_mo_hinh"] = int(allm.sum())
    return mat


def plot_fn_by_pay1(runs, df, seed=0, path=FIG_DIR / "k1b_fn_by_pay1.png"):
    """Tỉ lệ FN trong nhóm vỡ nợ thật theo PAY_1 (ngưỡng oof, 1 seed), mỗi mô hình một cụm cột; đây là chỗ mô hình
    bỏ sót nhiều nhất (người chưa từng trễ hạn mà vẫn vỡ nợ)."""
    tabs = {n: fn_rate_by(d[seed], df, "PAY_1") for n, d in runs.items()}
    levels = sorted(set().union(*[t.index for t in tabs.values()]))
    w = 0.8 / len(tabs)
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, (n, t) in enumerate(tabs.items()):
        t = t.reindex(levels)
        ax.bar(np.arange(len(levels)) + k * w, t["fn_rate"], width=w, color=_PALETTE[k % len(_PALETTE)], label=n)
    n_def = pd.concat([t["n_defaulters"] for t in tabs.values()], axis=1).iloc[:, 0].reindex(levels)  # cùng split -> n như nhau
    ax.set_xticks(np.arange(len(levels)) + 0.4 - w / 2, [f"{x}\n(n={int(n_def[x])})" for x in levels])
    ax.set(xlabel="PAY_1 (n = số khách vỡ nợ thật trong nhóm)", ylabel="tỉ lệ bỏ sót (FN / vỡ nợ thật)", ylim=(0, 1.02),
           title=f"Tỉ lệ false negative theo PAY_1 (ngưỡng oof, seed {seed})")
    ax.legend()
    return save_fig(fig, path)
