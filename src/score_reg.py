"""Mục 2.4(c): chuyển sang hồi quy trên score của lớp "vỡ nợ" (#23).

1. Huấn luyện Logistic và SVM RBF chỉ trên train (dạng đầy đủ "full").
2. Lấy decision_function cho train và validation làm đầu ra mới (logit với Logistic,
   khoảng cách có dấu tới siêu phẳng với SVM).
3. Hồi quy score bằng Ridge và K-NN Regressor trên dữ liệu đầy đủ và 17 chiều (PCA fit trên train),
   đủ 3 tỉ lệ chia, dùng đúng phân hoạch của mục 4.4 (`make_splits`, truy cập bằng `.loc`).
4. Báo cáo R², RMSE, MAE trên validation (dự án chỉ có train/validation; plan 4.5 ghi "test").

Quy ước thiết kế (docs/plan.md 4.5):
- Score là MỤC TIÊU CỐ ĐỊNH, sinh từ bộ phân loại huấn luyện trên dữ liệu đầy đủ; chỉ ĐẦU VÀO của hồi quy đổi giữa đầy đủ và 17 chiều.
  Nhờ vậy "Ridge 17 chiều" đo lượng thông tin mất khi giảm chiều. (Nếu bộ phân loại Logistic cũng học trên 17 chiều thì
  logit là hàm tuyến tính đúng của chính 17 đặc trưng đó và Ridge luôn có R² = 1 – tầm thường.)
- Tham số Logistic lấy từ `results/results_logistic.csv` (kịch bản K1, cùng (tỉ lệ, dạng "full", seed)) để dùng đúng mô hình đã
  được dò ở #14; thiếu file/dòng thì dò lại bằng `models.tune`.
- SVM: `_build_svm_rbf` (tạm, SVC rbf) dò lưới trên mẫu con phân tầng 10.000 của train (PR-AUC, 5-fold) rồi fit lại trên
  TOÀN train. TODO(#20): đổi sang `models.build_svm_rbf` khi #20 được merge.
- Hồi quy dò `alpha` / `k` bằng 5-fold CV trên train (tối ưu R²); pipeline (scaler, PCA) nằm trong CV nên chỉ fit trên train.
  K-NN đoán lại train thì chính mẫu đó nằm trong hàng xóm nên R² train của K-NN lạc quan; so sánh bằng R² validation.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVC

from src.config import RESULTS_DIR
from src.data import TARGET
from src.metrics import log_result, regression_metrics
from src.models import MODEL_STEP, build_logistic, build_pipeline, prefix_grid, tune

SCORE_SOURCES = ("logistic", "svm_rbf")
REGRESSORS = ("ridge", "knn")
DATA_FORMS = ("full", "pca11")
RESULTS_PATH = RESULTS_DIR / "results_score_reg.csv"
LOGISTIC_CSV = RESULTS_DIR / "results_logistic.csv"


def _build_svm_rbf(params=None):
    """SVM RBF tạm thời (SVC rbf). TODO(#20): thay bằng `models.build_svm_rbf` khi #20 được merge."""
    kw = {"kernel": "rbf", "C": 1.0, "gamma": "scale", "cache_size": 1000, "random_state": 0}
    kw.update(params or {})
    return SVC(**kw)


def make_score_target(classifier, X_train, X_val, y_train=None):
    """Score (decision_function) của `classifier` trên train và validation.

    Có `y_train`: clone `classifier` rồi fit CHỈ trên (X_train, y_train); validation chỉ được chấm điểm, không bao giờ
    đưa vào fit. Không có `y_train`: `classifier` đã được fit trên train từ trước (vd GridSearchCV.best_estimator_).
    Trả về (s_train, s_val, mô hình đã fit); score là mảng 1 chiều, logit với Logistic, khoảng cách có dấu với SVM.
    """
    model = clone(classifier).fit(X_train, y_train) if y_train is not None else classifier
    return (np.asarray(model.decision_function(X_train), dtype=float),
            np.asarray(model.decision_function(X_val), dtype=float), model)


def _regressor_grid(cfg):
    sr = cfg["score_regression"]
    return {
        "ridge": (lambda: Ridge(), {f"{MODEL_STEP}__alpha": list(sr["ridge_alpha"])}),
        "knn": (lambda: KNeighborsRegressor(), {f"{MODEL_STEP}__n_neighbors": list(sr["knn_k"])}),
    }


def fit_regressors(X_train, s_train, X_val, s_val, cfg, data_form="full", seed=0, n_jobs=1, pipeline_factory=None):
    """Ridge và K-NN Regressor học score từ X (đầy đủ "full" hoặc PCA 17 chiều "pca11"); trả về list dict, mỗi regressor một dòng.

    Mỗi dòng: regressor, data_form, params ({"alpha": ..} | {"n_neighbors": ..}), train/val = R²/RMSE/MAE, cv_r2, train_time_s.
    Dò `alpha` (cfg['score_regression']['ridge_alpha']) / `k` (['knn_k']) bằng KFold(cv_folds, shuffle, seed) tối ưu R² trên train.
    `pipeline_factory(estimator, data_form, cfg, seed)` mặc định `models.build_pipeline` (preprocessor [+ PCA] + "model");
    test dùng factory đơn giản hơn.
    """
    factory = pipeline_factory or build_pipeline
    cv = KFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=seed)
    rows = []
    for name, (make, grid) in _regressor_grid(cfg).items():
        t0 = time.perf_counter()
        search = GridSearchCV(factory(make(), data_form, cfg, seed), grid, scoring="r2", cv=cv, refit=True, n_jobs=n_jobs)
        search.fit(X_train, s_train)
        elapsed = time.perf_counter() - t0
        best = search.best_estimator_
        rows.append({
            "regressor": name, "data_form": data_form,
            "params": {k.split("__", 1)[-1]: v for k, v in search.best_params_.items()},
            "train": regression_metrics(s_train, best.predict(X_train)),
            "val": regression_metrics(s_val, best.predict(X_val)),
            "cv_r2": float(search.best_score_), "train_time_s": round(elapsed, 2),
        })
    return rows


def _logistic_params(csv_path, ratio, seed, cfg, X_tr, y_tr):
    """Tham số Logistic tốt nhất cho (tỉ lệ, "full", seed): đọc từ results_logistic.csv (K1, B0); thiếu thì dò lại."""
    csv_path = Path(csv_path)
    if csv_path.exists():
        r = pd.read_csv(csv_path, encoding="utf-8")
        m = r[(r["model"] == "logistic") & (r["ratio"] == ratio) & (r["data_form"] == "full") & (r["seed"] == seed)
              & (r["scenario"] == "K1") & (r["balancing"] == "B0_none") & (r["derived"].astype(str) == str(cfg["use_derived"]))]
        if len(m):
            return json.loads(m.iloc[-1]["params"]), "csv"
    pipe = build_pipeline(build_logistic(), "full", cfg, seed)
    search = tune(pipe, prefix_grid(cfg["grids"]["logistic"]), X_tr, y_tr, cfg, seed=seed, n_jobs=1)
    return {k.split("__", 1)[-1]: v for k, v in search.best_params_.items()}, "retune"


def _fit_score_model(source, cfg, ratio, seed, X_tr, y_tr, logistic_csv):
    """Fit bộ phân loại tạo score trên TRAIN (dữ liệu đầy đủ). Trả về (pipeline đã fit, params, thông tin nguồn tham số, thời gian)."""
    t0 = time.perf_counter()
    if source == "logistic":
        params, how = _logistic_params(logistic_csv, ratio, seed, cfg, X_tr, y_tr)
        pipe = build_pipeline(build_logistic(params), "full", cfg, seed).fit(X_tr, y_tr)
    elif source == "svm_rbf":
        grid = cfg["grids"]["svm_rbf"]
        n_sub = int(grid["grid_subsample"])
        X_s, y_s = X_tr, y_tr
        if n_sub < len(X_tr):
            X_s, _, y_s, _ = train_test_split(X_tr, y_tr, train_size=n_sub, stratify=y_tr, random_state=seed)
        pipe = build_pipeline(_build_svm_rbf(), "full", cfg, seed)
        search = tune(pipe, prefix_grid(grid), X_s, y_s, cfg, seed=seed, n_jobs=1)
        params, how = {k.split("__", 1)[-1]: v for k, v in search.best_params_.items()}, f"subsample{len(X_s)}"
        pipe = clone(pipe).set_params(**search.best_params_).fit(X_tr, y_tr)
    else:
        raise ValueError(f"score_source không hợp lệ: {source!r}")
    return pipe, params, how, time.perf_counter() - t0


def _run_one(ratio, seed, cfg, X_tr, y_tr, X_va, y_va, sources, forms, logistic_csv, n_jobs_inner):
    rows = []
    for source in sources:
        pipe, sparams, how, t_score = _fit_score_model(source, cfg, ratio, seed, X_tr, y_tr, logistic_csv)
        s_tr, s_va, _ = make_score_target(pipe, X_tr, X_va)
        for form in forms:
            for r in fit_regressors(X_tr, s_tr, X_va, s_va, cfg, data_form=form, seed=seed, n_jobs=n_jobs_inner):
                rows.append({
                    "score_source": source, "regressor": r["regressor"], "data_form": form, "ratio": ratio,
                    "derived": cfg["use_derived"], "seed": seed, "scenario": "K5", "params": r["params"],
                    "score_params": sparams, "score_params_from": how, "score_model_time_s": round(t_score, 2),
                    "score_val_std": float(np.std(s_va)), "score_val_auc": _auc(y_va, s_va),
                    "train": r["train"], "val": r["val"], "cv_r2": r["cv_r2"], "train_time_s": r["train_time_s"],
                })
    return rows


def _auc(y, s):
    return float(roc_auc_score(y, s))


def run_score_regression(cfg, df, splits, sources=SCORE_SOURCES, data_forms=DATA_FORMS, ratios=None, seeds=None,
                         path=None, logistic_csv=LOGISTIC_CSV, n_jobs=-1, verbose=True):
    """Chạy K5: mọi (tỉ lệ, seed) -> score model trên train -> Ridge/K-NN × dạng dữ liệu -> 1 dòng CSV mỗi lượt.

    `df`: dữ liệu sau add_derived_features (có cột nhãn TARGET); `splits`: kết quả make_splits (nhãn index, `.loc`).
    Song song hóa theo (tỉ lệ, seed) bằng joblib (`n_jobs`); mỗi tác vụ chạy tuần tự bên trong.
    Ghi `results/results_score_reg.csv` (ghi mới qua file tạm rồi thay nguyên tử). Trả về DataFrame các dòng đã ghi.
    """
    X, y = df.drop(columns=TARGET), df[TARGET]
    ratios = list(ratios) if ratios is not None else list(dict.fromkeys(r for r, _ in splits))
    seeds = list(seeds) if seeds is not None else list(dict.fromkeys(s for _, s in splits))
    path = Path(path) if path is not None else RESULTS_PATH
    tasks = []
    for ratio in ratios:
        for seed in seeds:
            tr, va = splits[(ratio, seed)]
            tasks.append((ratio, seed, X.loc[tr], y.loc[tr], X.loc[va], y.loc[va]))
    out = Parallel(n_jobs=n_jobs, verbose=10 if verbose else 0)(
        delayed(_run_one)(ra, se, cfg, a, b, c, d, sources, data_forms, logistic_csv, 1) for ra, se, a, b, c, d in tasks)
    rows = [r for chunk in out for r in chunk]
    tmp = path.with_name(path.name + ".tmp")  # ghi file tạm cùng thư mục rồi thay nguyên tử: lượt chạy hỏng không mất CSV cũ
    if tmp.exists():
        tmp.unlink()
    try:
        for r in rows:
            log_result(r, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return pd.DataFrame(rows)
