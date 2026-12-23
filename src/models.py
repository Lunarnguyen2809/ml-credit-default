"""Ba mô hình phân loại (mục 4.4). Mỗi thành viên sở hữu một mô hình.

Dò siêu tham số: 5-fold CV có phân tầng trên train, tối ưu PR-AUC (configs/experiment.yaml).

Mô hình: `build_naive_bayes` (#13), `build_logistic` (#14); `build_svm_rbf` (#20).
Phần dùng chung cho #13/#14/#20: `prefix_grid`, `tune`, `choose_threshold`, `score_function`,
`build_pipeline`, `run_classification` (chạy 1 kịch bản, mặc định K1, cho 1 mô hình trên mọi tỉ lệ × dạng dữ liệu × seed;
móc mở rộng: sampler, sampler_stage, pipeline_factory, drop_cols, tune_subsample, scenario, thr_source).
Quy ước lưới: khóa có tiền tố tên bước, "model__<tham số>" (ví dụ "model__var_smoothing"); lưới trong
config dùng khóa trần nên đi qua `prefix_grid` trước khi truyền vào `tune`/`run_classification`.
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from imblearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.svm import SVC

from src.config import RESULTS_DIR
from src.data import TARGET
from src.metrics import classification_metrics, log_result
from src.preprocess import DISCRETE_LEVELS, build_nb_preprocessor, build_preprocessor

MODEL_STEP = "model"  # tên bước cuối của Pipeline; khóa lưới có dạng "model__<tham số>"


class MixedNB(ClassifierMixin, BaseEstimator):
    """Naive Bayes hỗn hợp (#59): phân phối Gauss cho cột liên tục, phân phối rời rạc cho cột rời rạc.

    log P(c | x) ∝ log P(c) + Σ_liên tục log N(x_j; μ_cj, σ²_cj) + Σ_rời rạc log P(x_j = v | c). Cộng joint log-likelihood
    của GaussianNB và CategoricalNB, tiên nghiệm P(c) chỉ tính MỘT lần (lấy từ GaussianNB nếu có cột liên tục).

    - Cột rời rạc: cột có tên nằm trong `levels` ({tên cột: các mức}, mặc định `DISCRETE_LEVELS`), giữ mã gốc. Mức lạ lúc dự
      đoán (không có trong `levels`) bị bỏ qua: không đóng góp vào log-likelihood; lúc fit thì báo ValueError.
    - X là ndarray (vd sau PCA) hoặc không có cột nào trong `levels`: trùng GaussianNB, `alpha` khi đó không có tác dụng.
    - `var_smoothing`: như GaussianNB, chỉ cho cột liên tục. `alpha`: làm trơn Laplace, chỉ cho cột rời rạc.
    """

    def __init__(self, var_smoothing=1e-9, alpha=1.0, levels=None):
        self.var_smoothing = var_smoothing
        self.alpha = alpha
        self.levels = levels

    def _split(self, X):
        """(ma trận liên tục, ma trận mã 0..K-1 của cột rời rạc; -1 = mức lạ)."""
        if not self.discrete_:
            return X, None
        codes = np.column_stack([pd.Index(self._levels()[c]).get_indexer(X[c]) for c in self.discrete_])
        return X[self.continuous_], codes

    def _levels(self):
        return DISCRETE_LEVELS if self.levels is None else self.levels

    def fit(self, X, y, sample_weight=None):
        names = list(X.columns) if isinstance(X, pd.DataFrame) else []
        self.discrete_ = [c for c in names if c in self._levels()]
        self.continuous_ = [c for c in names if c not in self._levels()]
        cont, codes = self._split(X)
        self.gauss_ = self.cat_ = None
        if cont.shape[1]:
            self.gauss_ = GaussianNB(var_smoothing=self.var_smoothing).fit(cont, y, sample_weight=sample_weight)
        if codes is not None:
            if (codes < 0).any():
                bad = [c for c, k in zip(self.discrete_, codes.T) if (k < 0).any()]
                raise ValueError(f"cột {bad} có mức không khai báo trong `levels`")
            self.cat_ = CategoricalNB(alpha=self.alpha, min_categories=[len(self._levels()[c]) for c in self.discrete_])
            self.cat_.fit(codes, y, sample_weight=sample_weight)
        self.classes_ = (self.gauss_ or self.cat_).classes_
        self.n_features_in_ = X.shape[1]
        return self

    def predict_joint_log_proba(self, X):
        cont, codes = self._split(X)
        out = self.gauss_.predict_joint_log_proba(cont) if self.gauss_ is not None else \
            np.tile(self.cat_.class_log_prior_, (len(X), 1))
        if codes is not None:
            for log_p, k in zip(self.cat_.feature_log_prob_, codes.T):  # log_p: (số lớp, số mức); k = -1 là mức lạ
                out = out + np.where(k[:, None] >= 0, log_p[:, np.maximum(k, 0)].T, 0.0)
        return out

    def predict_proba(self, X):
        jll = self.predict_joint_log_proba(X)
        return np.exp(jll - logsumexp(jll, axis=1, keepdims=True))

    def predict(self, X):
        return self.classes_[self.predict_joint_log_proba(X).argmax(axis=1)]


def _uses_mixed_nb(estimator):
    """MixedNB, kể cả khi được bọc (vd CalibratedClassifierCV(estimator=MixedNB()))."""
    return isinstance(estimator, MixedNB) or isinstance(getattr(estimator, "estimator", None), MixedNB)


def build_naive_bayes(params=None):
    """Naive Bayes (#13, Nhóm 1, mô hình sinh), từ #59 là `MixedNB`; `params` (vd {"var_smoothing": 1e-5, "alpha": 1}).

    `build_pipeline` tự dùng `build_nb_preprocessor` cho dạng "full" (cột rời rạc giữ mã gốc); dạng PCA mọi thành phần đều
    liên tục nên mô hình là GaussianNB thuần.

    var_smoothing: phần của phương sai lớn nhất trong các cột liên tục được cộng vào phương sai của
    từng (lớp, đặc trưng) để ổn định số học. Giá trị nhỏ chỉ là hiệu chỉnh số; giá trị lớn (cỡ 1–3 với dữ liệu
    đã scale) làm phương sai hai lớp gần nhau và xác suất bớt cực đoan, nên là thứ gần nhất NB có với
    regularization (gián tiếp, không phạt tham số). Lưới ở config (đến 10) đã mở rộng vì tối ưu nằm quanh 1–3.
    """
    return MixedNB(**(params or {}))


class _LogisticPenalty(LogisticRegression):
    """LogisticRegression nhận `penalty` ("l1"/"l2") như lưới trong config, bỏ riêng cảnh báo deprecated về `penalty`.

    sklearn >= 1.8 đánh dấu `penalty` là deprecated (thay bằng l1_ratio). Chỉ lọc đúng hai cảnh báo nói về `penalty`;
    `ConvergenceWarning` và mọi cảnh báo khác vẫn hiện nguyên.

    Lưu ý: bộ lọc "Inconsistent values: penalty=" cũng sẽ che một xung đột `l1_ratio` tường minh (lưới không bao giờ
    đặt `l1_ratio`, nên không ảnh hưởng ở đây). `warnings.catch_warnings` không an toàn luồng (thread-safe); ổn với
    backend tiến trình loky của joblib/GridSearchCV, không dùng với backend luồng.
    """

    def fit(self, X, y, sample_weight=None):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*penalty.*deprecated.*")
            warnings.filterwarnings("ignore", message="Inconsistent values: penalty=.*")
            return super().fit(X, y, sample_weight=sample_weight)


def build_logistic(params=None, class_weight=None):
    """Logistic Regression (#14, Nhóm 2, phân biệt tuyến tính); `params` (vd {"C": 1, "penalty": "l1"}) ghi đè mặc định.

    Mặc định: penalty="l2", C=1.0, solver="saga" (hỗ trợ cả L1 và L2, không phạt hệ số chặn),
    max_iter=5000 (đủ để hội tụ trên dữ liệu đã scale; nếu vẫn không hội tụ sklearn phát `ConvergenceWarning`,
    ta KHÔNG tắt cảnh báo này), random_state=0 (saga xáo thứ tự mẫu). C là nghịch đảo độ mạnh phạt: C nhỏ = phạt mạnh.
    `class_weight`: None (B0, mặc định) | "balanced" (B1, issue #15) | dict; truyền thẳng vào LogisticRegression.
    Có predict_proba nên `run_classification` (score_kind="auto") dùng xác suất và ngưỡng 0.5.
    Lưu ý: tham số `penalty` bị sklearn đánh dấu deprecated từ 1.8 (bỏ ở 1.10; thay bằng l1_ratio 0/1); lưới trong
    config vẫn dùng `penalty` nên cần sklearn < 1.10. Trả về `_LogisticPenalty` (lớp con của LogisticRegression, chỉ lọc
    cảnh báo deprecated về `penalty`).
    """
    kw = {"penalty": "l2", "C": 1.0, "solver": "saga", "max_iter": 5000, "random_state": 0}
    kw.update(params or {})
    return _LogisticPenalty(class_weight=class_weight, **kw)



def build_svm_rbf(params=None, class_weight=None):
    """SVM nhân RBF (#20, Nhóm 3, phân biệt phi tuyến); `params` (vd {"C": 1, "gamma": 0.01}) ghi đè mặc định.

    Mặc định C=1.0, gamma="scale", cache_size=1000. KHÔNG bật probability nên run_classification
    (score_kind="auto") dùng decision_function và ngưỡng 0 (SVM không hiệu chỉnh xác suất; cột Brier = nan).
    Mọi khóa trong `params` truyền thẳng vào SVC, không chỉ C/gamma. `class_weight`: None (B0) |
    "balanced" (B1) | dict. SVM RBF ~ O(n²) nên dò trên mẫu con 10.000 (grid_subsample) rồi fit cuối
    trên toàn train.
    """
    return SVC(kernel="rbf", cache_size=1000, class_weight=class_weight,
               **{"C": 1.0, "gamma": "scale", **(params or {})})



def prefix_grid(grid, step=MODEL_STEP, exclude=("grid_subsample",), keep_subsample=False):
    """Lưới trong configs/experiment.yaml (khóa trần, vd "var_smoothing") -> lưới cho Pipeline.

    Thêm tiền tố `<step>__` vào mọi khóa ("var_smoothing" -> "model__var_smoothing") để GridSearchCV
    chỉnh đúng bước mô hình bên trong Pipeline. Khóa trong `exclude` (cấu hình không phải siêu tham số,
    vd `grid_subsample` của SVM) bị bỏ. Khóa đã có "__" được giữ nguyên.
    `keep_subsample=True`: giữ `grid_subsample` (số nguyên) trong kết quả để `run_classification` tự dùng
    làm `tune_subsample` (nó tự tách khóa này ra khỏi lưới trước khi dò); `tune` thì KHÔNG nhận khóa này.
    """
    out = {(k if "__" in k else f"{step}__{k}"): list(v) for k, v in grid.items() if k not in exclude}
    if keep_subsample and grid.get("grid_subsample") is not None:
        out["grid_subsample"] = int(grid["grid_subsample"])
    return out


def tune(pipeline, grid, X_train, y_train, cfg, seed=0, n_jobs=-1):
    """GridSearchCV với StratifiedKFold(cfg['cv_folds'], shuffle, random_state=seed), scoring=cfg['cv_scoring'].

    DÙNG CHUNG cho NB (#13), Logistic (#14), SVM (#20). Quy ước:
    - `pipeline`: Pipeline có bước mô hình tên "model"; tiền xử lý/PCA nằm TRONG pipeline nên được fit lại
      trên phần train của từng fold (không rò rỉ sang fold validation).
    - `grid`: lưới đã có tiền tố bước ("model__var_smoothing"); từ lưới config dùng `prefix_grid`.
    - Trả về GridSearchCV đã fit với refit=True (`best_estimator_` fit lại trên toàn bộ train) và
      return_train_score=True (để vẽ validation curve từ `cv_results_`). `X_train`, `y_train` có thể là
      mẫu con (SVM dò lưới trên mẫu con phân tầng rồi tự fit lại mô hình cuối trên toàn train).
    """
    cv = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=seed)
    search = GridSearchCV(
        pipeline, grid, scoring=cfg["cv_scoring"], cv=cv, refit=True,
        n_jobs=n_jobs, return_train_score=True,
    )
    return search.fit(X_train, y_train)


def choose_threshold(y_val, proba, return_f1=False):
    """Chọn ngưỡng cho F1 lớp vỡ nợ (nhãn 1) cao nhất trên (y_val, proba), dùng precision_recall_curve.

    Chỉ chọn trên validation (không phải test); F1 tại ngưỡng đó vì vậy lạc quan (ngưỡng đã "nhìn" nhãn
    validation). `proba` có thể là score bất kỳ (xác suất hay decision_function). Trả về ngưỡng (float);
    nếu `return_f1=True` trả thêm F1 tương ứng. Nhãn dự đoán = score >= ngưỡng, khớp
    `classification_metrics`.
    """
    prec, rec, thr = precision_recall_curve(np.asarray(y_val), np.asarray(proba, dtype=float))
    prec, rec = prec[:-1], rec[:-1]  # điểm cuối (precision=1, recall=0) không có ngưỡng
    denom = prec + rec
    f1 = np.divide(2 * prec * rec, denom, out=np.zeros_like(denom), where=denom > 0)
    k = int(np.argmax(f1))
    return (float(thr[k]), float(f1[k])) if return_f1 else float(thr[k])


def score_function(estimator, kind="auto"):
    """(hàm (model, X) -> score lớp vỡ nợ, ngưỡng mặc định). kind: "proba" | "decision" | "auto".

    "proba": predict_proba[:, 1], ngưỡng 0.5; "decision": decision_function, ngưỡng 0 (SVM/Logistic không
    hiệu chỉnh); "auto": proba nếu estimator có predict_proba, ngược lại decision.
    """
    if kind == "auto":
        kind = "proba" if hasattr(estimator, "predict_proba") else "decision"
    if kind == "proba":
        return (lambda m, X: m.predict_proba(X)[:, 1]), 0.5
    if kind == "decision":
        return (lambda m, X: m.decision_function(X)), 0.0
    raise ValueError(f"score_kind không hợp lệ: {kind!r}")


def _make_sampler(sampler, seed):
    """None | đối tượng sampler (có fit_resample) | factory callable(seed) -> sampler MỚI cho mỗi lượt."""
    if sampler is None:
        return None
    if hasattr(sampler, "fit_resample"):
        return clone(sampler)
    return sampler(seed)


def _drop_from_preprocessor(prep, drop_cols):
    """Bỏ cột `drop_cols` khỏi danh sách cột của ColumnTransformer trong preprocessor (vd ("SEX",) cho K7)."""
    drop = set(drop_cols)
    ct = prep.named_steps["columns"]
    ct.transformers = [(n, t, [c for c in cols if c not in drop]) if isinstance(cols, list) else (n, t, cols)
                       for n, t, cols in ct.transformers]
    return prep


def _filter_sampler_cols(smp, drop_cols):
    """Bỏ tên cột trong `drop_cols` khỏi `categorical_features` của sampler (SMOTENC) khi có drop_cols.

    Sampler không có tham số `categorical_features` thì giữ nguyên. Nếu có drop_cols mà `categorical_features`
    không phải list/tuple tên cột (chỉ số nguyên, mask bool, ndarray...) thì báo ValueError: chỉ số sẽ lệch
    âm thầm sau khi bỏ cột. Trả về bản clone (không sửa đối tượng gốc, kể cả khi factory trả về object dùng chung).
    """
    if not drop_cols or not hasattr(smp, "get_params"):
        return smp
    params = smp.get_params()
    if "categorical_features" not in params:
        return smp
    cats = params["categorical_features"]
    if not (isinstance(cats, (list, tuple)) and cats and all(isinstance(c, str) for c in cats)):
        raise ValueError(
            "drop_cols không rỗng: sampler.categorical_features phải là list/tuple TÊN cột (str), "
            f"không dùng chỉ số/mask/ndarray (chỉ số sẽ lệch sau khi bỏ cột); nhận được {cats!r}")
    drop = set(drop_cols)
    smp = clone(smp)
    smp.set_params(categorical_features=[c for c in cats if c not in drop])
    return smp


def build_pipeline(estimator, data_form, cfg, seed=0, sampler=None, drop_cols=(), sampler_stage="raw"):
    """Pipeline mới cho 1 lượt chạy: [sampler] -> build_preprocessor -> [PCA] -> ("model", estimator).

    Riêng `MixedNB` ở dạng "full" (#59): preprocessor là `build_nb_preprocessor` (27 cột, cột rời rạc giữ mã gốc).
    data_form: "full" (52 chiều, 48 nếu cfg['use_derived']=False) hoặc "pca11" (tên cũ, giữ để khớp CSV và notebook;
    số thành phần thật là cfg['n_components_reduced'], từ #57 là 17: PCA(cfg['n_components_reduced'],
    random_state=seed) trong pipeline, nên chỉ fit trên train / trên phần train của từng fold).
    sampler: None | đối tượng imblearn (được clone) | factory `callable(seed) -> sampler` (mỗi lượt một
    sampler mới có seed, vd `balancing.make_smotenc`).
    Chèn làm bước ("sampler", ...); imblearn chỉ áp sampler lúc fit nên validation/test không bị đụng, và
    trong CV sampler chỉ chạy trên phần train của từng fold.
    sampler_stage: "raw" (mặc định) = TRƯỚC preprocessor, sampler thấy dữ liệu thô (DataFrame, cột có tên:
    SMOTENC dùng `categorical_features` là tên cột). "processed" = SAU preprocessor (sau bước "scaler",
    trước PCA/model), sampler thấy ma trận đã mã hóa + chuẩn hóa. KHÔNG dùng cho SMOTENC của B2: one-hot và cờ PAY sẽ bị
    nội suy thành giá trị không tồn tại (#58); `balancing.ScaledSMOTENC` tự scale bên trong và chạy ở "raw".
    Với `MixedNB` dạng "full" không có bước "scaler" riêng và cột rời rạc còn mã gốc: chỉ dùng "raw" cho sampler có nội suy.
    Ở "processed" SMOTE/RandomOverSampler dùng được ngay; SMOTENC cần người dùng tự đưa chỉ số cột (đã
    mã hóa) vào `categorical_features` (không có tên cột, và one-hot làm số cột đổi); không tự suy ra.
    drop_cols: cột bỏ khỏi bộ mã hóa (vd ("SEX",)); `run_classification` đồng thời bỏ cột khỏi X.
    Với sampler_stage="raw", nếu sampler (sau khi gọi factory/clone) có `categorical_features` là list TÊN cột
    thì các cột trong `drop_cols` được lọc khỏi list đó (tránh lỗi SMOTENC khi cột đã bị bỏ khỏi X).
    """
    if sampler_stage not in ("raw", "processed"):
        raise ValueError(f"sampler_stage không hợp lệ: {sampler_stage!r} (chọn 'raw' hoặc 'processed')")
    make_prep = build_nb_preprocessor if data_form == "full" and _uses_mixed_nb(estimator) else build_preprocessor
    prep = make_prep(use_derived=cfg["use_derived"])
    if drop_cols:
        prep = _drop_from_preprocessor(prep, drop_cols)
    steps = list(prep.steps)
    smp = _make_sampler(sampler, seed)
    if smp is not None:
        if sampler_stage == "raw":
            steps.insert(0, ("sampler", _filter_sampler_cols(smp, drop_cols)))
        else:
            steps.append(("sampler", smp))  # sau "scaler" (bước cuối của preprocessor), trước PCA/model
    if data_form == "pca11":
        steps.append(("pca", PCA(n_components=cfg["n_components_reduced"], random_state=seed)))
    elif data_form != "full":
        raise ValueError(f"data_form không hợp lệ: {data_form!r}")
    steps.append((MODEL_STEP, estimator))
    return Pipeline(steps)


def _drop_logged(path, keys: dict):
    """Xóa khỏi file kết quả các dòng khớp mọi cặp (cột, giá trị) trong `keys` (so sánh chuỗi); thiếu file thì bỏ qua."""
    if not path.exists() or path.stat().st_size == 0:
        return
    old = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    mask = np.ones(len(old), dtype=bool)
    for c, v in keys.items():
        mask &= (old[c] == str(v)).to_numpy() if c in old else False
    if mask.any():
        old[~mask].to_csv(path, index=False, encoding="utf-8")


def run_classification(model_name, make_model, grid, cfg, df, splits, data_forms=("full", "pca11"),
                       ratios=None, seeds=None, score_kind="auto", balancing="B0_none",
                       replace=True, path=None, searches=None, n_jobs=-1, verbose=True,
                       sampler=None, pipeline_factory=None, drop_cols=(), tune_subsample=None,
                       scenario="K1", thr_source="val", sampler_stage="raw"):
    """Chạy 1 kịch bản cho 1 mô hình: mọi (tỉ lệ, dạng dữ liệu, seed) -> dò lưới -> metric train/val -> log_result.

    DÙNG CHUNG cho NB, Logistic, SVM, B0/B1/B2, FAMD, fairness. Tham số:
    - `make_model`: hàm không đối số trả về estimator mới (vd `build_naive_bayes`); `grid`: lưới ĐÃ có
      tiền tố "model__" (xem `prefix_grid`).
    - `df`: dữ liệu sau add_derived_features (có cột nhãn TARGET); `splits`: kết quả make_splits/load_splits
      (index nhãn, truy cập bằng .loc). `ratios`/`seeds` mặc định lấy từ `splits`.
    - `score_kind`: xem `score_function`. "auto" -> predict_proba nếu có (NB, Logistic; ngưỡng 0.5), ngược
      lại decision_function (SVC mặc định, ngưỡng 0). Platt: bọc `CalibratedClassifierCV(build_svm_rbf(...), method="sigmoid")`
      để có predict_proba (SVC(probability=True) đã deprecated ở sklearn 1.9).
      Cột `val_opt_*` là metric trên validation tại ngưỡng F1 tối ưu `thr_f1` (xem `thr_source`).
    - `balancing`: nhãn ghi vào cột, KHÔNG tự đổi cách cân bằng. Cân bằng thật làm qua:
      B1 -> `make_model=lambda: build_logistic(class_weight="balanced")` (nằm trong `make_model`, hàm này
      không kiểm tra được nên không có ràng buộc nào cho "B1*");
      B2 -> `sampler=balancing.make_smotenc`
      (xem `build_pipeline`); B0 là mặc định (không làm gì).
      Nhãn bắt đầu bằng "B2" mà không có `sampler` lẫn `pipeline_factory` -> ValueError (tránh ghi nhãn sai).
    - `sampler`: None | sampler | factory(seed), chèn vào pipeline (chỉ fit lúc train, không đụng validation).
    - `sampler_stage`: "raw" (mặc định, trước preprocessor) | "processed" (sau scaler, trước PCA/model);
      xem `build_pipeline`. Móc để có thể chuẩn hóa trước khi sampler (SMOTE/RandomOverSampler).
    - `pipeline_factory`: callable(est, data_form, cfg, seed) -> Pipeline, thay hoàn toàn `build_pipeline`
      (cho FAMD-11, pipeline không SEX, ... mà không sửa mã dùng chung). Khi đó truyền `sampler` hoặc
      `sampler_stage` != "raw" -> ValueError (factory tự đặt sampler vào pipeline của nó). `drop_cols` vẫn bỏ
      cột khỏi X (factory KHÔNG được nhắc tới các cột đó) nhưng không được truyền vào factory.
    - `drop_cols`: cột bỏ khỏi X trước pipeline (vd ("SEX",) cho K7); với `build_pipeline` mặc định
      bộ mã hóa cũng được bỏ cột đó và `categorical_features` (list tên) của sampler được lọc theo.
    - `tune_subsample`: int; dò lưới trên mẫu con PHÂN TẦNG của train (train_test_split, random_state=seed)
      rồi fit lại pipeline MỚI với best_params_ trên TOÀN train. Nếu None mà `grid` có khóa "grid_subsample"
      (SVM, lấy từ config qua `prefix_grid(..., keep_subsample=True)`) thì dùng giá trị đó; khóa này luôn bị
      tách khỏi lưới. Cột `tune_subsample` ghi cỡ mẫu con (0 = không dùng); `cv_pr_auc` khi đó là của
      mẫu con và `searches[...]` là GridSearchCV trên mẫu con.
    - `scenario`: nhãn kịch bản ("K1", "K7", ...), là cột và NẰM TRONG khóa thay thế.
    - `thr_source`: "val" (mặc định, plan 4.4: chọn ngưỡng F1 trên CHÍNH validation dùng để báo cáo =>
      `val_opt_*` LẠC QUAN) hoặc "oof" (chọn trên dự đoán out-of-fold của train, cùng CV với dò lưới =>
      `val_opt_*` không nhìn nhãn validation). Nên dùng "oof" cho bảng so sánh cuối cùng. Ghi vào cột `thr_source`.
    - `replace=True`: xóa trước dòng cũ cùng (model, ratio, data_form, balancing, derived, seed, scenario).
    - `path`: mặc định `results/results_<model_name>.csv` (mỗi mô hình một file để tránh xung đột git);
      gộp để phân tích bằng `src.metrics.load_results`.
    - `searches`: dict (nếu truyền) được điền {(ratio, data_form, seed): GridSearchCV đã fit}.
    Mỗi lượt tạo pipeline MỚI. Trả về DataFrame các dòng đã ghi (params là dict tham số tốt nhất,
    `train_time_s` = thời gian dò lưới + refit, `cv_pr_auc` = PR-AUC CV tốt nhất).
    """
    if thr_source not in ("val", "oof"):
        raise ValueError(f"thr_source không hợp lệ: {thr_source!r}")
    if str(balancing).startswith("B2") and sampler is None and pipeline_factory is None:
        raise ValueError(f"balancing={balancing!r} (B2) cần `sampler` hoặc `pipeline_factory`; "
                         "nếu không nhãn B2 sẽ ghi sai vào CSV mà không cân bằng gì")
    if pipeline_factory is not None and (sampler is not None or sampler_stage != "raw"):
        raise ValueError("`pipeline_factory` không dùng chung với `sampler`/`sampler_stage`: "
                         "hãy đặt sampler bên trong pipeline do factory tạo")
    grid = dict(grid)
    cfg_sub = grid.pop("grid_subsample", None)
    if tune_subsample is None and cfg_sub is not None:
        tune_subsample = int(cfg_sub)
    X, y = df.drop(columns=TARGET), df[TARGET]
    if drop_cols:
        X = X.drop(columns=list(drop_cols))
    ratios = list(ratios) if ratios is not None else list(dict.fromkeys(r for r, _ in splits))
    seeds = list(seeds) if seeds is not None else list(dict.fromkeys(s for _, s in splits))
    path = Path(path) if path is not None else RESULTS_DIR / f"results_{model_name}.csv"
    rows = []
    for ratio in ratios:
        for form in data_forms:
            for seed in seeds:
                tr, va = splits[(ratio, seed)]
                X_tr, y_tr, X_va, y_va = X.loc[tr], y.loc[tr], X.loc[va], y.loc[va]
                if pipeline_factory is not None:
                    pipe = pipeline_factory(make_model(), form, cfg, seed)
                else:
                    pipe = build_pipeline(make_model(), form, cfg, seed, sampler=sampler, drop_cols=drop_cols,
                                          sampler_stage=sampler_stage)
                t0 = time.perf_counter()
                n_sub = 0
                if tune_subsample is not None and tune_subsample < len(X_tr):
                    X_s, _, y_s, _ = train_test_split(X_tr, y_tr, train_size=int(tune_subsample),
                                                      stratify=y_tr, random_state=seed)
                    search = tune(pipe, grid, X_s, y_s, cfg, seed=seed, n_jobs=n_jobs)
                    best = clone(pipe).set_params(**search.best_params_).fit(X_tr, y_tr)
                    n_sub = int(len(X_s))
                else:
                    search = tune(pipe, grid, X_tr, y_tr, cfg, seed=seed, n_jobs=n_jobs)
                    best = search.best_estimator_
                elapsed = time.perf_counter() - t0
                fn, thr0 = score_function(best, score_kind)
                s_tr, s_va = fn(best, X_tr), fn(best, X_va)
                if thr_source == "val":
                    thr_f1 = choose_threshold(y_va, s_va)
                else:
                    use_proba = score_kind == "proba" or (score_kind == "auto" and hasattr(best, "predict_proba"))
                    cv = StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=seed)
                    oof = cross_val_predict(clone(best), X_tr, y_tr, cv=cv, n_jobs=n_jobs,
                                            method="predict_proba" if use_proba else "decision_function")
                    thr_f1 = choose_threshold(y_tr, oof[:, 1] if oof.ndim == 2 else oof)
                params = {k.split("__", 1)[-1]: v for k, v in search.best_params_.items()}
                row = {
                    "model": model_name, "ratio": ratio, "data_form": form, "balancing": balancing,
                    "derived": cfg["use_derived"], "seed": seed, "scenario": scenario, "params": params,
                    "tune_subsample": n_sub, "thr_source": thr_source,
                    "train": classification_metrics(y_tr, s_tr, thr0),
                    "val": classification_metrics(y_va, s_va, thr0),
                    "thr_f1": thr_f1,
                    "val_opt": classification_metrics(y_va, s_va, thr_f1),
                    "cv_pr_auc": float(search.best_score_),
                    "train_time_s": round(elapsed, 2),
                }
                if replace:
                    _drop_logged(path, {k: row[k] for k in
                                        ("model", "ratio", "data_form", "balancing", "derived", "seed", "scenario")})
                log_result(row, path)
                if searches is not None:
                    searches[(ratio, form, seed)] = search
                rows.append(row)
                if verbose:
                    print(f"{model_name} {scenario} {ratio} {form} seed={seed} {params} "
                          f"val PR-AUC={row['val']['pr_auc']:.4f} ({elapsed:.1f}s)")
    return pd.DataFrame(rows)
