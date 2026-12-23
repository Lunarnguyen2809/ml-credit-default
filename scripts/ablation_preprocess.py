"""So sánh cách tiền xử lý (#57), bật từng thay đổi một. Ghi results/ablation_preprocess_7-3.csv.

Chạy từ thư mục gốc: python -m scripts.ablation_preprocess

- "cu": như trước #57 (StandardScaler trên mọi cột kể cả one-hot, PAY dạng số, LATE_TREND trên PAY thô), 34 chiều
- "onehot01": chỉ thôi scale cột one-hot, 34 chiều
- "moi": thêm tách PAY thành cờ trạng thái + số tháng trễ (`build_preprocessor` hiện tại), 52 chiều

Cùng phép chia 7:3 × 5 seed nên hiệu số theo seed chỉ do tiền xử lý. Siêu tham số cố định (NB var_smoothing=3,
Logistic C=1 L2, SVM C=1 gamma=scale). Cho nhanh: SVM fit trên mẫu con phân tầng 5.000 dòng của train; Logistic dùng
lbfgs thay saga (cùng nghiệm L2, nhưng saga chậm hơn hàng chục lần trên 52 chiều).
"""
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.naive_bayes import GaussianNB

from src.config import RESULTS_DIR, load_config
from src.data import DERIVED_COLS, MONEY_COLS, PAY_STATUS, PROFILE_CAT, load_raw
from src.models import build_logistic, build_svm_rbf, score_function
from src.preprocess import (ContinuousScaler, add_derived_features, build_preprocessor, clean, make_splits,
                            signed_log)

MODELS = {
    "naive_bayes": lambda: GaussianNB(var_smoothing=3.0),
    "logistic": lambda: build_logistic({"C": 1.0, "penalty": "l2", "solver": "lbfgs"}),
    "svm_rbf": lambda: build_svm_rbf({"C": 1.0, "gamma": "scale"}),
}
VARIANTS = ("cu", "onehot01", "moi")
N_SVM = 5_000


def _old_preprocessor(scaler):
    ct = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), PROFILE_CAT),
        ("log", FunctionTransformer(signed_log), MONEY_COLS),
        ("pass", "passthrough", ["AGE"] + PAY_STATUS + DERIVED_COLS),
    ])
    return Pipeline([("columns", ct), ("scaler", scaler)])


def _run(X, X_old, y, tr, va, seed, variant, name):
    if name == "svm_rbf":
        tr, _ = train_test_split(tr, train_size=N_SVM, stratify=y.loc[tr], random_state=seed)
    data = X if variant == "moi" else X_old
    prep = {"cu": lambda: _old_preprocessor(StandardScaler()), "onehot01": lambda: _old_preprocessor(ContinuousScaler()),
            "moi": build_preprocessor}[variant]()
    pipe = Pipeline(prep.steps + [("model", MODELS[name]())]).fit(data.loc[tr], y.loc[tr])
    s = score_function(pipe)[0](pipe, data.loc[va])
    return {"model": name, "tien_xu_ly": variant, "seed": seed, "n_train": len(tr), "n_val": len(va),
            "n_chieu": pipe[:-1].transform(data.loc[va[:1]]).shape[1],
            "val_pr_auc": average_precision_score(y.loc[va], s), "val_roc_auc": roc_auc_score(y.loc[va], s)}


def main():
    cfg = load_config()
    df = add_derived_features(clean(load_raw()))
    X, y = df.drop(columns="default"), df["default"]
    t = np.arange(6) - 2.5
    X_old = X.assign(LATE_TREND=X[PAY_STATUS].to_numpy(float)[:, ::-1] @ t / (t**2).sum())  # hệ số góc trên PAY thô
    splits = make_splits(y, cfg["seeds"], {"7:3": 0.3})
    out = pd.DataFrame(Parallel(n_jobs=3)(
        delayed(_run)(X, X_old, y, tr, va, seed, v, m)
        for m in MODELS for (_, seed), (tr, va) in splits.items() for v in VARIANTS))
    out.to_csv(RESULTS_DIR / "ablation_preprocess_7-3.csv", index=False)

    print(out.groupby(["model", "tien_xu_ly"])[["n_chieu", "val_pr_auc", "val_roc_auc"]].agg(["mean", "std"]).round(4).to_string())
    wide = out.pivot_table(index=["model", "seed"], columns="tien_xu_ly", values="val_pr_auc")
    for a, b in (("onehot01", "cu"), ("moi", "onehot01"), ("moi", "cu")):
        d = (wide[a] - wide[b]).groupby("model").agg(["mean", "std", lambda s: int((s > 0).sum())])
        print(f"\nPR-AUC {a} - {b}:\n{d.set_axis(['mean', 'std', 'seed_tang'], axis=1).round(5)}")


if __name__ == "__main__":
    main()
