"""Kiểm tra SMOTENC trước và sau khi sửa (#58). Ghi results/ablation_smotenc_7-3.csv.

Chạy từ thư mục gốc: python -m scripts.ablation_smotenc

- "B0": không tăng cường; "B2_cu": SMOTENC trên dữ liệu thô, chỉ hồ sơ là category; "B2_moi": `make_smotenc` hiện tại
Với mỗi B2 còn đếm tỉ lệ mẫu tổng hợp vô lý: N_LATE không khớp PAY, UTIL_RATIO lệch hơn 1%. (Ở bản cũ
imblearn cắt PAY nội suy về số nguyên nên không thấy PAY lẻ.)
Cùng tiền xử lý (#57), cùng phép chia 7:3 × 5 seed. Siêu tham số cố định (NB var_smoothing=3; Logistic C=1 L2, lbfgs
thay saga cho nhanh, cùng nghiệm).
"""
import pandas as pd
from imblearn.over_sampling import SMOTENC
from joblib import Parallel, delayed
from sklearn.naive_bayes import GaussianNB

from src.balancing import make_smotenc
from src.config import RESULTS_DIR, load_config
from src.data import DERIVED_COLS, PROFILE_CAT, load_raw
from src.metrics import classification_metrics
from src.models import build_logistic, build_pipeline
from src.preprocess import add_derived_features, clean, make_splits

MODELS = {
    "naive_bayes": lambda: GaussianNB(var_smoothing=3.0),
    "logistic": lambda: build_logistic({"C": 1.0, "penalty": "l2", "solver": "lbfgs"}),
}
SAMPLERS = {
    "B0": None,
    "B2_cu": lambda seed: SMOTENC(categorical_features=PROFILE_CAT, sampling_strategy=1.0, random_state=seed),
    "B2_moi": make_smotenc,
}


def invalid_rates(syn):
    """Tỉ lệ mẫu tổng hợp vô lý (so đặc trưng dẫn xuất trong mẫu với giá trị tính lại từ cột gốc của chính nó)."""
    ref = add_derived_features(syn.drop(columns=DERIVED_COLS))
    util = (syn["UTIL_RATIO"] - ref["UTIL_RATIO"]).abs() > 0.01 * ref["UTIL_RATIO"].abs() + 1e-9
    return {"sai_N_LATE": (syn["N_LATE"].round(6) != ref["N_LATE"]).mean(), "sai_UTIL": util.mean()}


def _run(X, y, tr, va, seed, variant, cfg):
    X_tr, y_tr, bad = X.loc[tr], y.loc[tr], {}
    if SAMPLERS[variant] is not None:  # lấy mẫu một lần, dùng chung cho cả hai mô hình
        n = len(X_tr)
        X_tr, y_tr = SAMPLERS[variant](seed).fit_resample(X_tr, y_tr)
        bad = invalid_rates(X_tr.iloc[n:])
    rows = []
    for name, make in MODELS.items():
        pipe = build_pipeline(make(), "full", cfg, seed).fit(X_tr, y_tr)
        m = classification_metrics(y.loc[va], pipe.predict_proba(X.loc[va])[:, 1])
        rows.append({"model": name, "balancing": variant, "seed": seed, "n_train": len(X_tr),
                     "val_pr_auc": m["pr_auc"], "val_roc_auc": m["roc_auc"], "val_brier": m["brier"], **bad})
    return rows


def main():
    cfg = load_config()
    df = add_derived_features(clean(load_raw()))
    X, y = df.drop(columns="default"), df["default"]
    splits = make_splits(y, cfg["seeds"], {"7:3": 0.3})
    out = pd.DataFrame(sum(Parallel(n_jobs=3)(
        delayed(_run)(X, y, tr, va, seed, v, cfg) for (_, seed), (tr, va) in splits.items() for v in SAMPLERS), []))
    out.to_csv(RESULTS_DIR / "ablation_smotenc_7-3.csv", index=False)
    print(out.groupby(["model", "balancing"])[["val_pr_auc", "val_roc_auc", "val_brier"]].agg(["mean", "std"]).round(4).to_string())
    print(out.groupby("balancing")[["sai_N_LATE", "sai_UTIL"]].mean().round(4).to_string())
    wide = out.pivot_table(index=["model", "seed"], columns="balancing", values="val_pr_auc")
    for a, b in (("B2_moi", "B2_cu"), ("B2_moi", "B0")):
        d = (wide[a] - wide[b]).groupby("model").agg(["mean", "std", lambda s: int((s > 0).sum())])
        print(f"\nPR-AUC {a} - {b}:\n{d.set_axis(['mean', 'std', 'seed_tang'], axis=1).round(5)}")


if __name__ == "__main__":
    main()
