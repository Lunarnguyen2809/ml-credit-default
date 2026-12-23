"""So sánh cách làm sạch (#56): giữ/bỏ dòng trùng × gộp/tách EDUCATION. Ghi results/ablation_clean_7-3.csv.

Chạy từ thư mục gốc: python -m scripts.ablation_clean

Mọi phương án dùng CÙNG phép chia 7:3 × 5 seed trên 30.000 dòng và cùng tập validation (bỏ bản trùng dư khỏi
validation; ở phương án giữ trùng, vài dòng validation vẫn có bản trùng trong train) nên hiệu số theo seed chỉ do cách làm sạch. Siêu tham số cố định (NB var_smoothing=3, Logistic
C=1 L2, thuộc vùng tối ưu của K1) để không lẫn nhiễu do dò lưới.
"""
import pandas as pd
from sklearn.naive_bayes import GaussianNB

from src.config import RESULTS_DIR, load_config
from src.data import load_raw
from src.metrics import classification_metrics
from src.models import build_logistic, build_pipeline
from src.preprocess import EDU_UNKNOWN, add_derived_features, clean, make_splits

MODELS = {
    "naive_bayes": lambda: GaussianNB(var_smoothing=3.0),
    "logistic": lambda: build_logistic({"C": 1.0, "penalty": "l2"}),
}


def main():
    cfg = load_config()
    split_edu = add_derived_features(clean(load_raw(), drop_duplicates=False))
    merged_edu = split_edu.assign(EDUCATION=split_edu["EDUCATION"].replace(EDU_UNKNOWN, 4))
    extra = merged_edu.index[merged_edu.duplicated(keep="first")]  # 35 bản trùng dư
    y = split_edu["default"]
    rows = []
    for (_, seed), (tr, va) in make_splits(y, cfg["seeds"], {"7:3": 0.3}).items():
        va = pd.Index(va).difference(extra)
        for keep in (False, True):
            tr_k = pd.Index(tr) if keep else pd.Index(tr).difference(extra)
            for edu, df in (("gop", merged_edu), ("tach", split_edu)):
                X = df.drop(columns="default")
                for name, make in MODELS.items():
                    pipe = build_pipeline(make(), "full", cfg, seed).fit(X.loc[tr_k], y.loc[tr_k])
                    m = classification_metrics(y.loc[va], pipe.predict_proba(X.loc[va])[:, 1])
                    rows.append({"model": name, "giu_trung": keep, "education": edu, "seed": seed,
                                 "n_train": len(tr_k), "n_val": len(va),
                                 "val_pr_auc": m["pr_auc"], "val_roc_auc": m["roc_auc"], "val_brier": m["brier"]})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "ablation_clean_7-3.csv", index=False)

    print(out.groupby(["model", "giu_trung", "education"])[["val_pr_auc", "val_roc_auc", "val_brier"]]
          .agg(["mean", "std"]).round(4).to_string())
    wide = out.pivot_table(index=["model", "seed"], columns=["giu_trung", "education"], values="val_pr_auc")
    base = wide[(False, "gop")]
    for key in ((True, "gop"), (False, "tach"), (True, "tach")):
        d = (wide[key] - base).groupby("model").agg(["mean", "std", lambda s: int((s > 0).sum())])
        print(f"\nPR-AUC {key} - bản cũ (bỏ trùng, gộp):\n{d.set_axis(['mean', 'std', 'seed_tang'], axis=1).round(5)}")


if __name__ == "__main__":
    main()
