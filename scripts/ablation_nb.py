"""So sánh Naive Bayes trước và sau #59. Ghi results/ablation_nb_7-3.csv.

Chạy từ thư mục gốc: python -m scripts.ablation_nb

- "gauss": GaussianNB trên 52 cột đã mã hóa (cột 0/1 và số tháng trễ cũng coi là Gauss), như trước #59
- "mixed": `MixedNB`, cột rời rạc giữ mã gốc và dùng phân phối rời rạc
- "mixed_khong_dan_xuat": `MixedNB` nhưng bỏ 4 đặc trưng dẫn xuất
Cùng phép chia 7:3 × 5 seed. Mỗi lượt dò siêu tham số bằng 5-fold CV trên train (lưới ở configs/experiment.yaml), nên
validation không tham gia chọn tham số. Ngưỡng F1 chọn out-of-fold trên train.
"""
import tempfile
from pathlib import Path

import pandas as pd
from sklearn.naive_bayes import GaussianNB

from src.config import RESULTS_DIR, load_config
from src.data import load_raw
from src.models import build_naive_bayes, prefix_grid, run_classification
from src.preprocess import add_derived_features, clean, make_splits


def main():
    cfg = load_config()
    df = add_derived_features(clean(load_raw()))
    splits = make_splits(df["default"], cfg["seeds"], {"7:3": 0.3})
    grid = prefix_grid(cfg["grids"]["naive_bayes"])
    gauss_grid = {k: v for k, v in grid.items() if k == "model__var_smoothing"}
    runs = {"gauss": (GaussianNB, gauss_grid, cfg), "mixed": (build_naive_bayes, grid, cfg),
            "mixed_khong_dan_xuat": (build_naive_bayes, grid, {**cfg, "use_derived": False})}
    rows = []
    with tempfile.TemporaryDirectory() as tmp:  # run_classification luôn ghi file; không đụng results_naive_bayes.csv
        for name, (make, g, c) in runs.items():
            out = run_classification(name, make, g, c, df, splits, data_forms=("full",), thr_source="oof",
                                     path=Path(tmp) / "x.csv", verbose=False)
            for _, r in out.iterrows():
                rows.append({"nb": name, "seed": r["seed"], **r["params"], "cv_pr_auc": r["cv_pr_auc"],
                             **{f"val_{m}": r["val"][m] for m in ("pr_auc", "roc_auc", "brier")},
                             "train_pr_auc": r["train"]["pr_auc"], "val_f1_oof": r["val_opt"]["f1"]})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "ablation_nb_7-3.csv", index=False)
    print(out.to_string())
    metrics = ["val_pr_auc", "val_roc_auc", "val_brier", "val_f1_oof"]
    print(out.groupby("nb")[metrics].agg(["mean", "std"]).round(4).to_string())
    wide = out.set_index(["nb", "seed"])[metrics]
    d = wide.loc["mixed"] - wide.loc["gauss"]
    print("\nmixed - gauss:\n", d.agg(["mean", "std"]).round(4).to_string(), "\nsố seed tăng:", (d > 0).sum().to_dict())


if __name__ == "__main__":
    main()
