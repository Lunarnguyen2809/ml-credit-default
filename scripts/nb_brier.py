"""Vì sao Brier của MixedNB (#59) kém: bỏ dần các cột lặp thông tin. Ghi results/nb_brier_7-3.csv.

Chạy từ thư mục gốc: python -m scripts.nb_brier

7:3 × 5 seed, var_smoothing = 3 và alpha = 10 cố định (bộ được CV chọn ở cả 5 seed cho "mixed" trong ablation_nb_7-3.csv),
không dò lại cho từng biến thể. Chỉ để chẩn đoán trên validation, không dùng để chọn đặc trưng.
Cột: brier_const = Brier của bộ dự đoán hằng số (tỉ lệ vỡ nợ của train); share_hi, p_hi, y_hi = tỉ lệ khách được dự đoán
xác suất >= 0,8, xác suất dự đoán trung bình và tỉ lệ vỡ nợ thật của nhóm đó.
"""
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from src.config import RESULTS_DIR, load_config
from src.data import PAY_STATUS, load_raw
from src.models import MixedNB
from src.preprocess import add_derived_features, build_nb_preprocessor, clean, make_splits

DROPS = {
    "day_du": [],
    "bo_N_LATE": ["N_LATE"],
    "bo_PAY_2_6": PAY_STATUS[1:],
    "bo_PAY_2_6_va_N_LATE": PAY_STATUS[1:] + ["N_LATE"],
    "bo_BILL_AMT_2_6": [f"BILL_AMT{i}" for i in range(2, 7)],
}


def main():
    cfg = load_config()
    df = add_derived_features(clean(load_raw()))
    y = df["default"]
    print("tương quan Pearson giữa PAY_1..6:\n", df[PAY_STATUS].corr().round(2).to_string())
    rows = []
    for (_, seed), (train, val) in make_splits(y, cfg["seeds"], {"7:3": 0.3}).items():
        pre = build_nb_preprocessor().fit(df.loc[train])
        X_train, X_val = pre.transform(df.loc[train]), pre.transform(df.loc[val])
        for name, drop in DROPS.items():
            nb = MixedNB(var_smoothing=3.0, alpha=10).fit(X_train.drop(columns=drop), y.loc[train])
            p = nb.predict_proba(X_val.drop(columns=drop))[:, 1]
            hi = p >= 0.8
            rows.append({"bien_the": name, "seed": seed, "pr_auc": average_precision_score(y.loc[val], p),
                         "brier": brier_score_loss(y.loc[val], p),
                         "brier_const": ((y.loc[val] - y.loc[train].mean()) ** 2).mean(),
                         "share_hi": hi.mean(), "p_hi": p[hi].mean(), "y_hi": y.loc[val][hi].mean()})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "nb_brier_7-3.csv", index=False)
    print(out.drop(columns="seed").groupby("bien_the", sort=False).mean().round(4).to_string())


if __name__ == "__main__":
    main()
