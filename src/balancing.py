"""So sánh tăng cường dữ liệu B0/B1/B2 (K2, issue #15), chỉ trên train.

- B0_none: không xử lý.
- B1_class_weight: `class_weight="balanced"` (chỉ mô hình có tham số này: Logistic, SVM; Naive Bayes thì không).
- B2_smotenc: `ScaledSMOTENC` sinh mẫu tổng hợp lớp vỡ nợ, cân bằng 1:1, đặt TRƯỚC bộ mã hóa trong `imblearn.pipeline.Pipeline`
  (`sampler_stage="raw"`). Sampler nhận và trả dữ liệu thô, nhưng bên trong tìm láng giềng trên cột tiền/AGE đã log + scale
  và giữ SEX/EDUCATION/MARRIAGE/PAY_1..6 là category, rồi tính lại đặc trưng dẫn xuất cho mẫu tổng hợp (#58). Không đặt
  SMOTENC sau one-hot + scale: khi đó one-hot và PAY bị nội suy thành giá trị không tồn tại. Sampler chỉ chạy lúc `fit`, nên
  validation không bao giờ bị lấy mẫu lại, và trong CV chỉ chạy trên phần train của từng fold.

Kết quả ghi vào `results/results_balancing.csv` (scenario "K2", cả B0 để so sánh cùng điều kiện).
"""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.config import RESULTS_DIR
from src.data import DERIVED_COLS, MONEY_COLS, PAY_STATUS, PROFILE_CAT
from src.models import run_classification
from src.preprocess import add_derived_features, signed_log

SCENARIO = "K2"
LABELS = {"B0": "B0_none", "B1": "B1_class_weight", "B2": "B2_smotenc"}
RESULTS_PATH = RESULTS_DIR / "results_balancing.csv"
CATEGORICAL = PROFILE_CAT + PAY_STATUS


def signed_expm1(z):
    """Hàm ngược của `signed_log`."""
    return np.sign(z) * np.expm1(np.abs(z))


class ScaledSMOTENC(SMOTENC):
    """SMOTENC nhận và trả dữ liệu THÔ, nhưng nội suy trên thang đã log + scale (#58).

    1. bỏ cột dẫn xuất; cột tiền qua `signed_log`; cột tiền và AGE chuẩn hóa theo chính X được truyền vào (phần train);
    2. SMOTENC với category theo tên cột (mặc định hồ sơ và PAY_1..6): mỗi mẫu tổng hợp lấy giá trị phổ biến nhất của các
       láng giềng nên không sinh ra PAY lẻ;
    3. đổi mẫu tổng hợp về thang gốc (cột vốn là số nguyên thì làm tròn), rồi tính lại đặc trưng dẫn xuất từ cột gốc.

    Dòng gốc giữ nguyên giá trị, đứng trước mẫu tổng hợp. X phải là DataFrame.
    Giới hạn: SMOTENC coi PAY là nhãn không thứ tự, nên khi tìm láng giềng, PAY = 2 cách 3 bằng cách −2.
    """

    def fit_resample(self, X, y, **params):
        raw = X.drop(columns=[c for c in DERIVED_COLS if c in X])
        cont = [c for c in raw if c not in set(self.categorical_features)]
        money = [c for c in cont if c in MONEY_COLS]
        Z = raw.astype({c: float for c in cont})
        Z[money] = signed_log(Z[money])
        scaler = StandardScaler().fit(Z[cont])
        Z[cont] = scaler.transform(Z[cont])
        Zr, yr = super().fit_resample(Z, y, **params)

        syn = Zr.iloc[len(raw):].copy()
        syn[cont] = scaler.inverse_transform(syn[cont])
        syn[money] = signed_expm1(syn[money])
        ints = [c for c in cont if pd.api.types.is_integer_dtype(raw[c])]
        syn[ints] = syn[ints].round()
        syn = syn.astype(raw.dtypes.to_dict())
        if len(raw.columns) < X.shape[1]:
            syn = add_derived_features(syn)
        return pd.concat([X, syn[X.columns]], ignore_index=True), yr


def make_smotenc(seed, categorical=tuple(CATEGORICAL)):
    """Factory(seed) -> ScaledSMOTENC mới, cân bằng 1:1 (sampling_strategy=1.0), category theo TÊN cột (thô, trước one-hot)."""
    return ScaledSMOTENC(categorical_features=list(categorical), sampling_strategy=1.0, random_state=seed)


def class_counts(y):
    """Đếm mẫu: {"n", "n0", "n1", "pos_rate"} (lớp 1 = vỡ nợ)."""
    n1 = int((y == 1).sum())
    n = int(len(y))
    return {"n": n, "n0": n - n1, "n1": n1, "pos_rate": n1 / n}


def augmentation_counts(X_train, y_train, seed, cv_folds=None):
    """Số mẫu trước/sau B2 trên train (và trên phần train của từng fold CV nếu `cv_folds`).

    Trả về list dict: {"where": "train" | "fold<k>", before n0/n1, after n0/n1}. Dùng đúng sampler và CV
    (StratifiedKFold shuffle, random_state=seed) như `run_classification`.
    """
    def one(where, X, y):
        _, y_res = make_smotenc(seed).fit_resample(X, y)
        b, a = class_counts(y), class_counts(y_res)
        return {"where": where, "n0_before": b["n0"], "n1_before": b["n1"], "n0_after": a["n0"], "n1_after": a["n1"]}

    out = [one("train", X_train, y_train)]
    if cv_folds:
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        for k, (i_tr, _) in enumerate(cv.split(X_train, y_train)):
            out.append(one(f"fold{k}", X_train.iloc[i_tr], y_train.iloc[i_tr]))
    return out


def run_balancing(model_name, build_model, grid, cfg, df, splits, variants=("B0", "B1", "B2"),
                  ratios=("7:3",), data_forms=("full", "pca11"), path=RESULTS_PATH, **kw):
    """Chạy các phương án B* cho 1 mô hình (K2), ghi `path`. `build_model(class_weight=None)` trả estimator mới.

    B1 chỉ hợp lệ nếu `build_model` nhận `class_weight` (Logistic, SVM); NB thì bỏ "B1" khỏi `variants`.
    Mọi phương án dùng `thr_source="oof"` để cột `val_opt_*` cùng cách chọn ngưỡng. Trả về DataFrame các dòng đã ghi.
    """
    outs = []
    for v in variants:
        if v not in LABELS:
            raise ValueError(f"phương án không hợp lệ: {v!r} (chọn trong {list(LABELS)})")
        make = (lambda: build_model(class_weight="balanced")) if v == "B1" else build_model
        smp = make_smotenc if v == "B2" else None
        outs.append(run_classification(model_name, make, grid, cfg, df, splits, data_forms=data_forms,
                                       ratios=list(ratios), balancing=LABELS[v], sampler=smp, scenario=SCENARIO,
                                       thr_source="oof", path=path, **kw))
    return pd.concat(outs, ignore_index=True)
