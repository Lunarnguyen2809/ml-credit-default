"""Test src/balancing.py – dữ liệu giả lập, nhanh."""
import numpy as np
import pytest
from sklearn.naive_bayes import GaussianNB

from src.balancing import LABELS, augmentation_counts, class_counts, make_smotenc, run_balancing
from src.data import PROFILE_CAT, TARGET
from src.models import build_logistic, build_naive_bayes, build_pipeline, prefix_grid
from src.preprocess import make_splits
from tests.test_models import CFG, make_fake_df

df = make_fake_df()
# make_fake_df cho lớp 1 đa số; ở đây ép lớp 1 thiểu số (~20%, vẫn tương quan PAY_1) như dữ liệu thật
df[TARGET] = (df["PAY_1"].rank(pct=True) + np.random.default_rng(1).normal(0, 0.3, len(df)) > 0.95).astype(int)
assert 0.1 < df[TARGET].mean() < 0.3
X, y = df.drop(columns=TARGET), df[TARGET]


def test_make_smotenc_1_1_va_category_theo_ten():
    smp = make_smotenc(3)
    assert smp.categorical_features == PROFILE_CAT and smp.sampling_strategy == 1.0 and smp.random_state == 3
    Xr, yr = smp.fit_resample(X, y)
    c = class_counts(yr)
    assert c["n0"] == c["n1"] == class_counts(y)["n0"]  # lớp 1 nâng lên bằng lớp 0
    assert list(Xr.columns) == list(X.columns)


def test_smotenc_category_khong_bi_noi_suy():
    # Cột category dạng float với giá trị cách xa nhau: nếu bị coi là cột liên tục thì nội suy sẽ sinh giá trị
    # trung gian (vd 1.7) không thuộc tập gốc; nếu đúng category thì chỉ nhận giá trị có thật.
    Xf = X.copy()
    for col, vals in zip(PROFILE_CAT, ([1.0, 2.0], [10.0, 20.0, 30.0], [100.0, 200.0])):
        Xf[col] = np.asarray(vals)[Xf[col].to_numpy() % len(vals)].astype(float)
    assert all(Xf[c].dtype == float for c in PROFILE_CAT)
    Xr, _ = make_smotenc(3).fit_resample(Xf, y)
    assert len(Xr) > len(Xf)
    for col in PROFILE_CAT:
        assert set(Xr[col].unique()) <= set(Xf[col].unique())
        assert len(set(Xr[col].unique())) >= 2  # không suy biến về một giá trị


def test_sampler_chi_dung_train_khong_dung_validation():
    splits = make_splits(y, [0], {"7:3": 0.3})
    tr, va = splits[("7:3", 0)]
    pipe = build_pipeline(GaussianNB(), "full", CFG, sampler=make_smotenc)
    pipe.fit(X.loc[tr], y.loc[tr])
    n_before = len(tr)
    assert pipe.named_steps["sampler"].sampling_strategy_[1] == class_counts(y.loc[tr])["n0"] - class_counts(y.loc[tr])["n1"]
    p1 = pipe.predict_proba(X.loc[va])  # dự đoán không lấy mẫu lại, số dòng = số dòng validation
    assert len(p1) == len(va)


def test_augmentation_counts_train_va_tung_fold():
    out = augmentation_counts(X, y, seed=0, cv_folds=3)
    assert [r["where"] for r in out] == ["train", "fold0", "fold1", "fold2"]
    for r in out:
        assert r["n0_after"] == r["n1_after"] == r["n0_before"] and r["n1_before"] < r["n0_before"]
    assert sum(r["n0_before"] + r["n1_before"] for r in out[1:]) == 2 * len(y)  # mỗi fold train = 2/3 dữ liệu


def test_run_balancing_nhan_va_b1_cho_logistic(tmp_path):
    splits = make_splits(y, [0], {"7:3": 0.3})
    path = tmp_path / "b.csv"
    out = run_balancing("logistic", build_logistic, {"model__C": [0.1, 1.0]} | {"model__penalty": ["l2"]}, CFG, df, splits,
                        data_forms=("full",), path=path, n_jobs=1, verbose=False)
    assert sorted(out["balancing"]) == sorted(LABELS.values())
    assert set(out["scenario"]) == {"K2"} and set(out["thr_source"]) == {"oof"}
    assert len(out) == 3 and path.exists()


def test_run_balancing_nb_khong_co_b1_va_phuong_an_sai(tmp_path):
    splits = make_splits(y, [0], {"7:3": 0.3})
    out = run_balancing("naive_bayes", lambda class_weight=None: build_naive_bayes(), prefix_grid({"var_smoothing": [1e-9, 1e-2]}),
                        CFG, df, splits, variants=("B0", "B2"), data_forms=("full",), path=tmp_path / "n.csv",
                        n_jobs=1, verbose=False)
    assert sorted(out["balancing"]) == ["B0_none", "B2_smotenc"]
    with pytest.raises(ValueError):
        run_balancing("naive_bayes", build_naive_bayes, {}, CFG, df, splits, variants=("B9",), path=tmp_path / "x.csv")
