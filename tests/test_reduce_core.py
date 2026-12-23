"""Test lõi src/reduce.py (mục 4.2): PCA/FAMD fit trên train, đo thành phần, loadings. Dữ liệu giả lập."""
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA

from src.preprocess import add_derived_features, clean
from src.reduce import (
    FAMD_COLS,
    axis_links,
    block_strength,
    component_vs_label,
    default_rate_by_quantile,
    explained_ratio,
    explained_summary,
    famd_input,
    famd_transform,
    feature_block,
    fit_famd,
    fit_pca,
    get_loadings,
    n_components_for,
    pca_input,
)

from conftest import make_credit


def prep(n, seed):
    return add_derived_features(clean(make_credit(n, seed)))


@pytest.fixture(scope="module")
def tr():
    return prep(250, 0)


@pytest.fixture(scope="module")
def va():
    return prep(60, 1)


@pytest.fixture(scope="module")
def famd(tr):
    return fit_famd(tr, n_components=6)


# ------------------------------------------------------------------ PCA

def test_pca_input_chieu_ten_cot_index(tr, va):
    pre, Xtr, Xva = pca_input(tr, va)
    assert Xtr.shape == (len(tr), 52) and Xva.shape == (len(va), 52)
    assert list(Xtr.columns) == list(Xva.columns)
    assert list(Xtr.index) == list(tr.index) and list(Xva.index) == list(va.index)
    assert pca_input(tr, use_derived=False)[1].shape[1] == 48
    assert pca_input(tr)[2] is None  # không có val


def test_pca_input_val_khong_anh_huong_train(tr, va):
    va2 = va.copy()
    va2["LIMIT_BAL"] *= 100
    _, X1, _ = pca_input(tr, va)
    _, X2, _ = pca_input(tr, va2)
    pd.testing.assert_frame_equal(X1, X2)


def test_fit_pca_chi_tren_train_doi_val_khong_doi_mo_hinh(tr, va):
    _, Xtr, Xva = pca_input(tr, va)
    p1 = fit_pca(Xtr)
    p2 = fit_pca(Xtr)
    Xva_bad = Xva * 50 + 7
    p2.transform(Xva_bad)  # chỉ transform
    np.testing.assert_allclose(p1.components_, p2.components_)
    np.testing.assert_allclose(p1.mean_, p2.mean_)
    # tọa độ val dùng trung bình/thành phần của train
    np.testing.assert_allclose(p1.transform(Xva), (Xva.to_numpy() - p1.mean_) @ p1.components_.T, atol=1e-9)
    # mô hình khác khi fit trên val
    assert not np.allclose(p1.mean_, fit_pca(Xva).mean_)


def test_fit_pca_n_components_va_ti_le_giai_thich(tr):
    _, Xtr, _ = pca_input(tr)
    full = fit_pca(Xtr)
    assert full.n_components_ == 52
    r = explained_ratio(full)
    assert r.sum() == pytest.approx(1.0)
    assert np.all(np.diff(r) <= 1e-12)  # không tăng
    assert fit_pca(Xtr, n_components=5).n_components_ == 5


# ------------------------------------------------------------------ tỉ lệ giải thích

def test_explained_ratio_pca_va_famd(famd, tr):
    r = explained_ratio(famd)
    assert len(r) == 6
    assert r.sum() <= 1 + 1e-9 and np.all(r > 0)
    assert np.all(np.diff(r) <= 1e-12)
    np.testing.assert_allclose(r, np.asarray(famd.percentage_of_variance_) / 100)
    p = explained_ratio(PCA(3).fit(np.random.default_rng(0).normal(size=(50, 5))))
    assert p.sum() <= 1 and np.all(np.diff(p) <= 1e-12)


def test_n_components_for_nguong():
    r = np.array([0.5, 0.3, 0.1, 0.06, 0.04])
    assert n_components_for(r, 0.5) == 1  # đạt đúng ngưỡng
    assert n_components_for(r, 0.51) == 2
    assert n_components_for(r, 0.8) == 2
    assert n_components_for(r, 0.9) == 3
    assert n_components_for(r, 0.95) == 4
    assert n_components_for(r, 1.0) == 5
    with pytest.raises(ValueError):
        n_components_for(r[:3], 0.95)  # tích lũy 0.9 < 0.95


def test_explained_summary():
    r = np.array([0.5, 0.3, 0.1, 0.06, 0.04])
    s = explained_summary(r, k=3)
    assert s == {"n_for_80%": 2, "n_for_90%": 3, "cum_at_3": pytest.approx(0.9)}


# ------------------------------------------------------------------ FAMD

def test_famd_input_cot_thu_tu_kieu_va_khong_sua_goc(tr):
    goc = tr.copy()
    X = famd_input(tr)
    assert list(X.columns) == FAMD_COLS and len(FAMD_COLS) == 27
    assert "default" not in X.columns
    for c in ["SEX", "EDUCATION", "MARRIAGE"]:
        assert X[c].map(type).eq(str).all()
    assert all(X[c].dtype == float for c in FAMD_COLS[3:])
    pd.testing.assert_frame_equal(tr, goc)
    # cột tiền đã qua signed_log: |giá trị| nhỏ hơn hẳn gốc
    assert X["BILL_AMT1"].abs().max() < 20


def test_famd_transform_tren_train_trung_model_transform(famd, tr):
    Z = famd_transform(famd, tr)
    ref = famd.transform(famd_input(tr))
    np.testing.assert_allclose(Z.to_numpy(), ref.to_numpy(), atol=1e-6)
    assert Z.shape == (len(tr), 6)


def test_famd_transform_dung_thong_ke_train_mot_dong_giong_ca_lo(famd, va):
    full = famd_transform(famd, va)
    one = famd_transform(famd, va.iloc[[3]])
    np.testing.assert_allclose(one.to_numpy(), full.iloc[[3]].to_numpy(), atol=1e-9)
    # tập con khác của val cũng cho đúng tọa độ cũ (không phụ thuộc các dòng val khác)
    sub = famd_transform(famd, va.iloc[10:20])
    np.testing.assert_allclose(sub.to_numpy(), full.iloc[10:20].to_numpy(), atol=1e-9)


def test_famd_transform_train_khong_doi_khi_val_doi(tr, va):
    m = fit_famd(tr, n_components=4)
    z1 = famd_transform(m, tr)
    va_bad = va.copy()
    va_bad["AGE"] += 100
    famd_transform(m, va_bad)
    pd.testing.assert_frame_equal(z1, famd_transform(m, tr))


def test_famd_transform_val_tinh_bang_trung_binh_do_lech_train(famd, tr, va):
    # cột số trừ trung bình / chia độ lệch chuẩn của TRAIN: đổi AGE val +10 -> tọa độ đổi
    # đúng bằng 10/std_train(AGE) nhân hệ số của AGE trong thành phần (tuyến tính)
    va2 = va.copy()
    va2["AGE"] = va2["AGE"] + 10
    d = famd_transform(famd, va2).to_numpy() - famd_transform(famd, va).to_numpy()
    sc = famd.num_scaler_
    i = list(sc.feature_names_in_).index("AGE")
    expect = (10 / sc.scale_[i]) * famd.column_weight_[i] * famd.svd_.V[:, i]
    np.testing.assert_allclose(d, np.tile(expect, (len(va), 1)), atol=1e-9)


def test_famd_muc_category_la_khong_loi(famd, va):
    v = va.copy()
    v["EDUCATION"] = 9
    z = famd_transform(famd, v)
    assert np.isfinite(z.to_numpy()).all()


def test_famd_quan_tinh_moi_muc_bang_1_tru_p(famd, tr):
    """Mức hiếm đóng góp NHIỀU hơn: phương sai của (x - p) / sqrt(p) là 1 - p; mỗi biến q mức góp q - 1."""
    oh = pd.get_dummies(famd_input(tr)[["SEX", "EDUCATION", "MARRIAGE"]], dtype=float)
    p = oh.mean()
    var = ((oh - p) / np.sqrt(p)).var(ddof=0)
    np.testing.assert_allclose(var, 1 - p)
    assert famd.total_inertia_ == pytest.approx(24 + var.sum()) == pytest.approx(24 + oh.shape[1] - 3)


def test_axis_links_tong_bang_tri_rieng_va_trong_0_1(tr):
    famd = fit_famd(tr, n_components=31)  # đủ thành phần: SVD ngẫu nhiên của prince với ít thành phần chỉ xấp xỉ
    link = axis_links(famd_transform(famd, tr), tr)
    assert list(link.index) == FAMD_COLS and link.to_numpy().min() >= 0 and link.to_numpy().max() <= 1 + 1e-9
    np.testing.assert_allclose(link.sum().to_numpy()[:10], famd.eigenvalues_[:10], rtol=1e-6)


def test_axis_links_eta2_bien_hai_muc_bang_r2(tr):
    z = pd.DataFrame({"a": tr["AGE"] * 1.0 + 5 * tr["SEX"]})
    assert axis_links(z, tr).loc["SEX", "a"] == pytest.approx(np.corrcoef(z["a"], tr["SEX"])[0, 1] ** 2)


# ------------------------------------------------------------------ loadings / khối

def test_feature_block():
    assert feature_block("PAY_3") == "PAY"
    assert feature_block("PAY_3_-2") == feature_block("PAY_3_0") == feature_block("PAY_3_late") == "PAY"
    assert feature_block("PAY_AMT3") == "PAY_AMT"
    assert feature_block("BILL_AMT6") == "BILL_AMT"
    assert feature_block("UTIL_RATIO") == "Dẫn xuất"
    for n in ["LIMIT_BAL", "AGE", "SEX_1", "EDUCATION", "MARRIAGE_3"]:
        assert feature_block(n) == "Hồ sơ"


def test_get_loadings_pca_la_tuong_quan_voi_thanh_phan(tr):
    _, Xtr, _ = pca_input(tr)
    pca = fit_pca(Xtr, n_components=4)
    load = get_loadings(pca, list(Xtr.columns))
    assert load.shape == (52, 4) and list(load.columns) == ["PC1", "PC2", "PC3", "PC4"]
    Z = pca.transform(Xtr)
    # cột liên tục đã chuẩn hóa -> loading = hệ số tương quan giữa đặc trưng và thành phần
    # (sai khác hệ số sqrt(n/(n-1)) do sklearn dùng ddof=1, StandardScaler dùng ddof=0)
    n = len(Xtr)
    for j in (0, 1, 2, 3):
        for name in ["PAY_1_late", "LIMIT_BAL"]:
            corr = np.corrcoef(Xtr[name], Z[:, j])[0, 1]
            assert load.loc[name, f"PC{j + 1}"] == pytest.approx(corr * np.sqrt(n / (n - 1)), abs=1e-6)
    assert (load**2).to_numpy().max() <= 1 + 1e-9


def test_get_loadings_famd_ten_cot_va_index(famd):
    load = get_loadings(famd)
    assert list(load.columns) == [f"F{i}" for i in range(1, 7)]
    assert "AGE" in load.index and any(i.startswith("SEX_") for i in load.index)


def test_block_strength_cong_bang_1_va_ten_khoi_dung_thu_tu():
    names = ["PAY_1", "PAY_2", "BILL_AMT1", "PAY_AMT1", "LIMIT_BAL", "SEX_1", "UTIL_RATIO"]
    load = pd.DataFrame(
        {"C1": [0.9, 0.3, 0.1, 0.0, 0.1, 0.0, 0.2], "C2": [0.0, 0.0, 0.8, 0.5, 0.1, 0.1, 0.0],
         "C3": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]},
        index=names,
    )
    bs = block_strength(load, n_components=3)
    assert list(bs.index) == ["PAY", "BILL_AMT", "PAY_AMT", "Hồ sơ", "Dẫn xuất"]
    np.testing.assert_allclose(bs.sum(axis=0), 1.0)
    # tính tay C1: tổng bình phương = .81+.09+.01+0+.01+0+.04 = 0.96; PAY = 0.90
    assert bs.loc["PAY", "C1"] == pytest.approx(0.90 / 0.96)
    assert bs.loc["Dẫn xuất", "C1"] == pytest.approx(0.04 / 0.96)
    assert bs.idxmax()["C1"] == "PAY" and bs.idxmax()["C2"] == "BILL_AMT"


def test_block_strength_bo_khoi_khong_co_va_n_components():
    load = pd.DataFrame({"PC1": [1.0, 1.0], "PC2": [3.0, 4.0]}, index=["PAY_1", "AGE"])
    bs = block_strength(load, n_components=1)
    assert list(bs.columns) == ["PC1"]
    assert list(bs.index) == ["PAY", "Hồ sơ"]  # không có khối rỗng
    assert bs["PC1"].tolist() == [0.5, 0.5]


def test_block_strength_tren_pca_that(tr):
    _, Xtr, _ = pca_input(tr)
    bs = block_strength(get_loadings(fit_pca(Xtr, 3), list(Xtr.columns)), 3)
    np.testing.assert_allclose(bs.sum(axis=0), 1.0)
    assert set(bs.index) <= {"PAY", "BILL_AMT", "PAY_AMT", "Hồ sơ", "Dẫn xuất"}


# ------------------------------------------------------------------ quan hệ với nhãn

def test_component_vs_label_auc_va_cohen_d():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(300, int), np.ones(100, int)]
    Z = np.c_[
        np.r_[rng.normal(0, 1, 300), rng.normal(3, 1, 100)],  # tách tốt, dấu dương
        rng.normal(0, 1, 400),                                  # nhiễu
        np.r_[rng.normal(3, 1, 300), rng.normal(0, 1, 100)],   # tách tốt nhưng lật dấu
    ]
    t = component_vs_label(Z, y, n_components=3)
    assert list(t.index) == [1, 2, 3]
    assert t.loc[1, "auc"] > 0.95 and t.loc[1, "cohen_d"] > 2
    assert t.loc[3, "auc"] < 0.05 and t.loc[3, "cohen_d"] < -2
    assert t.loc[3, "auc_abs"] == pytest.approx(1 - t.loc[3, "auc"])
    assert t.loc[1, "auc_abs"] == pytest.approx(t.loc[1, "auc"])
    assert abs(t.loc[2, "auc"] - 0.5) < 0.08
    assert ((t["auc_abs"] >= 0.5) & (t["auc_abs"] <= 1)).all()
    assert t.loc[1, "mean_lớp1"] - t.loc[1, "mean_lớp0"] == pytest.approx(3, abs=0.5)


def test_component_vs_label_cat_theo_n_components():
    rng = np.random.default_rng(1)
    t = component_vs_label(rng.normal(size=(60, 8)), rng.integers(0, 2, 60), n_components=4)
    assert len(t) == 4


def test_default_rate_by_quantile_tang_theo_thanh_phan():
    rng = np.random.default_rng(0)
    z = rng.normal(size=2000)
    y = (rng.random(2000) < 1 / (1 + np.exp(-3 * z))).astype(int)  # z càng cao càng dễ vỡ nợ
    t = default_rate_by_quantile(z, y, q=5)
    assert list(t.index) == [1, 2, 3, 4, 5] and t["count"].sum() == 2000
    assert t["count"].min() >= 399  # bin đều số mẫu
    assert t["default_rate"].is_monotonic_increasing
    assert t["default_rate"].iloc[0] < 0.3 < 0.7 < t["default_rate"].iloc[-1]


def test_default_rate_by_quantile_gop_moc_trung():
    z = np.r_[np.zeros(90), np.arange(1, 11)]  # 90% giá trị trùng
    y = np.r_[np.zeros(90), np.ones(10)]
    t = default_rate_by_quantile(z, y, q=10)
    assert len(t) < 10 and t["count"].sum() == 100
