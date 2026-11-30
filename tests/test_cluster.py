"""Test src/cluster.py (mục 4.3): chọn k, đánh số lại cụm, suy biến GMM, báo cáo cụm-nhãn. Dữ liệu giả lập, seed cố định."""
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from src.cluster import (
    agreement_ari,
    apply_mapping,
    best_k_bic,
    choose_k_stable,
    cluster_label_report,
    elbow_k,
    fit_gmm,
    gmm_degeneracy,
    k_stability,
    quality_metrics,
    relabel_by_size,
    select_k_gmm,
)

CENTERS = np.array([[0, 0], [12, 0], [0, 12], [12, 12]], dtype=float)


def blobs(n_per=80, seed=0, centers=CENTERS):
    rng = np.random.default_rng(seed)
    Z = np.vstack([c + rng.normal(0, 1, (n_per, len(c))) for c in centers])
    y = np.repeat(np.arange(len(centers)), n_per)
    return Z, y


# ------------------------------------------------------------------ chọn k

@pytest.fixture(scope="module")
def stab():
    Z, _ = blobs()
    return k_stability(Z, (2, 6), seeds=[0, 1, 2], n_init=2)


def test_k_stability_dinh_dang_ket_qua(stab):
    s = stab["summary"]
    assert list(s.index) == [2, 3, 4, 5, 6]
    assert {"bic_mean", "bic_min", "bic_max", "ari_mean", "gain_%"} <= set(s.columns)
    assert (s["bic_min"] <= s["bic_mean"]).all() and (s["bic_mean"] <= s["bic_max"]).all()
    assert s["ari_mean"].between(-1, 1).all()
    assert stab["bic"].shape == (5, 3) and stab["aic"].shape == (5, 3)


def test_choose_k_stable_chon_dung_k_that(stab):
    # 4 cụm tách rất xa: k=4 ổn định giữa các seed và BIC nhỏ nhất
    assert stab["summary"].loc[4, "ari_mean"] > 0.99
    assert choose_k_stable(stab["summary"]) == 4


def test_choose_k_stable_bic_nho_nhat_trong_k_on_dinh_va_loai_k_nho_nhat():
    s = pd.DataFrame(
        {"bic_mean": [100.0, 90.0, 80.0, 70.0], "ari_mean": [1.0, 0.95, 0.9, 0.95]},
        index=pd.Index([2, 3, 4, 5], name="k"),
    )
    assert choose_k_stable(s) == 5  # k=5 BIC nhỏ nhất trong các k ổn định
    s["bic_mean"] = [10.0, 90.0, 80.0, 70.0]  # k=2 BIC nhỏ nhất nhưng bị loại (k nhỏ nhất)
    assert choose_k_stable(s) == 5
    s["ari_mean"] = [1.0, 0.95, 0.9, 0.5]  # k=5 không ổn định -> còn k=3, 4; BIC 80 nhỏ hơn 90
    assert choose_k_stable(s) == 4


def test_choose_k_stable_tinh_tay_va_none():
    s = pd.DataFrame(
        {"bic_mean": [100.0, 90.0, 80.0, 70.0], "ari_mean": [1.0, 0.95, 0.9, 0.5]},
        index=pd.Index([2, 3, 4, 5], name="k"),
    )
    assert choose_k_stable(s) == 4  # ổn định: 3, 4 (5 bị loại, 2 là k nhỏ nhất)
    assert choose_k_stable(s, min_ari=0.99) is None  # không k nào đạt
    assert choose_k_stable(s, min_ari=0.92) == 3


def test_select_k_gmm_bic_nho_nhat_o_k_that():
    Z, _ = blobs()
    t = select_k_gmm(Z, (2, 6), n_init=2)
    assert list(t.columns) == ["bic", "aic", "converged"] and t["converged"].all()
    assert best_k_bic(t) == 4


def test_elbow_k_gap_khuyu():
    t = pd.DataFrame({"bic": [1000.0, 500.0, 100.0, 95.0, 90.0]}, index=pd.Index([2, 3, 4, 5, 6], name="k"))
    assert elbow_k(t) == 4


# ------------------------------------------------------------------ đánh số lại cụm

def test_relabel_by_size_cum_lon_nhat_la_0():
    clusters = np.array([2, 2, 2, 2, 0, 0, 0, 1])  # kích thước: cụm 2 = 4, cụm 0 = 3, cụm 1 = 1
    new, mapping = relabel_by_size(clusters)
    assert mapping == {2: 0, 0: 1, 1: 2}
    assert new.tolist() == [0, 0, 0, 0, 1, 1, 1, 2]


def test_apply_mapping_tay():
    mapping = {2: 0, 0: 1, 1: 2}
    out = apply_mapping(np.array([0, 1, 2, 2, 1, 0]), mapping)
    assert out.tolist() == [1, 2, 0, 0, 2, 1]
    assert apply_mapping([], mapping).tolist() == []


def test_apply_mapping_cum_la_bao_loi():
    with pytest.raises(ValueError):
        apply_mapping(np.array([0, 5]), {0: 0, 1: 1})


def test_apply_mapping_nhat_quan_voi_relabel_by_size():
    c = np.random.default_rng(0).integers(0, 4, 200)
    new, mapping = relabel_by_size(c)
    np.testing.assert_array_equal(apply_mapping(c, mapping), new)


# ------------------------------------------------------------------ suy biến

def test_gmm_degeneracy_phat_hien_cum_co_ve_khong_gian_con():
    rng = np.random.default_rng(0)
    # cụm B: chiều thứ 2 hằng số (phương sai 0) -> eigenvalue chạm sàn reg_covar
    A = rng.normal(0, 1, (150, 2))
    B = np.c_[rng.normal(10, 1, 150), np.full(150, 5.0)]
    Z = np.vstack([A, B])
    gm = fit_gmm(Z, 2, seed=0, n_init=2, reg_covar=1e-6)
    d = gmm_degeneracy(gm, Z)
    assert list(d.columns) == ["weight", "min_eig", "max_eig", "logdet", "size"]
    deg = d["min_eig"].idxmin()
    assert d.loc[deg, "min_eig"] == pytest.approx(gm.reg_covar, rel=0.5)
    assert d["min_eig"].max() > 0.5  # cụm còn lại khỏe
    assert d.loc[deg, "logdet"] < d["logdet"].drop(deg).iloc[0] - 5  # hẹp hơn hẳn
    assert d["size"].sum() == len(Z) and d["weight"].sum() == pytest.approx(1)
    for c in d.index:  # logdet = log|Sigma| = tổng log eigenvalue
        assert d.loc[c, "logdet"] == pytest.approx(np.linalg.slogdet(gm.covariances_[c])[1])


def test_gmm_degeneracy_khoe_thi_khong_bi_gan_co():
    Z, _ = blobs(100)
    gm = fit_gmm(Z, 4, seed=0, n_init=2)
    d = gmm_degeneracy(gm, Z)
    assert (d["min_eig"] > 0.3).all()
    assert (d["size"] == 100).all()


def test_gmm_degeneracy_do_thuan_khiet_va_pay_all0():
    Z, y = blobs(60, centers=CENTERS[:2])
    gm = fit_gmm(Z, 2, seed=0, n_init=2)
    lab = gm.predict(Z)
    labels_df = pd.DataFrame({"SEX": np.where(y == 0, 1, 2), "EDUCATION": 2,
                              "MARRIAGE": np.where(np.arange(len(y)) % 4 == 0, 1, 2)})
    labels_df["PAY_1"] = np.where(y == 0, 0, 2)
    labels_df["PAY_2"] = 0
    d = gmm_degeneracy(gm, Z, labels_df)
    assert (d["pure_SEX"] == 1.0).all() and (d["pure_EDUCATION"] == 1.0).all()
    assert (d["pure_MARRIAGE"] == 0.75).all()
    c0, c1 = lab[0], lab[-1]  # cụm của nhóm y=0 và y=1
    assert d.loc[c0, "pay_all0"] == 1.0 and d.loc[c1, "pay_all0"] == 0.0


def test_gmm_degeneracy_mapping_doi_index():
    rng = np.random.default_rng(0)  # 2 cụm khác kích thước và khác độ rộng để mapping bị bỏ qua thì test fail
    Z = np.vstack([rng.normal(0, 1, (60, 2)), np.array([12.0, 0.0]) + rng.normal(0, 2, (90, 2))])
    gm = fit_gmm(Z, 2, seed=0, n_init=2)
    d = gmm_degeneracy(gm, Z, mapping={0: 1, 1: 0})
    assert list(d.index) == [0, 1]
    base = gmm_degeneracy(gm, Z)
    assert sorted(base["size"]) == [60, 90]
    for new, old in ((1, 0), (0, 1)):
        assert d.loc[new, "size"] == base.loc[old, "size"]
        assert d.loc[new, "logdet"] == pytest.approx(base.loc[old, "logdet"])
    assert d.loc[0, "size"] != d.loc[1, "size"]


# ------------------------------------------------------------------ chỉ số khác

def test_cluster_label_report_tay():
    clusters = np.array([0] * 6 + [1] * 4)
    y = np.array([0, 0, 0, 0, 0, 1] + [1, 1, 1, 0])
    r = cluster_label_report(clusters, y)
    t = r["table"]
    assert t["size"].tolist() == [6, 4] and t["n_default"].tolist() == [1, 3]
    assert t["share"].tolist() == [0.6, 0.4]
    assert t["default_rate"].tolist() == pytest.approx([1 / 6, 0.75])
    assert 0 < r["cramers_v"] < 1 and r["dof"] == 1
    # tách hoàn toàn -> V = 1, ARI = 1
    full = cluster_label_report(np.repeat([0, 1], 20), np.repeat([0, 1], 20))
    assert full["cramers_v"] > 0.9
    assert full["ari"] == pytest.approx(1.0) and full["nmi"] == pytest.approx(1.0)


def test_agreement_ari_khong_phu_thuoc_cach_danh_so():
    a = np.array([0, 0, 1, 1, 2, 2])
    assert agreement_ari(a, np.array([2, 2, 0, 0, 1, 1])) == pytest.approx(1.0)
    assert agreement_ari(a, np.array([0, 1, 0, 1, 0, 1])) < 0.1


def test_quality_metrics_cum_tot_hon_cum_xau():
    Z, y = blobs(60)
    good = quality_metrics(Z, y)
    bad = quality_metrics(Z, np.random.default_rng(0).integers(0, 4, len(Z)))
    assert good["silhouette"] > 0.8 > bad["silhouette"]
    assert good["davies_bouldin"] < bad["davies_bouldin"]
    assert good["calinski_harabasz"] > bad["calinski_harabasz"]
