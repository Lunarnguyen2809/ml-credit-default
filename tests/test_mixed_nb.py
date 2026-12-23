"""Naive Bayes hỗn hợp (#59): MixedNB, build_nb_preprocessor và cách build_pipeline chọn bộ tiền xử lý."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.base import clone
from sklearn.naive_bayes import CategoricalNB, GaussianNB

from src.balancing import make_smotenc
from src.data import PAY_STATUS, PROFILE_CAT, TARGET
from src.models import MixedNB, build_naive_bayes, build_pipeline
from src.preprocess import DISCRETE_LEVELS, build_nb_preprocessor
from tests.test_models import CFG, make_fake_df

LEVELS = {"g": (10, 20, 30)}


@pytest.fixture(scope="module")
def df():
    return make_fake_df()


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    X = pd.DataFrame({"a": rng.normal(y, 1), "g": rng.choice([10, 20], 300), "b": rng.normal(0, 2, 300)})
    return X, y


def test_toan_lien_tuc_trung_gaussian_nb(toy):
    X, y = toy
    X = X[["a", "b"]]
    ref = GaussianNB(var_smoothing=0.5).fit(X, y)
    for data in (X, X.to_numpy()):
        m = MixedNB(var_smoothing=0.5, alpha=7, levels=LEVELS).fit(data, y)
        np.testing.assert_allclose(m.predict_proba(data), ref.predict_proba(X))
        np.testing.assert_array_equal(m.predict(data), ref.predict(X))


def test_toan_roi_rac_trung_categorical_nb(toy):
    X, y = toy
    m = MixedNB(alpha=2, levels=LEVELS).fit(X[["g"]], y)
    codes = X[["g"]].to_numpy() // 10 - 1
    ref = CategoricalNB(alpha=2, min_categories=3).fit(codes, y)
    np.testing.assert_allclose(m.predict_proba(X[["g"]]), ref.predict_proba(codes))


def test_hon_hop_khop_tinh_tay_va_prior_chi_mot_lan(toy):
    X, y = toy
    m = MixedNB(var_smoothing=0, alpha=1, levels=LEVELS).fit(X, y)
    jll = np.column_stack([
        np.log((y == c).mean())
        + sum(norm.logpdf(X[f], X.loc[y == c, f].mean(), X.loc[y == c, f].std(ddof=0)) for f in ("a", "b"))
        + np.log([((X["g"] == v) & (y == c)).sum() + 1 for v in X["g"]]) - np.log((y == c).sum() + 3)
        for c in (0, 1)])
    p = np.exp(jll)
    np.testing.assert_allclose(m.predict_proba(X), p / p.sum(axis=1, keepdims=True), rtol=1e-7)


def test_muc_la_bi_bo_qua_luc_du_doan_va_bao_loi_luc_fit(toy):
    X, y = toy
    m = MixedNB(levels=LEVELS).fit(X, y)
    ref = GaussianNB().fit(X[["a", "b"]], y)
    np.testing.assert_allclose(m.predict_proba(X.assign(g=99)), ref.predict_proba(X[["a", "b"]]))
    assert np.isfinite(m.predict_proba(X.assign(g=30))).all()  # mức đã khai báo nhưng train không có
    with pytest.raises(ValueError, match="g"):
        clone(m).fit(X.assign(g=99), y)


def test_sample_weight_nguyen_bang_lap_dong(toy):
    X, y = toy
    w = np.random.default_rng(1).integers(1, 4, len(X))
    rep = np.repeat(np.arange(len(X)), w)
    a = MixedNB(levels=LEVELS).fit(X, y, sample_weight=w)
    b = MixedNB(levels=LEVELS).fit(X.iloc[rep], y[rep])
    np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X))


@pytest.mark.parametrize("use_derived,n_disc,n_cont", [(True, 10, 17), (False, 9, 14)])
def test_nb_preprocessor(df, use_derived, n_disc, n_cont):
    Z = build_nb_preprocessor(use_derived).fit_transform(df)
    disc = [c for c in Z if c in DISCRETE_LEVELS]
    assert len(disc) == n_disc and Z.shape[1] == n_disc + n_cont
    pd.testing.assert_frame_equal(Z[disc], df[disc])  # mã gốc, không scale
    cont = Z.drop(columns=disc)
    np.testing.assert_allclose(cont.mean(), 0, atol=1e-8)
    np.testing.assert_allclose(cont.std(ddof=0), 1, atol=1e-8)


def test_pipeline_full_dung_ma_goc_con_pca_la_gaussian(df):
    X, y = df.drop(columns=TARGET), df[TARGET]
    full = build_pipeline(build_naive_bayes(), "full", CFG).fit(X, y).named_steps["model"]
    assert set(full.discrete_) == {*PROFILE_CAT, *PAY_STATUS, "N_LATE"} and len(full.continuous_) == 17
    pca = build_pipeline(build_naive_bayes({"alpha": 5}), "pca11", CFG).fit(X, y)
    ref = build_pipeline(GaussianNB(), "pca11", CFG).fit(X, y)
    np.testing.assert_allclose(pca.predict_proba(X), ref.predict_proba(X))


def test_pipeline_smotenc_va_bo_sex(df):
    X, y = df.drop(columns=[TARGET, "SEX"]), df[TARGET]
    pipe = build_pipeline(build_naive_bayes(), "full", CFG, sampler=make_smotenc, drop_cols=("SEX",)).fit(X, y)
    assert "SEX" not in pipe.named_steps["model"].discrete_ and len(pipe.named_steps["model"].discrete_) == 9
    assert np.isfinite(pipe.predict_proba(X)).all()
