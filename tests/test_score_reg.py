"""Test cho src/score_reg.py – dữ liệu giả lập, không cần data/raw."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.score_reg import fit_regressors, make_score_target

CFG = {"cv_folds": 3, "score_regression": {"ridge_alpha": [0.01, 0.1, 1.0], "knn_k": [5, 10]}}


def simple_factory(est, form, cfg, seed):
    return Pipeline([("scaler", StandardScaler()), ("model", est)])


def make_xy(n=400, d=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = (X @ np.arange(1, d + 1) + rng.normal(scale=3, size=n) > 0).astype(int)
    return X, y


def test_make_score_target_fits_on_train_only():
    X, y = make_xy()
    Xtr, ytr, Xva = X[:300], y[:300], X[300:]
    clf = LogisticRegression(max_iter=1000)
    s_tr, s_va, m1 = make_score_target(clf, Xtr, Xva, y_train=ytr)
    assert s_tr.shape == (300,) and s_va.shape == (100,)
    # đổi validation (và nhãn của nó) không được làm đổi mô hình hay score train
    s_tr2, s_va2, m2 = make_score_target(clf, Xtr, Xva * 5 + 3, y_train=ytr)
    np.testing.assert_allclose(m1.coef_, m2.coef_)
    np.testing.assert_allclose(s_tr, s_tr2)
    assert not np.allclose(s_va, s_va2)
    assert not hasattr(clf, "coef_")  # clone: mô hình gốc không bị đụng


def test_make_score_target_prefitted_model_equals_decision_function():
    X, y = make_xy()
    m = LogisticRegression(max_iter=1000).fit(X[:300], y[:300])
    s_tr, s_va, same = make_score_target(m, X[:300], X[300:])
    assert same is m
    np.testing.assert_allclose(s_va, m.decision_function(X[300:]))


def test_ridge_recovers_linear_logit():
    X, y = make_xy()
    Xtr, ytr, Xva = X[:300], y[:300], X[300:]
    s_tr, s_va, _ = make_score_target(LogisticRegression(max_iter=1000), Xtr, Xva, y_train=ytr)
    rows = fit_regressors(pd.DataFrame(Xtr), s_tr, pd.DataFrame(Xva), s_va, CFG, pipeline_factory=simple_factory)
    by = {r["regressor"]: r for r in rows}
    assert set(by) == {"ridge", "knn"}
    assert by["ridge"]["val"]["r2"] > 0.999 and by["ridge"]["train"]["r2"] > 0.999
    assert by["ridge"]["val"]["rmse"] < 0.01 and by["ridge"]["val"]["mae"] < 0.01
    assert by["knn"]["val"]["r2"] < by["ridge"]["val"]["r2"]  # K-NN xấp xỉ cục bộ hàm tuyến tính toàn cục
    assert by["ridge"]["params"]["alpha"] in CFG["score_regression"]["ridge_alpha"]
    assert by["knn"]["params"]["n_neighbors"] in CFG["score_regression"]["knn_k"]
    for r in rows:
        assert set(r["val"]) == {"r2", "rmse", "mae"} and r["data_form"] == "full"
