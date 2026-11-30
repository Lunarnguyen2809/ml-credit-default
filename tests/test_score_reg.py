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


def test_logistic_params_picks_exact_row_and_signals_fallback(tmp_path, monkeypatch):
    import json

    import src.score_reg as sr

    base = dict(model="logistic", ratio="7:3", data_form="full", balancing="B0_none", derived=True, seed=0, scenario="K1")
    rows = [
        {**base, "params": json.dumps({"C": 1})},                          # trùng khớp (đích)
        {**base, "ratio": "8:2", "params": json.dumps({"C": 2})},
        {**base, "seed": 1, "params": json.dumps({"C": 3})},
        {**base, "data_form": "pca", "params": json.dumps({"C": 4})},
        {**base, "scenario": "K2", "params": json.dumps({"C": 5})},
        {**base, "balancing": "B1_smote", "params": json.dumps({"C": 6})},
        {**base, "derived": False, "params": json.dumps({"C": 7})},
        {**base, "model": "naive_bayes", "params": json.dumps({"C": 8})},
    ]
    csv = tmp_path / "results_logistic.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    assert sr._logistic_params(csv, "7:3", 0, {"use_derived": True}, None, None) == ({"C": 1}, "csv")

    # thiếu dòng khớp / thiếu file -> dò lại ("retune"), không đọc nhầm dòng khác
    monkeypatch.setattr(sr, "build_pipeline", lambda *a, **k: None)
    monkeypatch.setattr(sr, "build_logistic", lambda *a, **k: None)
    monkeypatch.setattr(sr, "prefix_grid", lambda g: g)

    class FakeSearch:
        best_params_ = {"model__C": 99}

    monkeypatch.setattr(sr, "tune", lambda *a, **k: FakeSearch())
    cfg = {"use_derived": True, "grids": {"logistic": {}}}
    assert sr._logistic_params(csv, "6:4", 0, cfg, None, None) == ({"C": 99}, "retune")
    assert sr._logistic_params(tmp_path / "none.csv", "7:3", 0, cfg, None, None) == ({"C": 99}, "retune")
