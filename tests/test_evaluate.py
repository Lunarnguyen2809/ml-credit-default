"""Test cho src/evaluate.py – dữ liệu giả lập (conftest.make_credit), ghi file chỉ vào tmp_path."""
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from conftest import make_credit
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

from src import evaluate as ev
from src.data import TARGET
from src.models import build_logistic, build_naive_bayes, prefix_grid, run_classification
from src.preprocess import add_derived_features, make_splits

CFG = {"use_derived": True, "n_components_reduced": 11, "cv_folds": 3, "cv_scoring": "average_precision",
       "seeds": [0, 1]}


@pytest.fixture(scope="module")
def df():
    d = make_credit(500, seed=1)
    p = 1 / (1 + np.exp(-(0.6 * d["PAY_1"].to_numpy() - 1.2)))  # nhãn phụ thuộc PAY_1 để mô hình học được
    d[TARGET] = (np.random.default_rng(2).random(len(d)) < p).astype(int)
    return add_derived_features(d)


@pytest.fixture(scope="module")
def splits(df):
    return make_splits(df[TARGET], CFG["seeds"], {"7:3": 0.3})


@pytest.fixture(scope="module")
def results_dir(df, splits, tmp_path_factory):
    """Ghi results_<model>.csv thật (K1, 7:3, full) bằng run_classification vào thư mục tạm."""
    d = tmp_path_factory.mktemp("results")
    for name, make, grid in (("naive_bayes", build_naive_bayes, {"var_smoothing": [1e-9, 1.0]}),
                             ("logistic", build_logistic, {"C": [0.1, 1], "penalty": ["l2"]})):
        run_classification(name, make, prefix_grid(grid), CFG, df, splits, data_forms=("full",),
                           path=d / f"results_{name}.csv", n_jobs=1, verbose=False,
                           thr_source="oof" if name == "logistic" else "val")
    return d


@pytest.fixture(scope="module")
def runs(df, splits, results_dir):
    return ev.evaluate_models(df, splits, CFG, results_dir=results_dir, verbose=False)


# ---------------------------------------------------------------- confusion / ngưỡng
def test_confusion_counts_hand():
    y = [0, 0, 0, 1, 1, 1]
    s = [0.1, 0.6, 0.4, 0.5, 0.2, 0.9]
    cm = ev.confusion_counts(y, s, 0.5)  # dự đoán: 0 1 0 1 0 1 (>= ngưỡng)
    assert cm.tolist() == [[2, 1], [1, 2]]


def test_confusion_threshold_decision_scores():
    """decision_function: ngưỡng 0, score âm -> 0; bằng đúng ngưỡng tính là 1."""
    y = [0, 1, 1, 0]
    s = [-2.0, 0.0, 3.0, 0.5]
    assert ev.confusion_counts(y, s, 0.0).tolist() == [[1, 1], [0, 2]]


def test_runs_structure_and_thresholds(runs):
    assert set(runs) == {"naive_bayes", "logistic"}
    for d in runs.values():
        assert set(d) == {0, 1}
        for r in d.values():
            assert r.is_proba and r.thr_default == 0.5
            assert np.array_equal(r.pred("default"), (r.score >= 0.5).astype(int))
            assert np.array_equal(r.pred("oof"), (r.score >= r.thr_oof).astype(int))
    with pytest.raises(ValueError):
        runs["logistic"][0].threshold("val")


def test_oof_threshold_matches_csv(runs, results_dir):
    """Logistic ghi thr_source="oof": ngưỡng fit lại phải trùng thr_f1 trong CSV (cùng CV, cùng seed)."""
    d = pd.read_csv(results_dir / "results_logistic.csv", encoding="utf-8")
    assert (d["thr_source"] == "oof").all()
    for seed, r in runs["logistic"].items():
        row = d[(d["seed"] == seed) & (d["ratio"] == "7:3") & (d["data_form"] == "full")]
        assert len(row) == 1
        assert r.thr_oof == pytest.approx(float(row["thr_f1"].iloc[0]))


def test_reproduction_matches_csv(runs):
    t = ev.reproduction_table(runs)
    assert len(t) == 4 and (t["abs_diff"] < 1e-6).all()


def test_reproduction_mismatch_raises(df, splits, results_dir):
    spec = ev.MODELS["logistic"]
    bad = ev.ModelSpec(spec.factory, params_fn=lambda ratio, form, seed: ({"C": 0.001, "penalty": "l2"}, 0.999))
    with pytest.raises(AssertionError, match="tái lập"):
        ev.fit_run("logistic", bad, df, splits, CFG, 0, results_dir=results_dir)


def test_confusion_table(runs):
    mean, std = ev.confusion_table(runs), ev.confusion_table(runs, "std")
    assert list(mean.index.names) == ["model", "threshold"] and len(mean) == 4
    n_val = len(runs["logistic"][0].y_va)
    assert np.allclose(mean[["TN", "FP", "FN", "TP"]].sum(axis=1), n_val)
    # hạ ngưỡng (oof) không làm giảm recall so với 0,5 khi oof <= 0,5
    r = runs["logistic"][0]
    row = mean.loc[("logistic", "oof")]
    if r.thr_oof <= 0.5:
        assert row["recall"] >= mean.loc[("logistic", "default"), "recall"] - 1e-12
    assert (std[["TN", "FP", "FN", "TP"]] >= 0).all().all()
    with pytest.raises(ValueError):
        ev.confusion_table(runs, "median")


# ---------------------------------------------------------------- calibration
def test_calibration_bins_hand_example():
    p = np.array([.1, .2, .3, .4, .5, .6, .7, .8])
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    t = ev.calibration_bins(y, p, n_bins=2)
    assert t["n"].tolist() == [4, 4]
    assert np.allclose(t["mean_pred"], [0.25, 0.65]) and np.allclose(t["frac_pos"], [0.25, 0.75])
    assert ev.expected_calibration_error(y, p, 2) == pytest.approx(0.5 * 0 + 0.5 * 0.1)


def test_ece_perfect_and_extreme():
    y = np.array([0] * 8 + [1] * 2)
    p = np.full(10, 0.2)  # hằng đúng bằng tỉ lệ -> hiệu chỉnh hoàn hảo, bin trùng biên gộp thành 1
    assert ev.calibration_bins(y, p, 10).shape[0] == 1
    assert ev.expected_calibration_error(y, p) == pytest.approx(0.0)
    assert ev.expected_calibration_error(np.array([0, 0, 1, 1]), np.array([1.0, 1.0, 0.0, 0.0]), 2) == pytest.approx(1.0)


def test_calibration_rejects_non_probability():
    with pytest.raises(ValueError):
        ev.calibration_bins([0, 1], [-1.0, 2.0])


def test_calibration_table(runs):
    t = ev.calibration_table(runs)
    assert list(t.index) == ["naive_bayes", "logistic"]
    r0 = runs["logistic"][0]
    prev = r0.y_va.mean()
    assert t.loc["logistic", "baseline_brier"] == pytest.approx(
        np.mean([r.y_va.mean() * (1 - r.y_va.mean()) for r in runs["logistic"].values()]))
    assert 0 < prev < 1
    assert (t[["brier_mean", "brier_std", "ece_mean", "ece_std"]] >= 0).all().all()
    assert t.loc["logistic", "skill"] == pytest.approx(
        np.mean([1 - ev.brier_score_loss(r.y_va, r.score) / (r.y_va.mean() * (1 - r.y_va.mean()))
                 for r in runs["logistic"].values()]))


def test_calibration_table_requires_probability(runs):
    import copy
    bad = copy.deepcopy({"logistic": runs["logistic"]})
    for r in bad["logistic"].values():
        r.kind = "decision"
    with pytest.raises(ValueError, match="Platt"):
        ev.calibration_table(bad)


# ---------------------------------------------------------------- false negative
def test_fn_mask_logic(runs):
    r = runs["logistic"][0]
    m = ev.fn_mask(r)
    assert m.index.equals(r.y_va.index)
    assert (r.y_va[m] == 1).all() and (r.pred()[m.to_numpy()] == 0).all()
    assert m.sum() == ev.confusion_counts(r.y_va, r.score, r.thr_oof)[1, 0]


def test_fn_profile_shape_and_logic(runs, df):
    r = runs["logistic"][0]
    t = ev.fn_profile(r, df)
    assert t.attrs["n_FN"] + t.attrs["n_TP"] == int(r.y_va.sum())
    assert t.attrs["n_FN"] == int(ev.fn_mask(r).sum())
    assert set(ev.FN_FEATURES) <= set(t.index) and "PAY_1<=0" in t.index and "SEX=Nam" in t.index
    assert list(t.columns) == ["mean_FN", "mean_TP", "median_FN", "median_TP", "std_diff", "p_mwu"]
    # kiểm tay: trung bình PAY_1 của FN
    v = df.loc[r.y_va.index]
    fn_pay = v.loc[ev.fn_mask(r).to_numpy(), "PAY_1"].mean()
    assert t.loc["PAY_1", "mean_FN"] == pytest.approx(fn_pay)
    # các tỉ lệ nhóm SEX cộng lại bằng 1 trong từng nhóm
    sex = t.loc[[i for i in t.index if i.startswith("SEX=")], ["mean_FN", "mean_TP"]].sum()
    assert sex["mean_FN"] == pytest.approx(1) and sex["mean_TP"] == pytest.approx(1)


def test_fn_rate_by_and_overlap(runs, df):
    r = runs["logistic"][0]
    t = ev.fn_rate_by(r, df, "PAY_1")
    assert t["n_defaulters"].sum() == int(r.y_va.sum()) and t["n_FN"].sum() == int(ev.fn_mask(r).sum())
    assert ((t["fn_rate"] >= 0) & (t["fn_rate"] <= 1)).all()
    ov = ev.fn_overlap({n: d[0] for n, d in runs.items()})
    assert ov.loc["logistic", "logistic"] == int(ev.fn_mask(runs["logistic"][0]).sum())
    assert ov.loc["naive_bayes", "logistic"] == ov.loc["logistic", "naive_bayes"]
    assert ov.loc["logistic", "moi_mo_hinh"] <= ov.loc["logistic", "logistic"]


# ---------------------------------------------------------------- hình
def test_figures_saved(runs, df, tmp_path):
    for p in (ev.plot_confusion(runs, 0, tmp_path / "a.png"), ev.plot_roc_pr(runs, 0, tmp_path / "b.png"),
              ev.plot_calibration(runs, 0, path=tmp_path / "c.png"), ev.plot_fn_by_pay1(runs, df, 0, tmp_path / "d.png")):
        assert p.exists() and p.stat().st_size > 0


# ---------------------------------------------------------------- registry và calibrate
def test_registry_extensible_with_dummy_model(df, splits):
    """Thêm mô hình mới chỉ cần 1 ModelSpec; params_fn thay cho CSV (không cần file kết quả)."""
    spec = ev.ModelSpec(lambda p: GaussianNB(**p), params_fn=lambda ratio, form, seed: ({"var_smoothing": 1e-3}, None))
    r = ev.evaluate_models(df, splits, CFG, models={"dummy": spec}, seeds=[0], verbose=False)
    assert list(r) == ["dummy"] and r["dummy"][0].is_proba
    assert ev.calibration_table(r).index.tolist() == ["dummy"]
    assert ev.confusion_table(r).shape[0] == 2


def test_calibrate_option_gives_probabilities_for_decision_model(df, splits):
    spec = ev.ModelSpec(lambda p: SVC(**p), params_fn=lambda ratio, form, seed: ({"C": 1.0, "gamma": "scale"}, None),
                        score_kind="decision", calibrate=True, calibrate_cv=3)
    r = ev.fit_run("svm", spec, df, splits, CFG, 0, check=False)
    assert r.kind == "proba" and r.thr_default == 0.5
    assert 0 <= r.score.min() and r.score.max() <= 1
    assert r.pipeline.named_steps["model"].__class__.__name__ == "CalibratedClassifierCV"
    # không bọc: decision_function, ngưỡng 0
    raw = ev.ModelSpec(spec.factory, params_fn=spec.params_fn, score_kind="decision")
    r2 = ev.fit_run("svm", raw, df, splits, CFG, 0, check=False)
    assert r2.kind == "decision" and r2.thr_default == 0.0 and not r2.is_proba


def test_calibrate_fits_only_on_train(df, splits, monkeypatch):
    """Pipeline (gồm Platt) chỉ thấy các dòng train; không dòng validation nào lọt vào lúc fit."""
    seen = []
    real = ev.build_pipeline

    def spy(*a, **k):
        pipe = real(*a, **k)
        orig = pipe.fit

        def fit(X, y=None, **kw):
            seen.append(set(X.index))
            return orig(X, y, **kw)
        pipe.fit = fit
        return pipe

    monkeypatch.setattr(ev, "build_pipeline", spy)
    spec = ev.ModelSpec(lambda p: SVC(**p), params_fn=lambda ratio, form, seed: ({"C": 1.0}, None),
                        score_kind="decision", calibrate=True, calibrate_cv=3)
    tr, va = splits[("7:3", 0)]
    ev.fit_run("svm", spec, df, splits, CFG, 0, check=False)
    assert seen, "pipeline.fit không được gọi"
    for s in seen:
        assert s == set(tr) and not (s & set(va))


def test_check_with_calibrate_runs_on_raw_pipeline(df, splits):
    """check=True + calibrate=True: PR-AUC so với CSV trên pipeline GỐC (SVC thô); ensemble=False -> score sau Platt
    đơn điệu theo decision_function nên PR-AUC của score đã hiệu chuẩn bằng PR-AUC gốc."""
    params = {"C": 1.0, "gamma": "scale"}
    raw = ev.ModelSpec(lambda p: SVC(**p), params_fn=lambda ratio, form, seed: (params, None), score_kind="decision")
    r_raw = ev.fit_run("svm", raw, df, splits, CFG, 0, check=False)
    csv_pr = r_raw.refit_pr_auc
    cal = ev.ModelSpec(raw.factory, params_fn=lambda ratio, form, seed: (params, csv_pr), score_kind="decision",
                       calibrate=True, calibrate_cv=3)
    r = ev.fit_run("svm", cal, df, splits, CFG, 0, check=True)
    assert r.kind == "proba" and r.refit_pr_auc == pytest.approx(csv_pr, abs=1e-12)
    assert ev.average_precision_score(r.y_va, r.score) == pytest.approx(csv_pr, abs=1e-6)
    assert ev.roc_auc_score(r.y_va, r.score) == pytest.approx(ev.roc_auc_score(r_raw.y_va, r_raw.score), abs=1e-9)
    bad = ev.ModelSpec(raw.factory, params_fn=lambda ratio, form, seed: (params, min(csv_pr + 0.1, 1.0)),
                       score_kind="decision", calibrate=True, calibrate_cv=3)
    with pytest.raises(AssertionError, match="tái lập"):
        ev.fit_run("svm", bad, df, splits, CFG, 0, check=True)
