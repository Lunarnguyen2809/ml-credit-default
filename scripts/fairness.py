"""K7 (#25): python -m scripts.fairness  (chạy từ thư mục gốc repo)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.config import RESULTS_DIR, load_config
from src.data import TARGET, load_raw
from src.evaluate import MODELS, best_params
from src.fairness import SEX_LABELS, age_group, group_metrics
from src.metrics import classification_metrics
from src.models import (build_logistic, build_pipeline, choose_threshold, prefix_grid,
                        run_classification)
from src.preprocess import add_derived_features, clean, make_splits

RATIO, FORM, MODEL = "7:3", "full", "logistic"   # mô hình tốt nhất theo PR-AUC của K1
VARIANTS = {"co_SEX": ("K1", ()), "khong_SEX": ("K7", ("SEX",))}


def main():
    cfg = load_config()
    df = add_derived_features(clean(load_raw()))
    splits = make_splits(df[TARGET], cfg["seeds"], cfg["splits"])

    # 1) Huấn luyện bản KHÔNG có SEX (dò lại siêu tham số), ghi vào results_logistic.csv
    run_classification(MODEL, build_logistic, prefix_grid(cfg["grids"][MODEL]), cfg, df, splits,
                       data_forms=(FORM,), ratios=[RATIO], drop_cols=("SEX",),
                       scenario="K7", thr_source="oof", path=RESULTS_DIR / f"results_{MODEL}.csv")

    X, y = df.drop(columns=TARGET), df[TARGET]
    groups_rows, overall_rows = [], []
    for seed in cfg["seeds"]:
        tr, va = splits[(RATIO, seed)]
        demo = df.loc[va]  # SEX, AGE để chia nhóm lấy từ df gốc, kể cả khi mô hình không dùng SEX
        attrs = {"SEX": demo["SEX"].map(SEX_LABELS), "AGE": age_group(demo["AGE"])}
        preds = {}
        for variant, (scenario, drop) in VARIANTS.items():
            params, csv_pr = best_params(MODELS[MODEL], RATIO, FORM, seed, scenario,
                                         RESULTS_DIR, cfg["use_derived"])
            pipe = build_pipeline(build_logistic(params), FORM, cfg, seed, drop_cols=drop)
            X_tr, X_va = X.loc[tr].drop(columns=list(drop)), X.loc[va].drop(columns=list(drop))
            # ngưỡng chọn trên dự đoán out-of-fold của train, không nhìn nhãn validation
            cv = StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=seed)
            oof = cross_val_predict(pipe, X_tr, y.loc[tr], cv=cv, method="predict_proba", n_jobs=-1)
            thr = choose_threshold(y.loc[tr], oof[:, 1])
            score = pipe.fit(X_tr, y.loc[tr]).predict_proba(X_va)[:, 1]
            pr = average_precision_score(y.loc[va], score)
            if abs(pr - csv_pr) > 1e-4:
                print(f"CẢNH BÁO {variant} seed={seed}: PR-AUC {pr:.4f} khác CSV {csv_pr:.4f}")

            preds[variant] = score >= thr
            m = classification_metrics(y.loc[va], score, thr)
            tn_mask = y.loc[va].to_numpy() == 0
            overall_rows.append({"variant": variant, "seed": seed, "thr": thr,
                                 "pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"], "f1": m["f1"],
                                 "recall": m["recall"], "fpr": preds[variant][tn_mask].mean()})
            for attr, g in attrs.items():
                t = group_metrics(y.loc[va], score, thr, g)
                groups_rows.append(t.assign(variant=variant, seed=seed, attr=attr))
        changed = (preds["co_SEX"] != preds["khong_SEX"]).mean()
        print(f"seed={seed}: {changed:.2%} khách hàng đổi nhãn dự đoán khi bỏ SEX")

    per_seed = pd.concat(groups_rows, ignore_index=True)
    overall = pd.DataFrame(overall_rows)
    metrics = ["n", "n_default", "base_rate", "recall", "fpr", "precision", "pred_rate", "pr_auc"]
    summary = per_seed.groupby(["variant", "attr", "group"])[metrics].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]

    # Khoảng cách giữa các nhóm = max - min, tính trong từng seed rồi mới lấy mean ± std
    by_seed = per_seed.groupby(["variant", "attr", "seed"])[["recall", "fpr"]]
    gap = (by_seed.max() - by_seed.min()).groupby(["variant", "attr"]).agg(["mean", "std"])
    gap.columns = [f"gap_{a}_{b}" for a, b in gap.columns]

    per_seed.to_csv(RESULTS_DIR / "fairness_per_seed_7-3.csv", index=False)
    summary.to_csv(RESULTS_DIR / "fairness_group_7-3.csv")
    gap.to_csv(RESULTS_DIR / "fairness_gap_7-3.csv")
    overall.to_csv(RESULTS_DIR / "fairness_overall_7-3.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n== Theo nhóm ==\n", summary[["n_mean", "base_rate_mean", "recall_mean", "recall_std",
                                          "fpr_mean", "fpr_std"]].round(4))
    print("\n== Khoảng cách giữa các nhóm ==\n", gap.round(4))
    print("\n== Toàn tập validation ==\n",
          overall.groupby("variant")[["pr_auc", "roc_auc", "f1", "recall", "fpr"]].agg(["mean", "std"]).T.round(4))

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for i, metric in enumerate(["recall", "fpr"]):
        for j, attr in enumerate(["SEX", "AGE"]):
            d = summary.xs(attr, level="attr")
            mean = d[f"{metric}_mean"].unstack("variant")
            std = d[f"{metric}_std"].unstack("variant")
            if attr == "AGE":
                order = ["<30", "30-45", ">45"]
                mean, std = mean.loc[order], std.loc[order]
            mean.plot.bar(yerr=std, ax=axes[i, j], rot=0, capsize=3)
            axes[i, j].set(title=f"{metric.upper()} theo {attr}", xlabel="")
    fig.tight_layout()
    (RESULTS_DIR / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS_DIR / "figures" / "k7_fairness.png", dpi=150)


if __name__ == "__main__":
    main()
