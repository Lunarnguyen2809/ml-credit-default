"""Bảng train / CV / kiểm định PR-AUC của K1 cho báo cáo (#61). Ghi report/giua-ky/sections/tab_overfit.tex.

Chạy từ thư mục gốc, sau mỗi lần chạy lại K1: python -m scripts.overfit_table

Khoảng cách train - kiểm định tính theo từng seed rồi mới lấy trung bình và std. "Seed > 0" là số seed có train cao
hơn kiểm định. CV của SVM tính trên mẫu con dò lưới (cột `tune_subsample`), nên không cùng cỡ train với cột train.
"""
import pandas as pd

from src.config import ROOT, RESULTS_DIR

OUT = ROOT / "report" / "giua-ky" / "sections" / "tab_overfit.tex"
MODELS = {"naive_bayes": "NB", "logistic": "Logistic", "svm_rbf": "SVM"}
FORMS = {"full": "33 chiều", "pca11": "PCA 11"}  # đổi nhãn khi chạy lại với số chiều mới (#57)
RATIOS = ("8:2", "7:3", "6:4")


def num(m, s, sign=False):
    m = round(m, 4) + 0.0  # tránh "-0.0000"
    return f"${m:{'+' if sign else ''}.4f}\\pm{s:.4f}$".replace(".", "{,}")


def main():
    rows = []
    for model, label in MODELS.items():
        d = pd.read_csv(RESULTS_DIR / f"results_{model}.csv")
        d = d[(d["scenario"] == "K1") & (d["balancing"] == "B0_none")]
        d = d.assign(gap=d["train_pr_auc"] - d["val_pr_auc"])
        rows.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{{label}}}}} \\")
        for form, form_label in FORMS.items():
            for ratio in RATIOS:
                g = d[(d["data_form"] == form) & (d["ratio"] == ratio)]
                if g["seed"].nunique() != 5 or len(g) != 5:
                    raise ValueError(f"{model} {form} {ratio}: cần đúng 5 seed, có {len(g)} dòng")
                cells = [num(g[c].mean(), g[c].std()) for c in ("train_pr_auc", "cv_pr_auc", "val_pr_auc")]
                rows.append(" & ".join([f"{ratio}, {form_label}", *cells,
                                        num(g["gap"].mean(), g["gap"].std(), sign=True), f"{(g['gap'] > 0).sum()}/5"]) + r" \\")
        rows.append(r"\midrule")
    lines = ["% Sinh bởi scripts/overfit_table.py từ results/results_<mô hình>.csv, không sửa tay",
             r"\begin{tabular}{@{}llllll@{}}", r"\toprule",
             r"Tỉ lệ, dạng & Train & CV & Kiểm định & Train $-$ kiểm định & Seed $>0$ \\", r"\midrule",
             *rows[:-1], r"\bottomrule", r"\end{tabular}"]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(OUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
