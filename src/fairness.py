"""Đánh giá công bằng (#25, kế hoạch mục 6.4): recall, FPR theo SEX và nhóm tuổi."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

AGE_LABELS = ["<30", "30-45", ">45"]
SEX_LABELS = {1: "nam", 2: "nữ"}


def age_group(age):
    """<30 | 30-45 (gồm cả 30 và 45) | >45. Tuổi là số nguyên."""
    return pd.cut(age, bins=[-np.inf, 29, 45, np.inf], labels=AGE_LABELS).astype(str)


def _rate(num, den):
    return num / den if den else np.nan


def group_metrics(y, score, thr, groups):
    """Mỗi nhóm một dòng; dự đoán vỡ nợ khi score >= thr (một ngưỡng chung cho mọi nhóm)."""
    y, score, groups = np.asarray(y), np.asarray(score, dtype=float), np.asarray(groups)
    pred = score >= thr
    rows = []
    for g in np.unique(groups):
        m = groups == g
        yg, pg = y[m], pred[m]
        tp = int((pg & (yg == 1)).sum())
        fp = int((pg & (yg == 0)).sum())
        pos = int((yg == 1).sum())
        neg = int((yg == 0).sum())
        rows.append({
            "group": str(g), "n": int(m.sum()), "n_default": pos,
            "base_rate": _rate(pos, int(m.sum())),
            "recall": _rate(tp, pos),       # TP / (TP + FN)
            "fpr": _rate(fp, neg),          # FP / (FP + TN)
            "precision": _rate(tp, tp + fp),
            "pred_rate": float(pg.mean()),  # tỉ lệ bị gắn nhãn vỡ nợ
            "pr_auc": average_precision_score(yg, score[m]) if pos else np.nan,
        })
    return pd.DataFrame(rows)
