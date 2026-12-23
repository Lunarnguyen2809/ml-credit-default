"""Kiểm chứng trục MARRIAGE-AGE khi đổi cách mã hóa cột phân loại (#60). Chỉ in bảng, không ghi file.

    python -m scripts.check_famd_axes         # dữ liệu hiện tại
    python -m scripts.check_famd_axes --cu    # dữ liệu của báo cáo giữa kỳ: 29.965 dòng, 33 chiều, PAY dạng số

So ba cách trên train 7:3 seed 0: PCA với one-hot chuẩn hóa, PCA giữ mọi cột 0/1 (chỉ trừ
trung bình; đúng bằng `build_preprocessor` hiện tại nếu không có --cu), và FAMD.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.data import PAY_STATUS, PROFILE_CAT, load_raw
from src.preprocess import EDU_UNKNOWN, add_derived_features, build_preprocessor, clean, make_splits
from src.reduce import axis_links, famd_transform, fit_famd

K = 6


def main():
    old = "--cu" in sys.argv
    df = clean(load_raw(), drop_duplicates=old)
    if old:
        df["EDUCATION"] = df["EDUCATION"].replace(EDU_UNKNOWN, 4)
    df = add_derived_features(df)
    if old:  # trước #57: LATE_TREND là hệ số góc trên PAY thô
        t = np.arange(6) - 2.5
        df["LATE_TREND"] = df[PAY_STATUS].to_numpy(float)[:, ::-1] @ t / (t**2).sum()
    tr = df.loc[make_splits(df["default"], [0], {"7:3": 0.3})[("7:3", 0)][0]]

    enc = build_preprocessor().set_output(transform="pandas").named_steps["columns"].fit_transform(tr)
    if old:  # trước #57: PAY là 6 cột số, không tách thành cờ trạng thái + số tháng trễ
        enc = pd.concat([enc.loc[:, ~enc.columns.str.match(r"PAY_\d_")], tr[PAY_STATUS]], axis=1)
    onehot = [c for c in enc if c.rsplit("_", 1)[0] in PROFILE_CAT]
    scaled = pd.DataFrame(StandardScaler().fit_transform(enc), index=enc.index, columns=enc.columns)
    raw01 = scaled.copy()
    binary = enc.columns[enc.isin([0, 1]).all()]
    raw01[binary] = enc[binary] - enc[binary].mean()

    famd = fit_famd(tr)
    coords = {"FAMD": (famd_transform(famd, tr).iloc[:, :K], np.asarray(famd.percentage_of_variance_)[:K] / 100)}
    for name, X in (("PCA, one-hot chuẩn hóa", scaled), ("PCA, one-hot 0/1", raw01)):
        pca = PCA(K, random_state=0).fit(X)
        coords[name] = (pd.DataFrame(pca.transform(X), index=X.index), pca.explained_variance_ratio_)

    p = enc[onehot].mean()
    print(f"\n{enc.shape[1]} chiều. Đóng góp của từng mức: PCA chuẩn hóa luôn là 1, FAMD là 1 - p")
    print(pd.DataFrame({"p": p, "FAMD_1-p": 1 - p, "giá_trị_FAMD": (1 - p) / np.sqrt(p),
                        "giá_trị_chuẩn_hóa": np.sqrt((1 - p) / p)}).round(3).to_string())
    for name, (Z, ratio) in coords.items():
        Z.columns = [f"TP{i + 1}" for i in range(K)]
        print(f"\n{name}: r² (AGE) và η² (biến phân loại) với từng thành phần")
        print(axis_links(Z, tr).loc[["AGE"] + PROFILE_CAT].round(2).to_string())
        print("tỉ lệ giải thích", np.round(ratio, 3))
    a, b = coords["PCA, one-hot chuẩn hóa"][0], coords["FAMD"][0]
    print("\n|tương quan| TP3 của PCA chuẩn hóa với từng TP của FAMD:",
          [round(float(abs(np.corrcoef(a["TP3"], b[c])[0, 1])), 2) for c in b])


if __name__ == "__main__":
    main()
