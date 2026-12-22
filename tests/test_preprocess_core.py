"""Test clean / signed_log / build_preprocessor (mục 2.2, 4.1, 6.3). Dữ liệu giả lập."""
import numpy as np
import pandas as pd
import pytest

from src import preprocess
from src.config import load_config
from src.data import MONEY_COLS
from src.preprocess import add_derived_features, build_preprocessor, clean, signed_log

from conftest import make_credit


# ------------------------------------------------------------------ clean

def test_clean_doi_ma_education_va_marriage():
    df = make_credit(8)
    df["EDUCATION"] = [0, 1, 2, 3, 4, 5, 6, 2]
    df["MARRIAGE"] = [0, 1, 2, 3, 0, 1, 2, 3]
    df["AGE"] = np.arange(8) + 30  # tránh trùng
    out = clean(df)
    assert out["EDUCATION"].tolist() == [5, 1, 2, 3, 4, 5, 5, 2]  # 4 = khác, {0,5,6} = không rõ
    assert out["MARRIAGE"].tolist() == [3, 1, 2, 3, 3, 1, 2, 3]


def test_clean_mac_dinh_giu_dong_trung():
    df = make_credit(6)
    df.loc[3] = df.loc[1]
    assert load_config()["drop_duplicates"] is False
    for out in (clean(df), clean(df, drop_duplicates=False)):
        assert list(out.index) == list(range(6))


def test_clean_doc_co_drop_duplicates_tu_config(monkeypatch):
    df = make_credit(6)
    df.loc[3] = df.loc[1]
    monkeypatch.setattr(preprocess, "load_config", lambda: {"drop_duplicates": True})
    assert len(clean(df)) == 5
    assert len(clean(df, drop_duplicates=False)) == 6  # tham số ghi đè config


def test_clean_loai_trung_giu_ban_dau_va_giu_nhan_index():
    df = make_credit(6)
    df.loc[3] = df.loc[1]  # dòng 3 trùng hoàn toàn dòng 1
    out = clean(df, drop_duplicates=True)
    assert len(out) == 5
    assert list(out.index) == [0, 1, 2, 4, 5]  # không reset index, giữ bản đầu (1)


def test_clean_doi_ma_roi_moi_loai_trung():
    # hai dòng chỉ khác EDUCATION 5 vs 6 -> sau đổi mã cùng thành 5 thì trùng -> bị loại
    df = make_credit(3)
    df.loc[1] = df.loc[0]
    df.loc[0, "EDUCATION"], df.loc[1, "EDUCATION"] = 5, 6
    out = clean(df, drop_duplicates=True)
    assert len(out) == 2 and list(out.index) == [0, 2]


@pytest.mark.parametrize("drop", [False, True])
def test_clean_khong_sua_input_va_luy_dang(drop):
    df = make_credit(50)
    df.loc[0, "EDUCATION"] = 6
    df.loc[3] = df.loc[2]
    df.loc[1, "MARRIAGE"] = 0
    goc = df.copy()
    out = clean(df, drop_duplicates=drop)
    pd.testing.assert_frame_equal(df, goc)
    pd.testing.assert_frame_equal(clean(out, drop_duplicates=drop), out)


# ------------------------------------------------------------------ signed_log

def test_signed_log_gia_tri_tay_va_dau():
    assert signed_log(0.0) == 0.0
    assert signed_log(np.e - 1) == pytest.approx(1.0)
    assert signed_log(-(np.e - 1)) == pytest.approx(-1.0)  # hàm lẻ


def test_signed_log_don_dieu_tang_ke_ca_am():
    x = np.linspace(-1e6, 1e6, 2001)
    y = signed_log(x)
    assert np.all(np.diff(y) > 0)
    assert np.all(np.isfinite(y))


# ------------------------------------------------------------------ build_preprocessor

def prep_df(n=200, seed=0):
    return add_derived_features(clean(make_credit(n, seed)))


def feature_names(pre):
    return list(pre.named_steps["columns"].get_feature_names_out())


@pytest.mark.parametrize("use_derived,dim", [(True, 52), (False, 48)])
def test_preprocessor_so_chieu_dau_ra(use_derived, dim):
    df = prep_df()
    X = build_preprocessor(use_derived).fit_transform(df)
    assert X.shape == (len(df), dim)
    assert np.isfinite(X).all()


def test_preprocessor_khong_derived_khong_can_cot_dan_xuat():
    df = clean(make_credit(100))  # chưa add_derived_features
    X = build_preprocessor(use_derived=False).fit_transform(df)
    assert X.shape[1] == 48


def test_preprocessor_ten_cot_va_thu_tu():
    pre = build_preprocessor().fit(prep_df())
    names = feature_names(pre)
    assert len(names) == 52 and len(set(names)) == 52
    assert names[:10] == ["SEX_1", "SEX_2", "EDUCATION_1", "EDUCATION_2", "EDUCATION_3", "EDUCATION_4",
                          "EDUCATION_5", "MARRIAGE_1", "MARRIAGE_2", "MARRIAGE_3"]
    assert names[10:23] == MONEY_COLS
    assert names[23] == "AGE"
    assert names[24:27] == ["PAY_1_-2", "PAY_1_-1", "PAY_1_0"]
    assert names[42:48] == [f"PAY_{i}_late" for i in range(1, 7)]
    assert names[-4:] == ["UTIL_RATIO", "PAY_RATIO", "N_LATE", "LATE_TREND"]


def test_preprocessor_scale_cot_lien_tuc_giu_nguyen_cot_0_1():
    pre = build_preprocessor()
    X = pd.DataFrame(pre.fit_transform(prep_df()), columns=feature_names(pre))
    onehot = [n for n in X if n.startswith(("SEX_", "EDUCATION_", "MARRIAGE_")) or n.endswith(("_-2", "_-1", "_0"))]
    assert len(onehot) == 28
    assert list(X.columns[pre.named_steps["scaler"].binary_]) == onehot  # đúng 28 cột 0/1, không hơn không kém
    assert set(np.unique(X[onehot])) == {0.0, 1.0}
    np.testing.assert_allclose(X.drop(columns=onehot).mean(), 0, atol=1e-8)
    np.testing.assert_allclose(X.drop(columns=onehot).std(ddof=0), 1, atol=1e-8)


def test_preprocessor_tach_pay_thanh_trang_thai_va_so_thang_tre():
    df = prep_df(60)
    df.loc[df.index[:5], "PAY_1"] = [-2, -1, 0, 1, 3]
    pre = build_preprocessor().fit(df)
    enc = pd.DataFrame(pre.named_steps["columns"].transform(df), columns=feature_names(pre))  # trước khi scale
    got = enc.loc[:4, ["PAY_1_-2", "PAY_1_-1", "PAY_1_0", "PAY_1_late"]].to_numpy()
    np.testing.assert_array_equal(got, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 3]])


def test_preprocessor_doi_val_khong_doi_tham_so_va_train():
    tr, va = prep_df(200, 0), prep_df(80, 1)
    va2 = va.copy()
    va2["BILL_AMT1"] += 1e7
    va2["AGE"] += 50
    p1, p2 = build_preprocessor().fit(tr), build_preprocessor().fit(tr)
    p2.transform(va2)  # val chỉ transform
    np.testing.assert_allclose(p1.named_steps["scaler"].mean_, p2.named_steps["scaler"].mean_)
    np.testing.assert_allclose(p1.named_steps["scaler"].scale_, p2.named_steps["scaler"].scale_)
    np.testing.assert_allclose(p1.transform(tr), p2.transform(tr))


def test_preprocessor_val_dung_thong_ke_train_khong_phai_val():
    tr, va = prep_df(200, 0), prep_df(150, 1)
    va["LIMIT_BAL"] = va["LIMIT_BAL"] * 5  # lệch hẳn so với train
    pre = build_preprocessor().fit(tr)
    Xv = pre.transform(va)
    assert not np.allclose(Xv, build_preprocessor().fit_transform(va))
    # tính tay cột LIMIT_BAL: (signed_log(x) - mean_train) / std_train
    j = feature_names(pre).index("LIMIT_BAL")
    s = signed_log(tr["LIMIT_BAL"].to_numpy())
    expect = (signed_log(va["LIMIT_BAL"].to_numpy()) - s.mean()) / s.std()
    np.testing.assert_allclose(Xv[:, j], expect)
    assert Xv[:, j].mean() > 0.5  # val không có trung bình 0


def test_preprocessor_log_don_dieu_cho_cot_tien_ke_ca_am():
    df = prep_df(100)
    df["BILL_AMT1"] = np.linspace(-1e5, 1e6, len(df))
    pre = build_preprocessor().fit(df)
    x = pre.transform(df)[:, feature_names(pre).index("BILL_AMT1")]
    assert np.all(np.diff(x) > 0)  # tăng chặt theo giá trị gốc, gồm đoạn âm
    assert np.isfinite(x).all()


def test_preprocessor_nhan_la_o_val_thanh_vector_0_khong_loi():
    tr, va = prep_df(120, 0), prep_df(30, 1)
    va["EDUCATION"] = 9  # mức chưa gặp ở train
    pre = build_preprocessor().fit(tr)
    X = pre.transform(va)
    assert np.isfinite(X).all()
    cols = [i for i, n in enumerate(feature_names(pre)) if n.startswith("EDUCATION_")]
    np.testing.assert_array_equal(X[:, cols], 0)
