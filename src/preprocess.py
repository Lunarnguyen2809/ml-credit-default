"""Tiền xử lý (mục 4.1 và 2.5 trong kế hoạch).

Thứ tự: làm sạch -> đặc trưng dẫn xuất -> chia dữ liệu -> (fit trên train) mã hóa, log, scale
-> tăng cường dữ liệu (chỉ trên train, bên trong từng fold CV).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import DATA_DIR, load_config
from src.data import BILL_AMT, DERIVED_COLS, MONEY_COLS, PAY_STATUS, PROFILE_CAT


EDU_UNKNOWN = 5  # EDUCATION 0, 5, 6: mã không có trong mô tả dữ liệu -> "không rõ"


def clean(df: pd.DataFrame, drop_duplicates: bool | None = None) -> pd.DataFrame:
    """Làm sạch (#4, sửa theo nhận xét của thầy ở #56); trả về bản sao, không sửa df đầu vào.

    - EDUCATION: 0, 5, 6 (mã không có trong mô tả dữ liệu) -> 5 = "không rõ"; mã 4 = "khác" giữ riêng
    - MARRIAGE: gộp 0 vào 3 ("khác")
    - bản ghi trùng hoàn toàn: mặc định GIỮ. Dữ liệu không có mã khách hàng, và phần lớn dòng trùng là
      khách có mọi sao kê bằng 0, nên hai dòng giống hệt nhau không chứng tỏ là cùng một người.
      `drop_duplicates=True` loại chúng (giữ bản đầu tiên) để so sánh; `None` đọc cờ
      `drop_duplicates` trong configs/experiment.yaml.

    In ra số mẫu bị đổi mã (theo từng giá trị gốc) và số dòng trùng.

    Đổi mã TRƯỚC, xét trùng SAU, vì đổi mã có thể làm các dòng chỉ khác nhau ở mã hiếm (vd EDUCATION
    5 và 6) thành giống hệt nhau. Hàm lũy đẳng: clean(clean(df)) == clean(df).

    index KHÔNG reset (nếu loại trùng thì có lỗ hổng); bước chia dữ liệu (#6) phải lưu nhãn `.index`
    và truy cập bằng `.loc`, không dùng vị trí `.iloc`.
    """
    if drop_duplicates is None:
        drop_duplicates = load_config()["drop_duplicates"]
    out = df.copy()

    for col, old_vals, new_val in (("EDUCATION", (0, 6), EDU_UNKNOWN), ("MARRIAGE", (0,), 3)):
        for v in old_vals:
            n = int((out[col] == v).sum())
            print(f"{col} = {v} -> {new_val}: {n} mẫu")
        out[col] = out[col].replace(list(old_vals), new_val)

    n_dup = int(out.duplicated(keep="first").sum())
    if drop_duplicates:
        out = out.drop_duplicates(keep="first")
        print(f"Loại bản ghi trùng hoàn toàn: {n_dup} dòng (còn {len(out)})")
    else:
        print(f"Bản ghi trùng hoàn toàn: {n_dup} dòng, giữ nguyên (tổng {len(out)})")
    return out


def negative_bill_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """Tỉ lệ dòng có sao kê âm: BILL_AMT1..6 < 0 theo từng cột, và 'any_of_6'.

    Trả về DataFrame index = tên cột, cột 'count' và 'ratio'.
    """
    neg = df[BILL_AMT] < 0
    neg["any_of_6"] = neg.any(axis=1)
    count = neg.sum()
    return pd.DataFrame({"count": count, "ratio": count / len(df)})


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Thêm 4 đặc trưng dẫn xuất (mục 2.5). Chỉ dùng thông tin trên cùng dòng nên không rò rỉ.

    Trả về bản sao, không sửa df gốc. Hàm luôn thêm đủ 4 cột `DERIVED_COLS`; việc bật/tắt
    đặc trưng dẫn xuất (cờ `use_derived` trong configs/experiment.yaml, K3 ở tỉ lệ 7:3 chạy
    `false`) do `build_preprocessor(use_derived)` / code thí nghiệm quyết định, không nằm ở đây.

    - UTIL_RATIO = BILL_AMT1 / LIMIT_BAL
    - PAY_RATIO = PAY_AMT1 / BILL_AMT2, cắt về [0, 1]; gán 1 khi BILL_AMT2 <= 0
    - N_LATE = số cột PAY_x >= 1
    - LATE_TREND = hệ số góc OLS của số tháng trễ max(PAY_x, 0) theo thời gian (#57: không dùng PAY thô, vì -2/-1/0
      là ba kiểu khách chứ không phải ba bậc), t = 0 (PAY_6, cũ nhất) ... t = 5
      (PAY_1, mới nhất); dương = đang xấu đi. Tính bằng công thức đóng, vector hóa.
    """
    out = df.copy()
    out["UTIL_RATIO"] = out["BILL_AMT1"] / out["LIMIT_BAL"]

    bill2 = out["BILL_AMT2"]
    ratio = (out["PAY_AMT1"] / bill2.where(bill2 > 0)).clip(0, 1)
    out["PAY_RATIO"] = ratio.where(bill2 > 0, 1.0)

    pay = out[PAY_STATUS].to_numpy(dtype=float)  # cột PAY_1..PAY_6 (mới -> cũ)
    out["N_LATE"] = (pay >= 1).sum(axis=1)

    x = np.maximum(pay, 0)[:, ::-1]  # số tháng trễ; đảo thành cũ -> mới: PAY_6 ở t = 0, PAY_1 ở t = 5
    tc = np.arange(x.shape[1], dtype=float)
    tc -= tc.mean()
    out["LATE_TREND"] = (x - x.mean(axis=1, keepdims=True)) @ tc / (tc**2).sum()
    return out


def signed_log(x):
    """sign(x) * log(1 + |x|) – dùng cho các cột tiền lệch phải nặng."""
    return np.sign(x) * np.log1p(np.abs(x))


def make_splits(y: pd.Series, seeds, ratios: dict, strata: pd.Series | None = None) -> dict:
    """Sinh index train/validation có phân tầng cho mọi (tỉ lệ, seed).

    - `ratios`: {tên tỉ lệ: phần validation}, ví dụ {"7:3": 0.3} (lấy từ cfg["splits"]).
    - `strata`: nhãn phân tầng; mặc định phân tầng theo `y`. Mô-đun 2 tầng truyền vào
      (cụm × nhãn).
    - Trả về {(tên tỉ lệ, seed): (train_idx, val_idx)}; idx là **nhãn index của y**
      (np.ndarray), không phải vị trí, nên vẫn đúng khi clean() loại dòng trùng.

    Lưu ý: data/ bị gitignore nên mỗi thành viên tự sinh lại bằng save_splits; cùng seed
    thì ra cùng phân hoạch. Phải sinh SAU clean() (#4) để mọi người dùng cùng tập dòng đã làm sạch.
    """
    if not y.index.is_unique:
        raise ValueError("index của y bị trùng; hãy reset_index/loại trùng trước khi chia")
    if strata is None:
        stratify = y
    else:
        missing = y.index.difference(strata.index)
        if len(missing) > 0:
            raise ValueError(
                f"strata thiếu {len(missing)} nhãn index có trong y (ví dụ {list(missing[:3])})"
            )
        if not strata.index.is_unique:
            raise ValueError("index của strata bị trùng")
        stratify = strata.loc[y.index]  # căn theo index của y, không theo thứ tự dòng
    splits = {}
    for name, ratio in ratios.items():
        for seed in seeds:
            tr, va = train_test_split(
                y.index, test_size=ratio, stratify=stratify, random_state=seed
            )
            splits[(name, seed)] = (np.asarray(tr), np.asarray(va))
    return splits


def _split_path(out_dir, name: str, seed: int) -> Path:
    # tên tỉ lệ "7:3" -> "7-3" vì Windows không cho ':' trong tên file
    return Path(out_dir) / f"split_{name.replace(':', '-')}_seed{seed}.npz"


def save_splits(splits: dict, out_dir=DATA_DIR / "splits") -> None:
    """Lưu mỗi (tỉ lệ, seed) thành 1 file split_<tỉ lệ>_seed<seed>.npz (ví dụ split_7-3_seed0.npz)."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for (name, seed), (tr, va) in splits.items():
        np.savez(_split_path(out_dir, name, seed), train_idx=tr, val_idx=va)


def load_splits(seeds, ratios: dict, in_dir=DATA_DIR / "splits") -> dict:
    """Đọc lại các split đã lưu; trả về cùng định dạng với make_splits."""
    splits = {}
    for name in ratios:
        for seed in seeds:
            with np.load(_split_path(in_dir, name, seed)) as f:
                splits[(name, seed)] = (f["train_idx"], f["val_idx"])
    return splits


PAY_STATES = [-2, -1, 0]  # không dùng thẻ / trả đủ / trả tối thiểu (quay vòng): ba kiểu khách, không phải ba bậc


def months_late(x):
    """Số tháng trễ max(PAY, 0): -2, -1, 0 -> 0; từ 1 trở lên giữ nguyên (phần thật sự có thứ tự của PAY)."""
    return np.maximum(x, 0)


def _late_names(_, names):
    return [f"{n}_late" for n in names]


class ContinuousScaler(StandardScaler):
    """StandardScaler bỏ qua cột 0/1 (#57): cột chỉ chứa 0 và 1 trên train có mean_ = 0, scale_ = 1 nên giữ nguyên.

    Chuẩn hóa cột 0/1 biến giá trị 1 của nhóm có tần suất p thành khoảng sqrt((1-p)/p): nhóm càng hiếm càng bị phóng
    to (EDUCATION = 4, p = 0,4%, thành khoảng 15). `binary_` là mask các cột được giữ nguyên.
    """

    def fit(self, X, y=None, sample_weight=None):
        super().fit(X, y, sample_weight)
        A = np.asarray(X)
        self.binary_ = ((A == 0) | (A == 1)).all(axis=0)
        self.mean_[self.binary_], self.var_[self.binary_], self.scale_[self.binary_] = 0.0, 1.0, 1.0
        return self


def build_preprocessor(use_derived: bool = True) -> Pipeline:
    """Pipeline (imblearn) mã hóa + log + scale (mục 4.1, bước 6-7; sửa ở #57); fit CHỈ trên train.

    Bước 1 "columns", ColumnTransformer (chưa chuẩn hóa):
    - one-hot SEX/EDUCATION/MARRIAGE (2 + 5 + 3 = 10 cột; sau clean() EDUCATION chỉ còn 1..5,
      MARRIAGE 1..3). `handle_unknown="ignore"`: nhãn lạ ở validation thành vector 0, không lỗi.
    - signed_log cho `MONEY_COLS` (13 cột tiền: LIMIT_BAL, BILL_AMT1..6, PAY_AMT1..6); AGE đi thẳng qua
    - mỗi PAY_k tách thành 3 cờ trạng thái `PAY_STATES` (18 cột 0/1, vd "PAY_1_-2"; cả ba bằng 0 nghĩa là đang trễ)
      và số tháng trễ `months_late` (6 cột, vd "PAY_1_late")
    - nếu `use_derived`: `DERIVED_COLS` đi thẳng qua
    Bước 2 "scaler", `ContinuousScaler`: cột liên tục có trung bình 0, độ lệch chuẩn 1 trên train; cột 0/1 giữ nguyên.

    Đầu ra 52 chiều (48 nếu `use_derived=False`; khi đó df đầu vào không cần có cột dẫn xuất).
    Thứ tự cột: one-hot, tiền (log), AGE, cờ PAY, số tháng trễ, [dẫn xuất]. `get_feature_names_out()` của bước 1
    trả về tên cột theo đúng thứ tự, dùng cho PCA loadings.
    """
    transformers = [
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), PROFILE_CAT),
        ("log", FunctionTransformer(signed_log, feature_names_out="one-to-one"), MONEY_COLS),
        ("age", "passthrough", ["AGE"]),
        ("pay_state", OneHotEncoder(categories=[PAY_STATES] * len(PAY_STATUS), handle_unknown="ignore",
                                    sparse_output=False), PAY_STATUS),
        ("pay_late", FunctionTransformer(months_late, feature_names_out=_late_names), PAY_STATUS),
    ]
    if use_derived:
        transformers.append(("derived", "passthrough", DERIVED_COLS))
    # tên cột gốc, không tiền tố "cat__"; không trùng giữa các khối
    column_transformer = ColumnTransformer(transformers, verbose_feature_names_out=False)
    return Pipeline([("columns", column_transformer), ("scaler", ContinuousScaler())])


# Cột rời rạc và mọi mức có thể gặp sau clean() (#59); Naive Bayes hỗn hợp dùng phân phối rời rạc cho các cột này.
# PAY: -2..8 là khoảng có thật trong dữ liệu (mô tả gốc cho tới 9 nhưng không dòng nào có; gặp 9 thì MixedNB.fit báo lỗi
# rõ ràng, khi đó thêm mức vào đây). N_LATE là số đếm 0..6.
DISCRETE_LEVELS = {"SEX": (1, 2), "EDUCATION": (1, 2, 3, 4, 5), "MARRIAGE": (1, 2, 3),
                   **{c: tuple(range(-2, 9)) for c in PAY_STATUS}, "N_LATE": tuple(range(7))}


def build_nb_preprocessor(use_derived: bool = True) -> Pipeline:
    """Tiền xử lý riêng cho `models.MixedNB` (#59); fit CHỈ trên train. Trả về DataFrame có tên cột.

    Khác `build_preprocessor`: cột rời rạc (`DISCRETE_LEVELS`) giữ MÃ GỐC, mỗi biến một cột, không one-hot. Naive Bayes
    nhân xác suất từng cột, nên tách một biến thành nhiều cột 0/1 phụ thuộc nhau là đếm cùng một thông tin nhiều lần.
    Cột liên tục như cũ: tiền qua signed_log, rồi tiền, AGE và UTIL_RATIO, PAY_RATIO, LATE_TREND được chuẩn hóa.
    Đầu ra 27 cột: 10 rời rạc + 17 liên tục (`use_derived=False`: 23 cột = 9 + 14).
    """
    derived = DERIVED_COLS if use_derived else []
    column_transformer = ColumnTransformer([
        ("discrete", "passthrough", PROFILE_CAT + PAY_STATUS + [c for c in derived if c in DISCRETE_LEVELS]),
        ("log", Pipeline([("log", FunctionTransformer(signed_log, feature_names_out="one-to-one")),
                          ("scale", StandardScaler())]), MONEY_COLS),
        ("cont", StandardScaler(), ["AGE"] + [c for c in derived if c not in DISCRETE_LEVELS]),
    ], verbose_feature_names_out=False)
    return Pipeline([("columns", column_transformer.set_output(transform="pandas"))])
