"""Hàm dùng chung: bảng giả lập đúng lược đồ UCI (sau load_raw + clean)."""
import numpy as np
import pandas as pd


def make_credit(n=300, seed=0):
    """DataFrame giả lập 23 cột đặc trưng + 'default'; giá trị hợp lệ như sau clean()."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "LIMIT_BAL": rng.integers(1, 30, n) * 10000.0,
            "SEX": rng.integers(1, 3, n),
            "EDUCATION": rng.integers(1, 5, n),
            "MARRIAGE": rng.integers(1, 4, n),
            "AGE": rng.integers(21, 70, n),
        }
    )
    for i in range(1, 7):
        df[f"PAY_{i}"] = rng.integers(-2, 4, n)
    for i in range(1, 7):
        df[f"BILL_AMT{i}"] = rng.normal(40000, 60000, n).round()
    for i in range(1, 7):
        df[f"PAY_AMT{i}"] = rng.exponential(5000, n).round()
    df["default"] = (rng.random(n) < 0.25).astype(int)
    return df
