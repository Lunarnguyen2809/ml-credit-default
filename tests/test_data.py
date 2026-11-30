"""Test cho src/data.py. Không có engine ghi .xls nên monkeypatch pd.read_excel (CI không có data/)."""
import pandas as pd
import pytest

import src.data as data
from src.data import label_distribution, load_raw, summarize


def raw_like():
    """Bảng như pd.read_excel(header=1) trả về: có ID, PAY_0, tên nhãn gốc UCI."""
    cols = ["ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", "PAY_0"]
    cols += [f"PAY_{i}" for i in range(2, 7)]
    cols += [f"BILL_AMT{i}" for i in range(1, 7)] + [f"PAY_AMT{i}" for i in range(1, 7)]
    cols += ["default payment next month"]
    return pd.DataFrame([[1] * len(cols), [2] * len(cols)], columns=cols)


def test_load_raw_doi_ten_bo_id_va_doc_header_1(tmp_path, monkeypatch):
    f = tmp_path / "x.xls"
    f.write_bytes(b"")  # chỉ cần tồn tại
    seen = {}

    def fake_read_excel(path, header=None, **kw):
        seen["header"] = header
        return raw_like()

    monkeypatch.setattr(data.pd, "read_excel", fake_read_excel)
    df = load_raw(f)
    assert seen["header"] == 1  # dòng tiêu đề kép
    assert "ID" not in df.columns
    assert "PAY_0" not in df.columns and "PAY_1" in df.columns
    assert "default payment next month" not in df.columns and "default" in df.columns
    assert len(df) == 2
    assert df.shape[1] == 24  # 23 đặc trưng + nhãn
    for c in data.PAY_STATUS + data.BILL_AMT + data.PAY_AMT + ["default"]:
        assert c in df.columns


def test_load_raw_thieu_file_bao_loi_ro_rang(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path / "khong_co.xls")


def test_hang_so_khoi_cot():
    assert len(data.MONEY_COLS) == 13
    assert data.PAY_STATUS[0] == "PAY_1" and len(data.PAY_STATUS) == 6
    assert set(data.MONEY_COLS).isdisjoint(data.PAY_STATUS)


def test_summarize_va_label_distribution():
    df = pd.DataFrame({"a": [1, 2, 2, None], "default": [0, 0, 0, 1]})
    s = summarize(df)
    assert s.loc["a", "n_missing"] == 1 and s.loc["a", "n_unique"] == 2
    assert s.loc["a", "min"] == 1 and s.loc["a", "max"] == 2
    d = label_distribution(df)
    assert list(d["count"]) == [3, 1]
    assert d["ratio"].sum() == pytest.approx(1.0)
    assert d.loc[1, "ratio"] == pytest.approx(0.25)
