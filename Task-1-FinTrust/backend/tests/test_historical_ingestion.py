"""Offline tests for historical-dataset ingestion (no network required).

These pin the Excel behaviour that cost real debugging time: the UCI workbook
carries a title row above the real header, so a naive ``pd.read_excel`` yields
``X1..X23`` and treats the header as data.
"""
from __future__ import annotations

import pandas as pd
import pytest

from app.ml.data_ingestion import (
    UCI_EXCEL_HEADER_ROW, UCI_METADATA, load_historical_dataframe, load_uci_workbook,
)

REAL_COLUMNS = [
    "ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    "default payment next month",
]


def _write_uci_fixture(path, n=60):
    """Write a small workbook that mimics the published UCI layout (title row + header)."""
    rows = []
    for i in range(n):
        row = {c: 1 for c in REAL_COLUMNS}
        row["ID"] = 1000 + i
        row["LIMIT_BAL"] = 20000 + i * 500
        row["AGE"] = 25 + (i % 30)
        row["PAY_0"] = (i % 4) - 1          # -1..2, includes 'no consumption' codes
        row["BILL_AMT1"] = 5000 + i * 100
        row["PAY_AMT1"] = 200 + i * 10
        row["default payment next month"] = 1 if i % 5 == 0 else 0
        rows.append(row)
    df = pd.DataFrame(rows, columns=REAL_COLUMNS)

    # Reproduce the published file: a junk title row above the real header.
    title = [f"X{i + 1}" for i in range(len(REAL_COLUMNS))]
    header = list(REAL_COLUMNS)
    data = [title, header] + df.values.tolist()
    frame = pd.DataFrame(data, columns=range(len(REAL_COLUMNS)))
    frame.to_excel(path, index=False, header=False)
    return df


@pytest.fixture()
def uci_workbook(tmp_path):
    path = tmp_path / "uci_fixture.xlsx"
    expected = _write_uci_fixture(path)
    return path, expected


def test_header_row_constant_is_one():
    assert UCI_EXCEL_HEADER_ROW == 1


def test_loads_with_real_header_not_x_columns(uci_workbook):
    path, expected = uci_workbook
    df = load_uci_workbook(path)
    assert list(df.columns) == REAL_COLUMNS
    assert not any(str(c).startswith("X") and str(c)[1:].isdigit() for c in df.columns)
    assert len(df) == len(expected)


def test_naive_read_would_have_given_x_columns(uci_workbook):
    """Documents the trap: default read_excel produces X1..X23."""
    path, _ = uci_workbook
    naive = pd.read_excel(path)
    assert any(str(c).startswith("X") for c in naive.columns)


def test_rejects_wrong_workbook(tmp_path):
    path = tmp_path / "not_uci.xlsx"
    pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_excel(path, index=False)
    with pytest.raises(ValueError, match="does not look like the UCI"):
        load_uci_workbook(path)


def test_historical_loader_reports_provenance(uci_workbook):
    path, _ = uci_workbook
    df, prov = load_historical_dataframe(path)
    assert prov["origin"] == "historical_public"
    assert prov["is_synthetic"] is False
    assert prov["dataset"] == UCI_METADATA["name"]
    assert len(df) > 0


def test_metadata_warns_credit_card_is_not_loan_data():
    limitations = UCI_METADATA["limitations"].lower()
    assert "not loan-origination" in limitations or "not" in limitations
    assert "credit-card" in limitations


def test_csv_path_is_also_historical(tmp_path):
    path = tmp_path / "other.csv"
    pd.DataFrame({"credit_limit": [1, 2], "target": [0, 1]}).to_csv(path, index=False)
    df, prov = load_historical_dataframe(path)
    assert prov["origin"] == "historical_public"
    assert prov["is_synthetic"] is False


def test_unsupported_type_raises(tmp_path):
    path = tmp_path / "data.parquet"
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match="Unsupported"):
        load_historical_dataframe(path)
