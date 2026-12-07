"""Dataset ingestion: synthetic demo generator + optional public dataset fetch.

The synthetic generator produces clearly-labelled SYNTHETIC data with a known
generative process so the pipeline can be demonstrated without real borrower
data. It is deterministic given a seed. The UCI "Default of Credit Card
Clients" fetcher is optional and requires network access; the project runs
fully without it via upload or synthetic data.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

UCI_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
UCI_LICENSE_NOTE = (
    "UCI Machine Learning Repository dataset 'Default of Credit Card Clients' "
    "(Yeh & Lien, 2009). Subject to UCI repository terms; verify current terms "
    "at the source URL before redistribution. Credit-card default data — NOT "
    "loan-origination data; results do not directly generalise to loan default."
)


def dataset_fingerprint(df: pd.DataFrame) -> str:
    """Stable SHA-256 fingerprint of dataframe shape + sampled values."""
    h = hashlib.sha256()
    h.update(f"{df.shape}".encode())
    sample = df.head(100).astype(str).to_csv(index=False)
    h.update(sample.encode())
    return h.hexdigest()[:16]


def generate_synthetic_credit_data(
    n_rows: int = 3000, seed: int = 42, default_rate_target: float = 0.22
) -> pd.DataFrame:
    """Generate deterministic synthetic credit-card-style records.

    Columns mirror the UCI credit-card schema (credit limit, repayment-status
    history, bill/payment amounts) plus income/debt fields so DTI and
    utilization features are computable. ALL VALUES ARE SYNTHETIC.
    """
    rng = np.random.default_rng(seed)
    # Latent risk drives both behaviour and the default label (known process).
    latent = rng.normal(0, 1, n_rows)
    income = np.clip(rng.lognormal(mean=10.5, sigma=0.55, size=n_rows), 5000, 500000)
    credit_limit = np.clip(income * rng.uniform(0.15, 0.6, n_rows), 1000, 200000)
    monthly_debt = np.clip(income * rng.uniform(0.02, 0.35, n_rows) * (1 + 0.4 * np.clip(latent, -1, 2)), 0, None)
    revolving = np.clip(credit_limit * rng.beta(2, 3, n_rows) * (1 + 0.3 * np.clip(latent, 0, 2)), 0, credit_limit * 1.2)

    # Delinquency history: higher latent risk -> more severe statuses.
    delinq = np.zeros((n_rows, 7), dtype=int)
    for j in range(7):
        p_late = 1 / (1 + np.exp(-(latent * 0.9 - 1.2 + (0.15 * (6 - j)))))
        late = rng.random(n_rows) < p_late
        severe = rng.random(n_rows) < (p_late * 0.35)
        delinq[:, j] = np.where(severe, rng.integers(2, 5, n_rows), np.where(late, 1, 0))

    bill = np.zeros((n_rows, 6))
    pay = np.zeros((n_rows, 6))
    for j in range(6):
        bill[:, j] = np.clip(revolving * rng.uniform(0.6, 1.1, n_rows) + rng.normal(0, 200, n_rows), 0, None)
        pay_rate = np.clip(0.95 - 0.25 * np.clip(latent, -1, 2) + rng.normal(0, 0.15, n_rows), 0.05, 1.2)
        pay[:, j] = bill[:, j] * pay_rate

    # Default label from latent risk + behaviour (logistic process).
    score = -1.4 + 0.85 * latent + 0.35 * delinq[:, :3].mean(axis=1) \
        + 0.8 * (revolving / np.maximum(credit_limit, 1)) + 0.5 * (monthly_debt / np.maximum(income, 1)) * 3
    p_default = 1 / (1 + np.exp(-score))
    # Calibrate intercept roughly toward target rate.
    p_default = np.clip(p_default * (default_rate_target / max(p_default.mean(), 1e-6)), 0.01, 0.95)
    target = (rng.random(n_rows) < p_default).astype(int)

    data: dict[str, np.ndarray] = {
        "record_id": [f"SYN-{i:06d}" for i in range(n_rows)],
        "income": income.round(2),
        "monthly_debt": monthly_debt.round(2),
        "credit_limit": credit_limit.round(2),
        "revolving_balance": revolving.round(2),
    }
    for j in range(7):
        data[f"delinq_{j}"] = delinq[:, j]
    for j in range(6):
        data[f"bill_amt_{j+1}"] = bill[:, j].round(2)
        data[f"pay_amt_{j+1}"] = pay[:, j].round(2)
    data["target"] = target
    return pd.DataFrame(data)


def save_synthetic_sample(path: Path, n_rows: int = 3000, seed: int = 42) -> Path:
    df = generate_synthetic_credit_data(n_rows=n_rows, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_csv_bytes(raw: bytes, filename: str = "upload.csv") -> pd.DataFrame:
    """Parse uploaded CSV bytes safely."""
    if not filename.lower().endswith(".csv"):
        raise ValueError("Only .csv files are accepted.")
    try:
        return pd.read_csv(io.BytesIO(raw))
    except Exception as exc:  # noqa: BLE001 - surface a safe message
        raise ValueError(f"Could not parse CSV file: {exc}") from exc


UCI_METADATA: dict = {
    "name": "Default of Credit Card Clients",
    "source": "UCI Machine Learning Repository, dataset 350",
    "url": "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients",
    "download_url": "https://archive.ics.uci.edu/static/public/350/"
                    "default+of+credit+card+clients.zip",
    "authors": "I-Cheng Yeh and Che-hui Lien (2009)",
    "records": 30000,
    "population": "Credit-card clients in Taiwan",
    "collection_period": "April-September 2005",
    "target": "default payment next month (1 = default)",
    "license_note": (
        "Distributed by UCI for research and educational use. Verify current terms "
        "at the source URL before redistribution. FinTrust does not bundle this data."
    ),
    "format": "Excel (.xls) inside a ZIP archive",
    "limitations": (
        "Credit-card repayment behaviour, NOT loan-origination data. No income, "
        "employment, loan amount, term or interest rate. Single institution, "
        "single country, 2005 vintage. Results do not directly generalise to "
        "loan default."
    ),
}

#: Sheet row that carries the real header (row 0 is a title row: nan, X1..X23).
UCI_EXCEL_HEADER_ROW = 1


def load_uci_workbook(path: Path) -> pd.DataFrame:
    """Load the UCI credit-card workbook (.xls / .xlsx) with correct header handling.

    The published file has a title row above the real header, so a naive
    ``pd.read_excel`` returns columns named ``X1..X23`` and treats the header as
    data. This reads with ``header=UCI_EXCEL_HEADER_ROW`` and validates the shape.
    """
    engine = "openpyxl" if path.suffix.lower() in {".xlsx", ".xlsm"} else "xlrd"
    df = pd.read_excel(path, header=UCI_EXCEL_HEADER_ROW, engine=engine)
    df.columns = [str(c).strip() for c in df.columns]
    expected = {"LIMIT_BAL", "PAY_0", "BILL_AMT1", "PAY_AMT1", "default payment next month"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(
            "Workbook does not look like the UCI credit-card dataset; missing "
            f"columns: {sorted(missing)}. Found: {list(df.columns)[:8]}..."
        )
    return df


def _extract_member(archive_path: Path, dest_dir: Path) -> Path:
    """Extract the first Excel/CSV member of a ZIP archive into dest_dir."""
    import zipfile

    with zipfile.ZipFile(archive_path) as zf:
        candidates = [
            n for n in zf.namelist()
            if n.lower().endswith((".xls", ".xlsx", ".csv")) and not n.startswith("__MACOSX")
        ]
        if not candidates:
            raise RuntimeError("Archive contains no Excel or CSV file.")
        member = candidates[0]
        zf.extract(member, dest_dir)
        return dest_dir / member


def fetch_uci_dataset(dest: Path, force: bool = False) -> Path:
    """Download and unpack the UCI credit-card dataset (network required).

    Returns the path to the extracted workbook. Raises RuntimeError with an
    actionable message when the network or source is unavailable — it never
    substitutes synthetic data for the real dataset.
    """
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        return dest

    zip_path = dest.parent / "uci_credit_default.zip"
    try:
        urllib.request.urlretrieve(UCI_METADATA["download_url"], zip_path)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Could not download the UCI dataset (network unavailable or source "
            "changed). Download it manually from "
            f"{UCI_METADATA['url']} and upload the .xls file via Dataset Studio."
        ) from exc

    try:
        extracted = _extract_member(zip_path, dest.parent)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Downloaded archive could not be unpacked: {exc}") from exc

    if extracted.suffix.lower() in {".xls", ".xlsx"}:
        # Normalise the name so callers have a predictable target.
        if extracted != dest:
            extracted.replace(dest)
        return dest
    return extracted


def load_historical_dataframe(path: Path) -> tuple[pd.DataFrame, dict]:
    """Load a historical credit dataset from .xls/.xlsx/.csv and return (df, provenance).

    Provenance is attached to training manifests so synthetic and genuine
    historical runs can never be confused in reports.
    """
    suffix = path.suffix.lower()
    if suffix in {".xls", ".xlsx", ".xlsm"}:
        df = load_uci_workbook(path)
        provenance = {
            "origin": "historical_public",
            "dataset": UCI_METADATA["name"],
            "is_synthetic": False,
            "source": UCI_METADATA["source"],
            "url": UCI_METADATA["url"],
            "target": UCI_METADATA["target"],
            "license_note": UCI_METADATA["license_note"],
            "limitations": UCI_METADATA["limitations"],
            "format": suffix.lstrip("."),
        }
        return df, provenance
    if suffix == ".csv":
        df = pd.read_csv(path)
        provenance = {
            "origin": "historical_public",
            "dataset": path.name,
            "is_synthetic": False,
            "source": "local CSV",
            "limitations": "Provenance not verified for a locally supplied CSV.",
            "format": "csv",
        }
        return df, provenance
    raise ValueError(f"Unsupported historical data file type: {suffix}")
