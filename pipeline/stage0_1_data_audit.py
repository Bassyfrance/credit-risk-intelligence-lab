"""Portable presentation of the original notebook input cell; research only."""
if __name__ != "__main__":
    raise RuntimeError("Run explicitly as a script in an isolated research workspace.")
import argparse
from pathlib import Path
parser = argparse.ArgumentParser(description="Historical research pipeline source")
parser.add_argument("--root", type=Path, required=True)

# ============================================================
# CR0.1 — DATA ACQUISITION AND INITIAL INTEGRITY AUDIT
# Credit Risk Intelligence Lab v1
# ============================================================


from pathlib import Path

import pandas as pd
import requests
import hashlib
import zipfile
import json


# ------------------------------------------------------------
# 1. Project configuration
# ------------------------------------------------------------

ROOT = parser.parse_args().root.resolve()
if ROOT.is_relative_to(Path(__file__).resolve().parent.parent):
    raise RuntimeError("Use a separate research reproduction directory, outside the repository.")


RAW_DIR = ROOT / "data" / "raw"
AUDIT_DIR = ROOT / "reports" / "stage0"

RAW_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

URL = (
    "https://archive.ics.uci.edu/static/public/350/"
    "default%2Bof%2Bcredit%2Bcard%2Bclients.zip"
)

ZIP_PATH = RAW_DIR / "uci_credit_card_default.zip"
XLS_PATH = RAW_DIR / "default of credit card clients.xls"

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()

print("=" * 75)
print("CR0.1 — DATA ACQUISITION AND INTEGRITY AUDIT")
print("=" * 75)

# ------------------------------------------------------------
# 2. Acquire original dataset
# ------------------------------------------------------------

if not XLS_PATH.exists():

    if not ZIP_PATH.exists():

        print("\nDownloading dataset from official UCI repository...")

        response = requests.get(URL, timeout=120)
        response.raise_for_status()

        temporary_path = ZIP_PATH.with_suffix(".partial")
        temporary_path.write_bytes(response.content)

        require(
            zipfile.is_zipfile(temporary_path),
            "Downloaded file is not a valid ZIP archive."
        )

        temporary_path.rename(ZIP_PATH)

        print("PASS: Dataset archive downloaded.")

    else:
        print("PASS: Existing dataset archive located.")

    with zipfile.ZipFile(ZIP_PATH) as archive:

        require(
            archive.testzip() is None,
            "Dataset archive integrity check failed."
        )

        members = [
            name for name in archive.namelist()
            if Path(name).name.lower() == XLS_PATH.name.lower()
        ]

        require(
            len(members) == 1,
            "Expected original spreadsheet not found exactly once."
        )

        XLS_PATH.write_bytes(archive.read(members[0]))

    print("PASS: Original spreadsheet extracted.")

else:
    print("PASS: Existing original spreadsheet located.")

# ------------------------------------------------------------
# 3. Source fingerprint
# ------------------------------------------------------------

raw_fingerprint = sha256_file(XLS_PATH)

print("\nSOURCE PROVENANCE")
print("-" * 75)

print("Source: UCI Machine Learning Repository")
print("Dataset DOI: 10.24432/C55S3H")
print("License: CC BY 4.0")
print("File:", XLS_PATH.name)
print("SHA-256:", raw_fingerprint)
print("Size (MB):", round(XLS_PATH.stat().st_size / 1024**2, 4))

# ------------------------------------------------------------
# 4. Read and verify dataset schema
# ------------------------------------------------------------

df = pd.read_excel(
    XLS_PATH,
    header=1,
    engine="xlrd"
)

df.columns = df.columns.astype(str).str.strip()

EXPECTED_COLUMNS = [
    "ID",
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
    "default payment next month"
]

require(
    list(df.columns) == EXPECTED_COLUMNS,
    "Unexpected source column names or column order."
)

require(
    df.shape == (30000, 25),
    f"Unexpected dataset dimensions: {df.shape}"
)

require(
    df["ID"].notna().all(),
    "Missing client identifiers."
)

require(
    df["ID"].is_unique,
    "Duplicate client identifiers."
)

TARGET = "default payment next month"

require(
    df[TARGET].notna().all(),
    "Missing target values."
)

require(
    set(df[TARGET].unique()) == {0, 1},
    "Unexpected target encoding."
)

print("\nDATASET INTEGRITY")
print("-" * 75)

print("PASS: Expected dataset dimensions.")
print("PASS: Expected 25 source columns.")
print("PASS: Unique client identifiers.")
print("PASS: Binary target encoding.")

print("Rows:", len(df))
print("Total columns:", len(df.columns))
print("Predictor columns:", 23)
print("Missing cells:", int(df.isna().sum().sum()))
print("Duplicate full rows:", int(df.duplicated().sum()))

# ------------------------------------------------------------
# 5. Target distribution
# ------------------------------------------------------------

target_summary = (
    df[TARGET]
    .value_counts()
    .sort_index()
    .rename("count")
    .to_frame()
)

target_summary["percentage"] = (
    target_summary["count"] / len(df) * 100
).round(4)

print("\nTARGET DISTRIBUTION")
print("-" * 75)

print(target_summary.to_string(index=False))

# ------------------------------------------------------------
# 6. Categorical code audit
# ------------------------------------------------------------

PAY_COLUMNS = [
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6"
]

CATEGORICAL_COLUMNS = [
    "SEX", "EDUCATION", "MARRIAGE"
] + PAY_COLUMNS

code_counts = {}

print("\nCATEGORICAL CODE AUDIT")
print("-" * 75)

for col in CATEGORICAL_COLUMNS:

    counts = df[col].value_counts(
        dropna=False
    ).sort_index()

    print(f"\n{col}")
    print(counts.to_string())

    code_counts[col] = {
        str(code): int(count)
        for code, count in counts.items()
    }

# ------------------------------------------------------------
# 7. Financial variable audit
# ------------------------------------------------------------

FINANCIAL_COLUMNS = (
    ["LIMIT_BAL"]
    + [f"BILL_AMT{i}" for i in range(1, 7)]
    + [f"PAY_AMT{i}" for i in range(1, 7)]
)

financial_audit = pd.DataFrame({

    "minimum": df[FINANCIAL_COLUMNS].min(),

    "maximum": df[FINANCIAL_COLUMNS].max(),

    "median": df[FINANCIAL_COLUMNS].median(),

    "negative_count": (
        df[FINANCIAL_COLUMNS] < 0
    ).sum(),

    "zero_count": (
        df[FINANCIAL_COLUMNS] == 0
    ).sum(),

    "missing_count": (
        df[FINANCIAL_COLUMNS].isna()
    ).sum()

})

print("\nFINANCIAL VARIABLE AUDIT")
print("-" * 75)

print(financial_audit.to_string(index=False))

# ------------------------------------------------------------
# 8. Save aggregate audit evidence
# ------------------------------------------------------------

audit = {
    "project": "Credit Risk Intelligence Lab",
    "stage": "CR0.1",
    "dataset": "Default of Credit Card Clients",
    "source_doi": "10.24432/C55S3H",
    "license": "CC BY 4.0",
    "raw_filename": XLS_PATH.name,
    "raw_sha256": raw_fingerprint,
    "rows": int(len(df)),
    "columns": int(len(df.columns)),
    "unique_ids": bool(df["ID"].is_unique),
    "missing_cells": int(df.isna().sum().sum()),
    "duplicate_full_rows": int(df.duplicated().sum()),
    "target_counts": {
        str(k): int(v)
        for k, v in df[TARGET].value_counts().items()
    },
    "categorical_code_counts": code_counts,
    "model_training": False,
    "feature_engineering": False,
    "data_cleaning": False,
    "dataset_partitioned": False
}

audit_path = AUDIT_DIR / "cr0_1_integrity_audit.json"

audit_path.write_text(
    json.dumps(audit, indent=2),
    encoding="utf-8"
)

financial_audit.to_csv(
    AUDIT_DIR / "financial_variable_audit.csv"
)

target_summary.to_csv(
    AUDIT_DIR / "target_distribution.csv"
)

require(
    sha256_file(XLS_PATH) == raw_fingerprint,
    "Original source file has changed."
)

print("\n" + "=" * 75)
print("CR0.1 — INITIAL INTEGRITY AUDIT PASSED")
print("=" * 75)

print("Raw dataset fingerprint: VERIFIED")
print("Source schema: VERIFIED")
print("Client identifiers: VERIFIED")
print("Target encoding: VERIFIED")
print("Aggregate audit reports: SAVED")
print("Original source modified: NO")
print("Data cleaning: NO")
print("Feature engineering: NO")
print("Model training: NO")
print("Dataset partitioned: NO")

print("\nNEXT: CR0.2 — Audit interpretation and feature policy.")