"""Portable presentation of the original notebook input cell; research only."""
if __name__ != "__main__":
    raise RuntimeError("Run explicitly as a script in an isolated research workspace.")
import argparse
from pathlib import Path
parser = argparse.ArgumentParser(description="Historical research pipeline source")
parser.add_argument("--root", type=Path, required=True)

# ============================================================
# CR0.2 — FEATURE policy AND PARTITION INTEGRITY
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np
import hashlib
import json

print("=" * 75)
print("CR0.2 — FEATURE policy AND PARTITION INTEGRITY")
print("=" * 75)

# ------------------------------------------------------------
# 1. Verify original data
# ------------------------------------------------------------

ROOT = parser.parse_args().root.resolve()
if ROOT.is_relative_to(Path(__file__).resolve().parent.parent):
    raise RuntimeError("Use a separate research reproduction directory, outside the repository.")


RAW_PATH = (
    ROOT / "data" / "raw" /
    "default of credit card clients.xls"
)

AUDIT_DIR = ROOT / "reports" / "stage0"

EXPECTED_HASH = (
    "30c6be3abd8dcfd3e6096c828bad8c2f0"
    "11238620f5369220bd60cfc82700933"
)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

actual_hash = hashlib.sha256(
    RAW_PATH.read_bytes()
).hexdigest()

require(
    actual_hash == EXPECTED_HASH,
    "Original dataset fingerprint mismatch."
)

df = pd.read_excel(
    RAW_PATH,
    header=1,
    engine="xlrd"
)

df.columns = df.columns.astype(str).str.strip()

require(
    df.shape == (30000, 25),
    "Unexpected dataset dimensions."
)

print("PASS: Original source fingerprint verified.")

# ------------------------------------------------------------
# 2. Define feature policy
# ------------------------------------------------------------

TARGET = "default payment next month"

ID_COLUMN = "ID"

DEMOGRAPHIC_COLUMNS = [
    "SEX",
    "AGE",
    "EDUCATION",
    "MARRIAGE"
]

PAY_COLUMNS = [
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6"
]

BILL_COLUMNS = [
    f"BILL_AMT{i}" for i in range(1, 7)
]

PAYMENT_COLUMNS = [
    f"PAY_AMT{i}" for i in range(1, 7)
]

APPROVED_RAW_PREDICTORS = (
    ["LIMIT_BAL"]
    + PAY_COLUMNS
    + BILL_COLUMNS
    + PAYMENT_COLUMNS
)

EXCLUDED_PREDICTORS = [
    ID_COLUMN,
    TARGET
] + DEMOGRAPHIC_COLUMNS

require(
    len(APPROVED_RAW_PREDICTORS) == 19,
    "Unexpected approved predictor count."
)

require(
    not set(APPROVED_RAW_PREDICTORS)
    .intersection(EXCLUDED_PREDICTORS),
    "Excluded variable entered the predictor list."
)

require(
    set(APPROVED_RAW_PREDICTORS + EXCLUDED_PREDICTORS)
    == set(df.columns),
    "Incomplete feature policy inventory."
)

print("\nFEATURE policy")
print("-" * 75)

for col in df.columns:

    if col in APPROVED_RAW_PREDICTORS:
        role = "APPROVED FINANCIAL PREDICTOR"

    elif col in DEMOGRAPHIC_COLUMNS:
        role = "AUDIT ONLY"

    elif col == TARGET:
        role = "OUTCOME ONLY"

    else:
        role = "IDENTIFIER ONLY"

    print(f"{col:<32} {role}")

# ------------------------------------------------------------
# 3. Duplicate financial profile investigation
# ------------------------------------------------------------

print("\nFINANCIAL PROFILE DUPLICATE AUDIT")
print("-" * 75)

profile_groups = (
    df.groupby(
        APPROVED_RAW_PREDICTORS,
        sort=False,
        dropna=False
    ).ngroup()
)

group_sizes = profile_groups.value_counts()

duplicate_groups = group_sizes[group_sizes > 1]

group_target_counts = (
    df.assign(profile_group=profile_groups)
    .groupby("profile_group")[TARGET]
    .nunique()
)

identical_financial_profiles = int(
    (group_sizes - 1).sum()
)

conflicting_target_groups = int(
    (group_target_counts > 1).sum()
)

profile_audit = {

    "total_records": int(len(df)),

    "unique_financial_profiles": int(
        profile_groups.nunique()
    ),

    "duplicate_records_beyond_first": (
        identical_financial_profiles
    ),

    "duplicate_profile_groups": int(
        len(duplicate_groups)
    ),

    "records_in_duplicate_groups": int(
        duplicate_groups.sum()
    ),

    "largest_group": int(
        group_sizes.max()
    ),

    "identical_profiles_with_different_targets": (
        conflicting_target_groups
    )

}

for key, value in profile_audit.items():
    print(f"{key:<48} {value}")

# ------------------------------------------------------------
# 4. Demographic audit coverage
# ------------------------------------------------------------

print("\nDEMOGRAPHIC AUDIT COVERAGE")
print("-" * 75)

age_band = pd.cut(
    df["AGE"],
    bins=[0, 29, 39, 49, np.inf],
    labels=[
        "Under 30",
        "30–39",
        "40–49",
        "50+"
    ],
    include_lowest=True
)

print("Minimum age:", int(df["AGE"].min()))
print("Maximum age:", int(df["AGE"].max()))

print("\nSex category counts:")
print(df["SEX"].value_counts().sort_index().to_string())

print("\nProposed age-band counts:")
print(age_band.value_counts().sort_index().to_string())

print("\nSex × age-band coverage:")

print(
    pd.crosstab(
        df["SEX"],
        age_band
    ).to_string()
)

# ------------------------------------------------------------
# 5. Financial feature guardrails
# ------------------------------------------------------------

print("\nFINANCIAL FEATURE GUARDRAILS")
print("-" * 75)

require(
    (df["LIMIT_BAL"] > 0).all(),
    "Non-positive credit limits detected."
)

require(
    (df[PAYMENT_COLUMNS] >= 0).all().all(),
    "Unexpected negative payment amounts."
)

observed_pay_codes = sorted(
    {
        int(value)
        for col in PAY_COLUMNS
        for value in df[col].unique()
    }
)

print("Observed repayment codes:", observed_pay_codes)

print(
    "Undocumented repayment observations:",
    int(df[PAY_COLUMNS].isin([-2, 0]).sum().sum())
)

print(
    "Negative bill observations:",
    int((df[BILL_COLUMNS] < 0).sum().sum())
)

over_limit_counts = {
    col: int((df[col] > df["LIMIT_BAL"]).sum())
    for col in BILL_COLUMNS
}

print("\nBill amounts exceeding recorded credit limit:")

for col, count in over_limit_counts.items():
    print(f"{col:<15} {count}")

print("PASS: Positive credit limits.")
print("PASS: Non-negative payment amounts.")

# ------------------------------------------------------------
# 6. Save Candidate Feature policy Policy
# ------------------------------------------------------------

policy = {

    "stage": "CR0.2",

    "status": "CANDIDATE_AWAITING_REVIEW",

    "dataset_sha256": actual_hash,

    "approved_raw_predictors": APPROVED_RAW_PREDICTORS,

    "excluded_from_model": EXCLUDED_PREDICTORS,

    "demographic_audit_columns": DEMOGRAPHIC_COLUMNS,

    "primary_fairness_attributes": ["SEX", "AGE"],

    "repayment_code_policy": {
        "preserve_original_values": True,
        "undocumented_codes": [-2, 0],
        "positive_codes_for_delay_statistics": True,
        "undocumented_codes_counted_separately": True
    },

    "financial_policy": {
        "preserve_negative_bill_amounts": True,
        "preserve_zero_bills": True,
        "preserve_zero_payments": True,
        "no_unjustified_outlier_removal": True,
        "credit_limit_must_be_positive": True
    },

    "duplicate_profile_audit": profile_audit,

    "partition_policy": (
        "Review financial profile duplication before "
        "selecting stratified or grouped partitioning."
    ),

    "model_training": False,
    "dataset_partitioned": False,
    "raw_data_modified": False
}

policy_path = AUDIT_DIR / "cr0_2_feature_policy.json"

policy_path.write_text(
    json.dumps(policy, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 75)
print("CR0.2 — FEATURE policy AUDIT COMPLETE")
print("=" * 75)

print("Original dataset:", "VERIFIED")
print("Approved raw financial predictors:", 19)
print("Excluded demographic predictors:", 4)
print("Feature policy inventory:", "VERIFIED")
print("Financial profile duplicate audit:", "COMPLETE")
print("Demographic coverage audit:", "COMPLETE")
print("Candidate policy:", "SAVED")
print("Data cleaning:", "NO")
print("Model training:", "NO")
print("Dataset partitioned:", "NO")

print("\nNEXT: CR0.3 — Feature policy approval and frozen partitions.")