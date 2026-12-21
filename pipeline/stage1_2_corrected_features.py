"""Portable presentation of the original notebook input cell; research only."""
if __name__ != "__main__":
    raise RuntimeError("Run explicitly as a script in an isolated research workspace.")
import argparse
from pathlib import Path
parser = argparse.ArgumentParser(description="Historical research pipeline source")
parser.add_argument("--root", type=Path, required=True)

# ============================================================
# CR1.2 — REPAYMENT-CODE policy CORRECTION
# ============================================================

from pathlib import Path

import pandas as pd
import numpy as np
import duckdb
import hashlib
import json
import re

print("=" * 75)
print("CR1.2 — REPAYMENT-CODE policy CORRECTION")
print("=" * 75)

# ------------------------------------------------------------
# 1. Locate and verify original artefacts
# ------------------------------------------------------------

ROOT = parser.parse_args().root.resolve()
if ROOT.is_relative_to(Path(__file__).resolve().parent.parent):
    raise RuntimeError("Use a separate research reproduction directory, outside the repository.")


RAW_PATH = (
    ROOT / "data" / "raw" /
    "default of credit card clients.xls"
)

FEATURE_DIR = ROOT / "data" / "features"
SQL_DIR = ROOT / "sql"
REPORT_DIR = ROOT / "reports" / "stage1"

PARTITION_PATH = (
    ROOT / "data" / "partitions" /
    "frozen_partition_assignments.csv"
)

MODEL_DIR = ROOT / "models" / "development"

def require(condition, message):

    if not condition:
        raise RuntimeError(message)

def sha256_file(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

require(
    not MODEL_DIR.exists()
    or not any(MODEL_DIR.iterdir()),
    "Development models already exist. "
    "Preserve them and stop for review."
)

original_manifest_path = (
    REPORT_DIR / "cr1_1_feature_manifest.json"
)

original_manifest = json.loads(
    original_manifest_path.read_text(encoding="utf-8")
)

F0_PATH = (
    FEATURE_DIR / "F0_raw_financial_features.parquet"
)

F1_ORIGINAL_PATH = (
    FEATURE_DIR / "F1_sql_engineered_features.parquet"
)

MONTHLY_SQL_PATH = (
    SQL_DIR / "01_monthly_history.sql"
)

ORIGINAL_FEATURE_SQL_PATH = (
    SQL_DIR / "02_credit_risk_features.sql"
)

protected_files = {

    RAW_PATH: original_manifest["source_sha256"],

    PARTITION_PATH: original_manifest["partition_sha256"],

    F0_PATH: original_manifest["F0_sha256"],

    F1_ORIGINAL_PATH: original_manifest["F1_sha256"],

    MONTHLY_SQL_PATH:
        original_manifest["monthly_sql_sha256"],

    ORIGINAL_FEATURE_SQL_PATH:
        original_manifest["feature_sql_sha256"]

}

for path, expected_hash in protected_files.items():

    require(
        sha256_file(path) == expected_hash,
        f"Protected artefact changed: {path.name}"
    )

print("PASS: Original dataset verified.")
print("PASS: Frozen partitions verified.")
print("PASS: Original feature tables verified.")
print("PASS: Original SQL source verified.")
print("PASS: No development models created.")

# ------------------------------------------------------------
# 2. Prepare approved financial inputs
# ------------------------------------------------------------

financial_source = pd.read_parquet(F0_PATH)

require(
    financial_source.shape == (30000, 20),
    "Unexpected F0 dimensions."
)

require(
    financial_source["ID"].is_unique,
    "Duplicate client identifiers."
)

FORBIDDEN = {
    "SEX",
    "AGE",
    "EDUCATION",
    "MARRIAGE",
    "default payment next month",
    "target",
    "partition",
    "profile_group"
}

require(
    not set(financial_source.columns).intersection(FORBIDDEN),
    "Forbidden predictor in source feature table."
)

con = duckdb.connect(database=":memory:")

con.register(
    "financial_source",
    financial_source
)

monthly_sql = MONTHLY_SQL_PATH.read_text(
    encoding="utf-8"
)

con.execute(
    "CREATE TEMP VIEW monthly_history AS "
    + monthly_sql
)

monthly_count = con.execute("""
    SELECT COUNT(*)
    FROM monthly_history
""").fetchone()[0]

require(
    monthly_count == 180000,
    "Unexpected client-month inventory."
)

# ------------------------------------------------------------
# 3. Controlled SQL correction
# ------------------------------------------------------------

corrected_sql = ORIGINAL_FEATURE_SQL_PATH.read_text(
    encoding="utf-8"
)

def replace_verified(source, old, new, expected):

    require(
        source.count(old) == expected,
        f"Unexpected SQL occurrence count: {old}"
    )

    return source.replace(old, new)

# Exclude September from historical delay statistics.

corrected_sql = replace_verified(

    corrected_sql,

    "WHEN repayment_status > 0",

    "WHEN month_index < 6 AND repayment_status > 0",

    3

)

# Recent three prior months = June, July, August.

corrected_sql = replace_verified(

    corrected_sql,

    "WHEN month_index >= 4",

    "WHEN month_index BETWEEN 3 AND 5",

    1

)

# Preserve the original September repayment category.

corrected_sql = replace_verified(

    corrected_sql,

    "THEN has_positive_delay END",

    "THEN repayment_status END",

    1

)

# Count undocumented and other non-positive codes
# only across April–August.

for code in [-2, -1, 0]:

    corrected_sql = replace_verified(

        corrected_sql,

        f"WHEN repayment_status = {code}",

        f"WHEN month_index < 6 "
        f"AND repayment_status = {code}",

        1

    )

# Explicitly rename corrected features.

RENAMED_FEATURES = {

    "positive_delay_count":
        "prior_positive_delay_count",

    "max_positive_delay_code":
        "prior_max_positive_delay_code",

    "mean_positive_delay_code":
        "prior_mean_positive_delay_code",

    "recent_three_positive_delay_count":
        "prior_three_positive_delay_count",

    "latest_positive_delay_flag":
        "latest_repayment_status",

    "status_minus2_count":
        "prior_status_minus2_count",

    "status_minus1_count":
        "prior_status_minus1_count",

    "status_zero_count":
        "prior_status_zero_count",

    "longest_positive_delay_run":
        "prior_longest_positive_delay_run"

}

for old_name, new_name in RENAMED_FEATURES.items():

    corrected_sql, replacements = re.subn(

        rf"\b{re.escape(old_name)}\b",

        new_name,

        corrected_sql

    )

    require(
        replacements >= 1,
        f"Expected feature not located: {old_name}"
    )

print("\nPASS: PAY_0 excluded from historical status aggregates.")
print("PASS: PAY_0 retained as its own categorical feature.")
print("PASS: Prior three-month window corrected.")

# ------------------------------------------------------------
# 4. Generate corrected feature dataset
# ------------------------------------------------------------

engineered_v2 = con.execute(
    corrected_sql
).df()

require(
    engineered_v2.shape == (30000, 31),
    "Unexpected revised feature dimensions."
)

require(
    engineered_v2["ID"].is_unique,
    "Duplicate engineered identifiers."
)

require(
    set(engineered_v2["ID"])
    == set(financial_source["ID"]),
    "Client inventory changed."
)

require(
    not set(engineered_v2.columns).intersection(FORBIDDEN),
    "Forbidden predictor entered corrected feature table."
)

require(
    engineered_v2.columns.is_unique,
    "Duplicated engineered feature names."
)

# ------------------------------------------------------------
# 5. Independent pandas verification
# ------------------------------------------------------------

raw = (
    financial_source
    .set_index("ID")
    .sort_index()
)

check = (
    engineered_v2
    .set_index("ID")
    .sort_index()
)

PRIOR_STATUS_COLUMNS = [
    "PAY_6",
    "PAY_5",
    "PAY_4",
    "PAY_3",
    "PAY_2"
]

prior = raw[PRIOR_STATUS_COLUMNS]

positive_delays = prior.gt(0)

# Test 1: Latest status preserved exactly.

np.testing.assert_array_equal(

    check["latest_repayment_status"],

    raw["PAY_0"]

)

# Test 2: Prior positive-delay occurrences.

np.testing.assert_array_equal(

    check["prior_positive_delay_count"],

    positive_delays.sum(axis=1)

)

# Test 3: Maximum positive delay code.

np.testing.assert_array_equal(

    check["prior_max_positive_delay_code"],

    prior.clip(lower=0).max(axis=1)

)

# Test 4: Mean of positive delay codes only.

expected_mean = (
    prior.where(positive_delays)
    .mean(axis=1)
    .fillna(0)
)

np.testing.assert_allclose(

    check["prior_mean_positive_delay_code"],

    expected_mean,

    rtol=1e-12,
    atol=1e-12

)

# Test 5: Recent three prior months.

np.testing.assert_array_equal(

    check["prior_three_positive_delay_count"],

    raw[["PAY_4", "PAY_3", "PAY_2"]]
    .gt(0)
    .sum(axis=1)

)

# Tests 6–8: Separate historical status counts.

STATUS_COUNTS = {

    -2: "prior_status_minus2_count",

    -1: "prior_status_minus1_count",

    0: "prior_status_zero_count"

}

for status, feature in STATUS_COUNTS.items():

    np.testing.assert_array_equal(

        check[feature],

        prior.eq(status).sum(axis=1)

    )

# Test 9: Longest consecutive positive-delay run.

run = np.zeros(len(raw), dtype=int)
maximum_run = np.zeros(len(raw), dtype=int)

for col in PRIOR_STATUS_COLUMNS:

    run = np.where(

        raw[col].to_numpy() > 0,

        run + 1,

        0

    )

    maximum_run = np.maximum(
        maximum_run,
        run
    )

np.testing.assert_array_equal(

    check["prior_longest_positive_delay_run"],

    maximum_run

)

print("\nPASS: All nine corrected feature equivalence checks.")

# ------------------------------------------------------------
# 6. Verify historical accounting and constraints
# ------------------------------------------------------------

status_total = (

    check["prior_positive_delay_count"]

    + check["prior_status_minus2_count"]

    + check["prior_status_minus1_count"]

    + check["prior_status_zero_count"]

)

require(
    (status_total == 5).all(),
    "Five-month repayment status accounting failed."
)

require(
    check["prior_longest_positive_delay_run"].between(0, 5).all(),
    "Invalid historical delay streak."
)

require(
    check["prior_three_positive_delay_count"].between(0, 3).all(),
    "Invalid three-month delay count."
)

require(
    (
        check["prior_longest_positive_delay_run"]
        <= check["prior_positive_delay_count"]
    ).all(),
    "Delay streak exceeds historical delay count."
)

require(
    np.array_equal(
        check["no_positive_bill_flag"].eq(1).to_numpy(),
        check["payment_to_positive_bill_ratio"].isna().to_numpy()
    ),
    "Unexpected financial ratio missingness."
)

require(
    not np.isinf(check.to_numpy(dtype=float)).any(),
    "Infinite corrected feature values."
)

print("PASS: Exactly five prior statuses accounted for.")
print("PASS: Consecutive delay constraints.")
print("PASS: Financial ratio missingness preserved.")

# ------------------------------------------------------------
# 7. Verify unaffected financial features
# ------------------------------------------------------------

original = (
    pd.read_parquet(F1_ORIGINAL_PATH)
    .set_index("ID")
    .sort_index()
)

unchanged_features = [

    col for col in original.columns

    if col not in RENAMED_FEATURES

]

require(
    len(unchanged_features) == 21,
    "Unexpected unaffected feature count."
)

pd.testing.assert_frame_equal(

    original[unchanged_features],

    check[unchanged_features],

    check_exact=False,

    rtol=1e-12,

    atol=1e-8

)

print(
    "PASS:",
    len(unchanged_features),
    "unaffected financial features equivalent."
)

# ------------------------------------------------------------
# 8. Save revised SQL and F1 v2 without overwriting
# ------------------------------------------------------------

CORRECTED_SQL_PATH = (
    SQL_DIR / "02_credit_risk_features_v2.sql"
)

F1_V2_PATH = (
    FEATURE_DIR / "F1_sql_engineered_features_v2.parquet"
)

def save_verified_text(path, content):

    if path.exists():

        require(
            path.read_text(encoding="utf-8") == content,
            f"Existing corrected artefact differs: {path.name}"
        )

    else:

        path.write_text(
            content,
            encoding="utf-8"
        )

save_verified_text(
    CORRECTED_SQL_PATH,
    corrected_sql
)

engineered_v2 = (
    engineered_v2
    .sort_values("ID")
    .reset_index(drop=True)
)

if F1_V2_PATH.exists():

    pd.testing.assert_frame_equal(

        pd.read_parquet(F1_V2_PATH),

        engineered_v2

    )

else:

    engineered_v2.to_parquet(

        F1_V2_PATH,

        index=False

    )

print("\nPASS: Corrected SQL source saved.")
print("PASS: F1 v2 feature table saved.")

# ------------------------------------------------------------
# 9. Feature inventory and revised manifest
# ------------------------------------------------------------

inventory = pd.DataFrame({

    "feature": engineered_v2.columns,

    "dtype": [
        str(v)
        for v in engineered_v2.dtypes
    ],

    "missing_count": [
        int(engineered_v2[col].isna().sum())
        for col in engineered_v2.columns
    ],

    "modelling_role": [

        "identifier"
        if col == "ID"

        else "categorical"
        if col == "latest_repayment_status"

        else "numeric"

        for col in engineered_v2.columns

    ]

})

print("\nCORRECTED FEATURE INVENTORY")
print("-" * 75)

print(inventory.to_string(index=False))

save_verified_text(

    REPORT_DIR / "engineered_feature_inventory_v2.csv",

    inventory.to_csv(
        index=False,
        lineterminator="\n"
    )

)

revised_manifest = {

    **original_manifest,

    "stage": "CR1.2",

    "feature_version": "F1_v2",

    "duckdb_version": duckdb.__version__,

    "F1_predictors": 30,

    "superseded_F1_sha256":
        original_manifest["F1_sha256"],

    "F1_sha256":
        sha256_file(F1_V2_PATH),

    "feature_sql_sha256":
        sha256_file(CORRECTED_SQL_PATH),

    "F1_filename": F1_V2_PATH.name,

    "feature_sql_filename": CORRECTED_SQL_PATH.name,

    "engineered_feature_names": [

        col for col in engineered_v2.columns

        if col != "ID"

    ],

    "categorical_engineered_features": [
        "latest_repayment_status"
    ],

    "repayment_policy": {

        "PAY_0":
            "Separate categorical feature",

        "historical_status_aggregation":
            "PAY_2 through PAY_6 only",

        "prior_three_months":
            "PAY_4, PAY_3, PAY_2",

        "bill_and_payment_history":
            "All six available months"

    },

    "renamed_features": RENAMED_FEATURES,

    "corrected_feature_equivalence_tests": 9,

    "unaffected_features_verified": 21,

    "model_training": False,

    "holdout_model_evaluation": False

}

save_verified_text(

    REPORT_DIR / "cr1_2_feature_manifest.json",

    json.dumps(
        revised_manifest,
        indent=2
    )

)

# ------------------------------------------------------------
# 10. Final preservation checks
# ------------------------------------------------------------

for path, expected_hash in protected_files.items():

    require(

        sha256_file(path) == expected_hash,

        f"Original artefact modified: {path.name}"

    )

con.close()

print("\n" + "=" * 75)
print("CR1.2 — REPAYMENT-CODE CORRECTION COMPLETE")
print("=" * 75)

print("Client records: 30000")
print("Revised engineered predictors: 30")
print("Historical repayment months: 5")
print("Separate latest status: PAY_0")
print("Corrected feature equivalence checks: 9/9")
print("Unaffected financial features: 21/21")
print("Original dataset: PRESERVED")
print("Original F0: PRESERVED")
print("Original F1: PRESERVED")
print("Original SQL source: PRESERVED")
print("Frozen partitions: PRESERVED")

print(
    "Corrected F1 v2 SHA-256:",
    revised_manifest["F1_sha256"]
)

print("Model training: NO")
print("Holdout evaluation: NO")

print("\nNEXT: CR2 — Corrected baseline modelling.")