"""Portable presentation of the original notebook input cell; research only."""
if __name__ != "__main__":
    raise RuntimeError("Run explicitly as a script in an isolated research workspace.")
import argparse
from pathlib import Path
parser = argparse.ArgumentParser(description="Historical research pipeline source")
parser.add_argument("--root", type=Path, required=True)

# ============================================================
# CR1.1 — DUCKDB SQL FEATURE ENGINEERING
# ============================================================


from pathlib import Path

import pandas as pd
import numpy as np
import duckdb
import hashlib
import json

print("=" * 75)
print("CR1.1 — DUCKDB SQL FEATURE ENGINEERING")
print("=" * 75)

# ------------------------------------------------------------
# 1. Verify frozen source and partitions
# ------------------------------------------------------------

ROOT = parser.parse_args().root.resolve()
if ROOT.is_relative_to(Path(__file__).resolve().parent.parent):
    raise RuntimeError("Use a separate research reproduction directory, outside the repository.")


RAW_PATH = (
    ROOT / "data" / "raw" /
    "default of credit card clients.xls"
)

PARTITION_DIR = ROOT / "data" / "partitions"

FEATURE_DIR = ROOT / "data" / "features"

SQL_DIR = ROOT / "sql"

REPORT_DIR = ROOT / "reports" / "stage1"

for directory in [FEATURE_DIR, SQL_DIR, REPORT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

EXPECTED_RAW_HASH = (
    "30c6be3abd8dcfd3e6096c828bad8c2f0"
    "11238620f5369220bd60cfc82700933"
)

EXPECTED_SPLIT_HASH = (
    "67ce61a08c8051e7ad7e7bf75c037362f"
    "297c7784e66eee22a5cf54e5125630b"
)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

require(
    sha256_file(RAW_PATH) == EXPECTED_RAW_HASH,
    "Original dataset fingerprint mismatch."
)

assignment_path = (
    PARTITION_DIR / "frozen_partition_assignments.csv"
)

require(
    sha256_file(assignment_path) == EXPECTED_SPLIT_HASH,
    "Frozen partition fingerprint mismatch."
)

assignments = pd.read_csv(assignment_path)

df = pd.read_excel(
    RAW_PATH,
    header=1,
    engine="xlrd"
)

df.columns = df.columns.astype(str).str.strip()

APPROVED = (
    ["LIMIT_BAL",
     "PAY_0", "PAY_2", "PAY_3",
     "PAY_4", "PAY_5", "PAY_6"]
    + [f"BILL_AMT{i}" for i in range(1, 7)]
    + [f"PAY_AMT{i}" for i in range(1, 7)]
)

# SQL receives only identifiers and approved financial
# predictors. Targets and demographics are not registered.

financial_source = df[["ID"] + APPROVED].copy()

require(
    set(financial_source["ID"])
    == set(assignments["ID"]),
    "Source and partition client inventory mismatch."
)

require(
    financial_source["ID"].is_unique,
    "Duplicate input identifier."
)

print("PASS: Original source verified.")
print("PASS: Frozen partitions verified.")
print("PASS: Outcome and demographics excluded from SQL inputs.")

# ------------------------------------------------------------
# 2. Initialise DuckDB
# ------------------------------------------------------------

con = duckdb.connect(database=":memory:")

con.register(
    "financial_source",
    financial_source
)

print("\nDuckDB version:", duckdb.__version__)

# ------------------------------------------------------------
# 3. Convert six-month histories into long format
# ------------------------------------------------------------

# April = month 1, September = month 6.
# Source column suffix 1 represents September.
# PAY_0 is the September repayment-status field.

monthly_parts = []

for month in range(1, 7):

    suffix = 7 - month

    status_column = (
        "PAY_0" if suffix == 1
        else f"PAY_{suffix}"
    )

    monthly_parts.append(f"""
        SELECT
            ID,
            {month} AS month_index,
            LIMIT_BAL AS credit_limit,
            {status_column} AS repayment_status,
            BILL_AMT{suffix} AS bill_amount,
            PAY_AMT{suffix} AS payment_amount
        FROM financial_source
    """)

MONTHLY_SQL = "\nUNION ALL\n".join(
    monthly_parts
)

con.execute(
    "CREATE TEMP VIEW monthly_history AS "
    + MONTHLY_SQL
)

monthly_count = con.execute("""
    SELECT COUNT(*)
    FROM monthly_history
""").fetchone()[0]

require(
    monthly_count == 180000,
    "Expected 180,000 client-month records."
)

invalid_monthly_groups = con.execute("""
    SELECT COUNT(*)
    FROM (
        SELECT ID
        FROM monthly_history
        GROUP BY ID
        HAVING COUNT(*) <> 6
            OR COUNT(DISTINCT month_index) <> 6
    ) AS invalid
""").fetchone()[0]

require(
    invalid_monthly_groups == 0,
    "Incomplete or duplicated monthly histories."
)

print("\nSQL MONTHLY HISTORY")
print("-" * 75)
print("Client-month records:", monthly_count)
print("Expected months per client: 6")
print("Incomplete monthly histories:", invalid_monthly_groups)

# ------------------------------------------------------------
# 4. SQL feature engineering
# ------------------------------------------------------------

FEATURE_SQL = """
WITH monthly_flags AS (

    SELECT
        *,
        CASE
            WHEN repayment_status > 0 THEN 1
            ELSE 0
        END AS has_positive_delay,

        bill_amount::DOUBLE / credit_limit
            AS bill_limit_ratio

    FROM monthly_history

),

delay_segments AS (

    SELECT
        *,

        SUM(
            CASE
                WHEN has_positive_delay = 0 THEN 1
                ELSE 0
            END
        ) OVER (
            PARTITION BY ID
            ORDER BY month_index
            ROWS BETWEEN UNBOUNDED PRECEDING
                AND CURRENT ROW
        ) AS delay_segment

    FROM monthly_flags

),

delay_runs AS (

    SELECT
        ID,
        delay_segment,
        COUNT(*) AS run_length

    FROM delay_segments

    WHERE has_positive_delay = 1

    GROUP BY ID, delay_segment

),

longest_runs AS (

    SELECT
        ID,
        MAX(run_length) AS longest_positive_delay_run

    FROM delay_runs
    GROUP BY ID

),

aggregates AS (

    SELECT
        ID,

        MAX(credit_limit) AS credit_limit,

        MAX(
            CASE WHEN month_index = 6
                THEN bill_amount END
        ) AS latest_bill_amount,

        AVG(bill_amount) AS mean_bill_amount,

        MAX(bill_amount) AS max_bill_amount,

        MIN(bill_amount) AS min_bill_amount,

        STDDEV_POP(bill_amount)
            AS bill_amount_std,

        MAX(
            CASE WHEN month_index = 6
                THEN bill_amount END
        )
        -
        MAX(
            CASE WHEN month_index = 1
                THEN bill_amount END
        ) AS bill_change_six_month,

        MAX(
            CASE WHEN month_index = 6
                THEN bill_limit_ratio END
        ) AS latest_bill_limit_ratio,

        AVG(bill_limit_ratio)
            AS mean_bill_limit_ratio,

        MAX(bill_limit_ratio)
            AS max_bill_limit_ratio,

        SUM(
            CASE WHEN bill_amount < 0 THEN 1 ELSE 0 END
        ) AS negative_bill_count,

        SUM(
            CASE WHEN bill_amount = 0 THEN 1 ELSE 0 END
        ) AS zero_bill_count,

        SUM(payment_amount)
            AS total_payment_amount,

        AVG(payment_amount)
            AS mean_payment_amount,

        MAX(payment_amount)
            AS max_payment_amount,

        STDDEV_POP(payment_amount)
            AS payment_amount_std,

        MAX(
            CASE WHEN month_index = 6
                THEN payment_amount END
        ) AS latest_payment_amount,

        MAX(
            CASE WHEN month_index = 6
                THEN payment_amount END
        )
        -
        MAX(
            CASE WHEN month_index = 1
                THEN payment_amount END
        ) AS payment_change_six_month,

        SUM(
            CASE WHEN payment_amount = 0 THEN 1 ELSE 0 END
        ) AS zero_payment_count,

        SUM(payment_amount)::DOUBLE
        /
        NULLIF(
            SUM(
                CASE
                    WHEN bill_amount > 0 THEN bill_amount
                    ELSE 0
                END
            ),
            0
        ) AS payment_to_positive_bill_ratio,

        CASE
            WHEN SUM(
                CASE WHEN bill_amount > 0 THEN 1 ELSE 0 END
            ) = 0
            THEN 1
            ELSE 0
        END AS no_positive_bill_flag,

        SUM(has_positive_delay)
            AS positive_delay_count,

        MAX(
            CASE
                WHEN repayment_status > 0
                THEN repayment_status
                ELSE 0
            END
        ) AS max_positive_delay_code,

        COALESCE(
            AVG(
                CASE
                    WHEN repayment_status > 0
                    THEN repayment_status
                END
            ),
            0
        ) AS mean_positive_delay_code,

        SUM(
            CASE
                WHEN month_index >= 4
                THEN has_positive_delay
                ELSE 0
            END
        ) AS recent_three_positive_delay_count,

        MAX(
            CASE WHEN month_index = 6
                THEN has_positive_delay END
        ) AS latest_positive_delay_flag,

        SUM(
            CASE WHEN repayment_status = -2
                THEN 1 ELSE 0 END
        ) AS status_minus2_count,

        SUM(
            CASE WHEN repayment_status = -1
                THEN 1 ELSE 0 END
        ) AS status_minus1_count,

        SUM(
            CASE WHEN repayment_status = 0
                THEN 1 ELSE 0 END
        ) AS status_zero_count

    FROM delay_segments

    GROUP BY ID

)

SELECT

    a.*,

    COALESCE(
        r.longest_positive_delay_run,
        0
    ) AS longest_positive_delay_run

FROM aggregates AS a

LEFT JOIN longest_runs AS r
    ON a.ID = r.ID

ORDER BY a.ID
"""

engineered = con.execute(
    FEATURE_SQL
).df()

print("\nENGINEERED FEATURE DATASET")
print("-" * 75)

print("Rows:", len(engineered))
print(
    "Engineered predictor count:",
    len(engineered.columns) - 1
)

# ------------------------------------------------------------
# 5. Feature integrity checks
# ------------------------------------------------------------

require(
    len(engineered) == 30000,
    "Engineered dataset row count changed."
)

require(
    engineered["ID"].is_unique,
    "Engineered client identifiers duplicated."
)

require(
    engineered.columns.is_unique,
    "Duplicate engineered feature names."
)

require(
    set(engineered["ID"]) == set(financial_source["ID"]),
    "Engineered client inventory changed."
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
    not set(engineered.columns).intersection(FORBIDDEN),
    "Forbidden variable entered the engineered dataset."
)

# Confirm that all six monthly statuses were accounted for.

status_total = (
    engineered["positive_delay_count"]
    + engineered["status_minus2_count"]
    + engineered["status_minus1_count"]
    + engineered["status_zero_count"]
)

require(
    (status_total == 6).all(),
    "Repayment status accounting failed."
)

require(
    (
        engineered["longest_positive_delay_run"]
        <= engineered["positive_delay_count"]
    ).all(),
    "Invalid consecutive-delay count."
)

numeric = engineered.drop(columns="ID").to_numpy(
    dtype=float
)

require(
    not np.isinf(numeric).any(),
    "Infinite engineered feature values."
)

expected_nulls = (
    engineered["no_positive_bill_flag"] == 1
)

actual_nulls = (
    engineered["payment_to_positive_bill_ratio"].isna()
)

require(
    expected_nulls.equals(actual_nulls),
    "Unexpected payment-to-bill ratio missingness."
)

other_missing = (
    engineered
    .drop(columns="payment_to_positive_bill_ratio")
    .isna()
    .sum()
    .sum()
)

require(
    int(other_missing) == 0,
    "Unexpected missing engineered values."
)

print("PASS: Client inventory preserved.")
print("PASS: No forbidden predictors.")
print("PASS: All repayment statuses accounted for.")
print("PASS: Consecutive-delay constraints.")
print("PASS: No infinite feature values.")

# ------------------------------------------------------------
# 6. Independent pandas cross-checks
# ------------------------------------------------------------

raw = financial_source.set_index("ID").sort_index()

check = engineered.set_index("ID").sort_index()

bill_cols = [
    f"BILL_AMT{i}" for i in range(1, 7)
]

payment_cols = [
    f"PAY_AMT{i}" for i in range(1, 7)
]

status_cols = [
    "PAY_0", "PAY_2", "PAY_3",
    "PAY_4", "PAY_5", "PAY_6"
]

np.testing.assert_allclose(
    check["mean_bill_amount"],
    raw[bill_cols].mean(axis=1),
    rtol=1e-12,
    atol=1e-8
)

np.testing.assert_array_equal(
    check["total_payment_amount"],
    raw[payment_cols].sum(axis=1)
)

np.testing.assert_array_equal(
    check["positive_delay_count"],
    (raw[status_cols] > 0).sum(axis=1)
)

np.testing.assert_array_equal(
    check["status_minus2_count"],
    (raw[status_cols] == -2).sum(axis=1)
)

np.testing.assert_array_equal(
    check["status_zero_count"],
    (raw[status_cols] == 0).sum(axis=1)
)

np.testing.assert_array_equal(
    check["bill_change_six_month"],
    raw["BILL_AMT1"] - raw["BILL_AMT6"]
)

np.testing.assert_allclose(
    check["latest_bill_limit_ratio"],
    raw["BILL_AMT1"] / raw["LIMIT_BAL"],
    rtol=1e-12,
    atol=1e-12
)

print("PASS: Seven independent pandas equivalence checks.")

# ------------------------------------------------------------
# 7. Save portable SQL source
# ------------------------------------------------------------

monthly_sql_path = (
    SQL_DIR / "01_monthly_history.sql"
)

feature_sql_path = (
    SQL_DIR / "02_credit_risk_features.sql"
)

def save_verified_text(path, content):

    if path.exists():

        require(
            path.read_text(encoding="utf-8") == content,
            f"Existing source differs: {path.name}"
        )

    else:

        path.write_text(
            content,
            encoding="utf-8"
        )

save_verified_text(
    monthly_sql_path,
    MONTHLY_SQL
)

save_verified_text(
    feature_sql_path,
    FEATURE_SQL
)

print("PASS: Portable SQL source saved.")

# ------------------------------------------------------------
# 8. Save private feature tables
# ------------------------------------------------------------

raw_features_path = (
    FEATURE_DIR / "F0_raw_financial_features.parquet"
)

engineered_path = (
    FEATURE_DIR / "F1_sql_engineered_features.parquet"
)

def save_feature_table(frame, path):

    frame = frame.sort_values("ID").reset_index(drop=True)

    if path.exists():

        previous = pd.read_parquet(path)

        pd.testing.assert_frame_equal(
            previous,
            frame
        )

        print("PASS: Existing feature table preserved:", path.name)

    else:

        frame.to_parquet(
            path,
            index=False
        )

        print("SAVED:", path.name)

save_feature_table(
    financial_source,
    raw_features_path
)

save_feature_table(
    engineered,
    engineered_path
)

# ------------------------------------------------------------
# 9. Export aggregate evidence
# ------------------------------------------------------------

feature_audit = pd.DataFrame({

    "feature": engineered.columns,

    "dtype": [
        str(dtype)
        for dtype in engineered.dtypes
    ],

    "missing_count": [
        int(engineered[col].isna().sum())
        for col in engineered.columns
    ]

})

print("\nENGINEERED FEATURE INVENTORY")
print("-" * 75)

print(feature_audit.to_string(index=False))

feature_audit.to_csv(
    REPORT_DIR / "engineered_feature_inventory.csv",
    index=False
)

manifest = {

    "stage": "CR1.1",

    "source_sha256": EXPECTED_RAW_HASH,

    "partition_sha256": EXPECTED_SPLIT_HASH,

    "duckdb_version": duckdb.__version__,

    "client_records": 30000,

    "monthly_records": monthly_count,

    "F0_predictors": len(APPROVED),

    "F1_predictors": len(engineered.columns) - 1,

    "engineered_feature_names": [
        col for col in engineered.columns
        if col != "ID"
    ],

    "F0_sha256": sha256_file(raw_features_path),

    "F1_sha256": sha256_file(engineered_path),

    "monthly_sql_sha256": sha256_file(monthly_sql_path),

    "feature_sql_sha256": sha256_file(feature_sql_path),

    "target_in_feature_engineering": False,

    "demographics_in_feature_engineering": False,

    "learned_preprocessing_fitted": False,

    "model_training": False,

    "holdout_model_evaluation": False
}

manifest_path = (
    REPORT_DIR / "cr1_1_feature_manifest.json"
)

save_verified_text(
    manifest_path,
    json.dumps(manifest, indent=2)
)

require(
    sha256_file(RAW_PATH) == EXPECTED_RAW_HASH,
    "Original dataset modified."
)

require(
    sha256_file(assignment_path) == EXPECTED_SPLIT_HASH,
    "Frozen partitions modified."
)

con.close()

print("\n" + "=" * 75)
print("CR1.1 — SQL FEATURE ENGINEERING COMPLETE")
print("=" * 75)

print("Source dataset: VERIFIED")
print("Frozen partitions: VERIFIED")
print("Original client records: 30000")
print("Monthly records: 180000")
print("Raw financial predictors:", len(APPROVED))
print("SQL-engineered predictors:", len(engineered.columns) - 1)
print("Independent equivalence checks: PASSED")
print("Outcome used in SQL: NO")
print("Demographic predictors used: NO")
print("Learned preprocessing fitted: NO")
print("Model training: NO")
print("Holdout model evaluation: NO")

print("\nNEXT: CR1.2 — Feature review and modelling pipeline.")