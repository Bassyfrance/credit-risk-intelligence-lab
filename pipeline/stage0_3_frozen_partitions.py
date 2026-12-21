"""Portable presentation of the original notebook input cell; research only."""
if __name__ != "__main__":
    raise RuntimeError("Run explicitly as a script in an isolated research workspace.")
import argparse
from pathlib import Path
parser = argparse.ArgumentParser(description="Historical research pipeline source")
parser.add_argument("--root", type=Path, required=True)

# ============================================================
# CR0.3 — FEATURE POLICY APPROVAL AND FROZEN PARTITIONS
# ============================================================

from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import numpy as np
import sklearn

from sklearn.model_selection import StratifiedGroupKFold

import hashlib
import json

print("=" * 75)
print("CR0.3 — FEATURE POLICY AND FROZEN PARTITIONS")
print("=" * 75)

# ------------------------------------------------------------
# 1. Source and candidate policy verification
# ------------------------------------------------------------

ROOT = parser.parse_args().root.resolve()
if ROOT.is_relative_to(Path(__file__).resolve().parent.parent):
    raise RuntimeError("Use a separate research reproduction directory, outside the repository.")


RAW_PATH = (
    ROOT / "data" / "raw" /
    "default of credit card clients.xls"
)

AUDIT_DIR = ROOT / "reports" / "stage0"

# Private client-level partition assignments.
# Do not publish this directory to GitHub.
PARTITION_DIR = ROOT / "data" / "partitions"

PARTITION_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_HASH = (
    "30c6be3abd8dcfd3e6096c828bad8c2f0"
    "11238620f5369220bd60cfc82700933"
)

SEED = 42

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

require(
    sha256_file(RAW_PATH) == EXPECTED_HASH,
    "Original dataset fingerprint mismatch."
)

policy_path = AUDIT_DIR / "cr0_2_feature_policy.json"

policy = json.loads(
    policy_path.read_text(encoding="utf-8")
)

require(
    policy["dataset_sha256"] == EXPECTED_HASH,
    "Policy source fingerprint mismatch."
)

df = pd.read_excel(
    RAW_PATH,
    header=1,
    engine="xlrd"
)

df.columns = df.columns.astype(str).str.strip()

TARGET = "default payment next month"

FEATURES = policy["approved_raw_predictors"]

EXPECTED_FEATURES = (
    ["LIMIT_BAL", "PAY_0", "PAY_2", "PAY_3",
     "PAY_4", "PAY_5", "PAY_6"]
    + [f"BILL_AMT{i}" for i in range(1, 7)]
    + [f"PAY_AMT{i}" for i in range(1, 7)]
)

require(
    FEATURES == EXPECTED_FEATURES,
    "Approved predictor policy differs."
)

require(
    df.shape == (30000, 25),
    "Unexpected dataset dimensions."
)

require(
    df["ID"].is_unique,
    "Client identifier integrity failed."
)

print("PASS: Original dataset verified.")
print("PASS: Candidate feature policy verified.")
print("PASS: Exactly 19 approved raw predictors.")

# ------------------------------------------------------------
# 2. Reconstruct identical financial profile groups
# ------------------------------------------------------------

groups = df.groupby(
    FEATURES,
    sort=False,
    dropna=False
).ngroup().to_numpy()

require(
    len(np.unique(groups)) == 29183,
    "Unexpected financial profile inventory."
)

y = df[TARGET].to_numpy()

print("PASS: Financial profile groups reproduced.")

# ------------------------------------------------------------
# 3. Create stratified group folds
# ------------------------------------------------------------

splitter = StratifiedGroupKFold(
    n_splits=10,
    shuffle=True,
    random_state=SEED
)

fold_assignment = np.full(
    len(df),
    -1,
    dtype=int
)

for fold, (_, indices) in enumerate(
    splitter.split(
        df[FEATURES],
        y,
        groups=groups
    )
):

    require(
        np.all(fold_assignment[indices] == -1),
        "Client assigned to multiple folds."
    )

    fold_assignment[indices] = fold

require(
    np.all(fold_assignment >= 0),
    "Unassigned client records."
)

FOLD_MAP = {
    0: "train",
    1: "train",
    2: "train",
    3: "train",
    4: "train",
    5: "train",
    6: "model_selection",
    7: "calibration",
    8: "decision_validation",
    9: "holdout"
}

assignments = pd.DataFrame({
    "ID": df["ID"],
    "profile_group": groups,
    "fold": fold_assignment,
    "partition": [
        FOLD_MAP[fold]
        for fold in fold_assignment
    ]
})

# ------------------------------------------------------------
# 4. Partition integrity tests
# ------------------------------------------------------------

require(
    assignments["ID"].is_unique,
    "Duplicate partition assignments."
)

require(
    len(assignments) == len(df),
    "Partition inventory mismatch."
)

group_partition_counts = (
    assignments
    .groupby("profile_group")["partition"]
    .nunique()
)

require(
    (group_partition_counts == 1).all(),
    "Identical financial profile crosses partitions."
)

group_fold_counts = (
    assignments
    .groupby("profile_group")["fold"]
    .nunique()
)

require(
    (group_fold_counts == 1).all(),
    "Identical financial profile crosses folds."
)

print("PASS: Every client assigned exactly once.")
print("PASS: Zero financial profile overlap.")

# ------------------------------------------------------------
# 5. Aggregate partition audit
# ------------------------------------------------------------

audit_df = assignments.assign(
    target=y
)

PARTITION_ORDER = [
    "train",
    "model_selection",
    "calibration",
    "decision_validation",
    "holdout"
]

summary = (
    audit_df
    .groupby("partition")
    .agg(
        records=("ID", "size"),
        unique_profiles=("profile_group", "nunique"),
        defaults=("target", "sum")
    )
    .reindex(PARTITION_ORDER)
)

summary["non_defaults"] = (
    summary["records"] - summary["defaults"]
)

summary["population_pct"] = (
    summary["records"] / len(df) * 100
)

summary["default_rate_pct"] = (
    summary["defaults"] /
    summary["records"] * 100
)

require(
    (summary["defaults"] > 0).all()
    and (summary["non_defaults"] > 0).all(),
    "A partition lacks one target class."
)

expected_proportions = pd.Series(
    [60, 10, 10, 10, 10],
    index=PARTITION_ORDER
)

require(
    (
        (summary["population_pct"] -
         expected_proportions).abs() <= 2
    ).all(),
    "Partition size deviates substantially from design."
)

require(
    (
        (summary["default_rate_pct"] - 22.12).abs() <= 2
    ).all(),
    "Partition default rate deviates substantially."
)

print("\nPARTITION DISTRIBUTION")
print("-" * 75)

print(summary.round(4).to_string())

# ------------------------------------------------------------
# 6. Demographic coverage audit
# ------------------------------------------------------------

coverage = assignments[["partition"]].copy()

coverage["SEX"] = df["SEX"].to_numpy()

coverage["age_band"] = pd.cut(
    df["AGE"],
    bins=[0, 29, 39, 49, np.inf],
    labels=[
        "Under 30",
        "30–39",
        "40–49",
        "50+"
    ],
    include_lowest=True
).astype(str)

print("\nSEX COVERAGE BY PARTITION")
print("-" * 75)

sex_coverage = pd.crosstab(
    coverage["partition"],
    coverage["SEX"]
).reindex(PARTITION_ORDER)

print(sex_coverage.to_string())

print("\nAGE COVERAGE BY PARTITION")
print("-" * 75)

age_coverage = pd.crosstab(
    coverage["partition"],
    coverage["age_band"]
).reindex(PARTITION_ORDER)

print(age_coverage.to_string())

# ------------------------------------------------------------
# 7. Freeze private partition assignments
# ------------------------------------------------------------

assignments_path = (
    PARTITION_DIR / "frozen_partition_assignments.csv"
)

manifest_path = (
    PARTITION_DIR / "partition_manifest.json"
)

assignment_bytes = (
    assignments
    .sort_values("ID")
    .to_csv(index=False, lineterminator="\n")
    .encode("utf-8")
)

assignment_hash = hashlib.sha256(
    assignment_bytes
).hexdigest()

manifest = {

    "status": "FROZEN",

    "source_sha256": EXPECTED_HASH,

    "candidate_policy_sha256": sha256_file(policy_path),

    "assignment_sha256": assignment_hash,

    "random_seed": SEED,

    "sklearn_version": sklearn.__version__,

    "partition_method": "StratifiedGroupKFold",

    "group_definition": (
        "Exact equality across 19 approved "
        "financial predictors"
    ),

    "fold_map": FOLD_MAP,

    "records": int(len(df)),

    "unique_profiles": int(len(np.unique(groups))),

    "financial_profile_overlap": 0,

    "final_holdout_used_for_model_selection": False,

    "frozen_at_utc": datetime.now(
        timezone.utc
    ).isoformat()
}

if assignments_path.exists() or manifest_path.exists():

    require(
        assignments_path.exists()
        and manifest_path.exists(),
        "Incomplete existing partition freeze. Stop."
    )

    require(
        sha256_file(assignments_path) == assignment_hash,
        "Existing frozen assignments differ. Do not overwrite."
    )

    existing_manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    require(
        existing_manifest["assignment_sha256"]
        == assignment_hash,
        "Existing partition manifest mismatch."
    )

    print("\nPASS: Existing frozen partitions preserved.")

else:

    assignments_path.write_bytes(assignment_bytes)

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8"
    )

    print("\nPASS: Partition assignments frozen.")

# ------------------------------------------------------------
# 8. Save aggregate evidence only
# ------------------------------------------------------------

summary.to_csv(
    AUDIT_DIR / "partition_distribution.csv"
)

sex_coverage.to_csv(
    AUDIT_DIR / "partition_sex_coverage.csv"
)

age_coverage.to_csv(
    AUDIT_DIR / "partition_age_coverage.csv"
)

require(
    sha256_file(RAW_PATH) == EXPECTED_HASH,
    "Original raw source modified."
)

print("\n" + "=" * 75)
print("CR0.3 — PARTITION FREEZE COMPLETE")
print("=" * 75)

print("Feature policy: VERIFIED")
print("Approved financial predictors:", len(FEATURES))
print("Partitioned clients:", len(assignments))
print("Unique financial profiles:", len(np.unique(groups)))
print("Financial profile overlap: 0")
print("Random seed:", SEED)
print("Partition method: StratifiedGroupKFold")
print("Frozen assignment SHA-256:", assignment_hash)
print("Original dataset modified: NO")
print("Data cleaning: NO")
print("Feature engineering: NO")
print("Model training: NO")
print("Holdout model evaluation: NO")

print("\nNEXT: CR1 — DuckDB SQL feature engineering.")