
import argparse
import hashlib
import json
import runpy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_curve,
)


CORRELATION_THRESHOLD = 0.90
MAX_AUC_LOSS = 0.005
MAX_BRIER_INCREASE = 0.002

ORIGINAL_MODEL = "B2_scorecard_F1"
REDUCED_MODEL = "B2R_scorecard_F1"

TARGET = "default payment next month"

SOURCE_SHA256 = (
    "30c6be3abd8dcfd3e6096c828bad8c2f"
    "011238620f5369220bd60cfc82700933"
)

PARTITION_SHA256 = (
    "67ce61a08c8051e7ad7e7bf75c037362"
    "f297c7784e66eee22a5cf54e5125630b"
)

FEATURE_SHA256 = (
    "9fd95d33f5d3d7c492aedb06d3a01d709"
    "baa83828d536c55632240ef014d4ada"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_values(obj):
    if isinstance(obj, dict):
        for value in obj.values():
            yield from json_values(value)

    elif isinstance(obj, list):
        for value in obj:
            yield from json_values(value)

    else:
        yield obj


def verify(path, expected):
    require(path.is_file(), f"Missing file: {path}")
    require(
        sha256(path) == expected,
        f"Fingerprint mismatch: {path.name}",
    )


def evaluate(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    auc = roc_auc_score(y, p)

    return {
        "roc_auc": float(auc),
        "average_precision": float(
            average_precision_score(y, p)
        ),
        "gini": float(2 * auc - 1),
        "ks": float(np.max(tpr - fpr)),
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
    }


def main(root):

    print("=" * 78)
    print("CR2.2 — SCORECARD COEFFICIENT AND REDUNDANCY AUDIT")
    print("=" * 78)

    root = Path(root)

    raw = (
        root / "data/raw" /
        "default of credit card clients.xls"
    )

    partitions = (
        root / "data/partitions" /
        "frozen_partition_assignments.csv"
    )

    feature_path = (
        root / "data/features" /
        "F1_sql_engineered_features_v2.parquet"
    )

    stage2 = root / "reports/stage2"
    development = root / "models/development"

    source = root / "pipeline/stage2_development.py"

    metrics_path = stage2 / "baseline_metrics.csv"

    freeze = read_json(
        stage2 / "development_freeze.json"
    )

    model_path = development / f"{ORIGINAL_MODEL}.joblib"

    woe_path = development / f"{ORIGINAL_MODEL}_woe.json"

    iv_path = (
        stage2 /
        "B2_scorecard_F1_information_value.csv"
    )

    output = root / "reports/stage2_2"
    revised_models = root / "models/development_reduced"

    output.mkdir(parents=True, exist_ok=True)
    revised_models.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------
    # 1. Verify frozen evidence
    # -------------------------------------------------------

    verify(raw, SOURCE_SHA256)
    verify(partitions, PARTITION_SHA256)
    verify(feature_path, FEATURE_SHA256)

    verify(source, freeze["development_source_sha256"])
    verify(metrics_path, freeze["metrics_sha256"])

    known_hashes = set(
        x for x in json_values(freeze["model_fingerprints"])
        if isinstance(x, str)
    )

    require(
        sha256(model_path) in known_hashes,
        "Original scorecard fingerprint not verified.",
    )

    require(
        sha256(woe_path) in known_hashes,
        "Original WoE specifications not verified.",
    )

    protected_paths = [
        raw,
        partitions,
        feature_path,
        source,
        metrics_path,
        model_path,
        woe_path,
        development / "B4_xgboost_F1.joblib",
        stage2 / "development_freeze.json",
    ]

    protected_hashes = {
        str(p): sha256(p) for p in protected_paths
    }

    print("PASS: Frozen development evidence verified.")

    # Save the new policy before evaluating the reduced model.

    policy = {
        "removed_exact_duplicate": "mean_payment_amount",
        "conditionally_removed_feature":
            "prior_mean_positive_delay_code",
        "training_woe_correlation_threshold":
            CORRELATION_THRESHOLD,
        "maximum_model_selection_auc_loss": MAX_AUC_LOSS,
        "maximum_model_selection_brier_increase":
            MAX_BRIER_INCREASE,
        "xgboost_modified": False,
        "calibration_used": False,
        "decision_validation_used": False,
        "holdout_used": False,
    }

    policy_path = output / "reduction_policy.json"

    if policy_path.exists():
        require(
            read_json(policy_path) == policy,
            "Existing reduction policy differs.",
        )
    else:
        policy_path.write_text(
            json.dumps(policy, indent=2),
            encoding="utf-8",
        )

    print("PASS: Feature reduction policy recorded.")

    # -------------------------------------------------------
    # 2. Load development partitions only for modelling
    # -------------------------------------------------------

    assignment = pd.read_csv(partitions)

    require(
        assignment["ID"].is_unique,
        "Duplicate client IDs in frozen assignments.",
    )

    train_ids = assignment.loc[
        assignment["partition"] == "train", "ID"
    ].tolist()

    selection_ids = assignment.loc[
        assignment["partition"] == "model_selection", "ID"
    ].tolist()

    require(len(train_ids) == 17959, "Incorrect train count.")
    require(len(selection_ids) == 2984, "Incorrect selection count.")

    require(
        not set(train_ids).intersection(selection_ids),
        "Train-selection client overlap.",
    )

    allowed_ids = train_ids + selection_ids

    # The Excel source is read to extract labels.
    # Only authorised development IDs are retained and used.

    labels = pd.read_excel(
        raw,
        header=1,
        usecols=["ID", TARGET],
    )

    labels = labels.loc[
        labels["ID"].isin(allowed_ids)
    ].set_index("ID")

    features = pd.read_parquet(
        feature_path,
        filters=[("ID", "in", allowed_ids)],
    ).set_index("ID")

    require(
        set(features.index) == set(allowed_ids),
        "Development feature inventory mismatch.",
    )

    require(
        features.shape[1] == 30,
        "Expected 30 original predictors.",
    )

    forbidden = {
        "ID", "SEX", "AGE", "MARRIAGE",
        "EDUCATION", TARGET,
    }

    require(
        not forbidden.intersection(features.columns),
        "Forbidden predictor detected.",
    )

    X_train = features.loc[train_ids].copy()
    X_selection = features.loc[selection_ids].copy()

    y_train = labels.loc[train_ids, TARGET].astype(int)
    y_selection = labels.loc[
        selection_ids, TARGET
    ].astype(int)

    require(int(y_train.sum()) == 3967, "Wrong train defaults.")
    require(int(y_selection.sum()) == 623, "Wrong selection defaults.")

    print("PASS: Authorised development population verified.")

    # -------------------------------------------------------
    # 3. Load existing scorecard and frozen WoE transformation
    # -------------------------------------------------------

    namespace = runpy.run_path(str(source))

    transform_woe = namespace["transform_woe"]

    specifications = read_json(woe_path)

    original = joblib.load(model_path)

    W_train = transform_woe(X_train, specifications)
    W_selection = transform_woe(
        X_selection, specifications
    )

    original_features = list(X_train.columns)

    # Resolve the exact transformed predictor order.

    if isinstance(W_train, pd.DataFrame):

        require(
            list(W_train.columns) == list(W_selection.columns),
            "WoE column alignment mismatch.",
        )

        column_map = {}

        for col in W_train.columns:

            name = str(col)

            matches = [
                f for f in original_features
                if name in {f, f"woe_{f}", f"{f}_woe"}
            ]

            require(
                len(matches) == 1,
                f"Cannot establish WoE column mapping: {col}",
            )

            column_map[col] = matches[0]

        feature_order = [
            column_map[c] for c in W_train.columns
        ]

    else:

        require(
            isinstance(specifications, dict)
            and set(specifications) == set(original_features),
            "Cannot verify transformed array feature order.",
        )

        feature_order = list(specifications)

    coefficients = np.asarray(original.coef_).reshape(-1)

    require(
        len(coefficients) == len(feature_order) == 30,
        "Original scorecard dimension mismatch.",
    )

    require(
        np.isfinite(np.asarray(W_train)).all(),
        "Non-finite training WoE value.",
    )

    original_scores = original.predict_proba(
        W_selection
    )[:, 1]

    original_metrics = evaluate(
        y_selection, original_scores
    )

    saved_metrics = pd.read_csv(metrics_path)

    saved_auc = float(
        saved_metrics.loc[
            saved_metrics["model"] == ORIGINAL_MODEL,
            "roc_auc",
        ].iloc[0]
    )

    require(
        np.isclose(
            original_metrics["roc_auc"],
            saved_auc,
            atol=1e-6,
            rtol=0,
        ),
        "Original AUC reproduction failed.",
    )

    print("PASS: Original scorecard performance reproduced.")

    # -------------------------------------------------------
    # 4. Original coefficient and IV table
    # -------------------------------------------------------

    iv = pd.read_csv(iv_path)

    coefficient_table = pd.DataFrame({
        "feature": feature_order,
        "coefficient": coefficients,
        "absolute_coefficient": np.abs(coefficients),
        "negative_coefficient": coefficients < -1e-10,
    })

    coefficient_table = coefficient_table.merge(
        iv[["feature", "information_value"]],
        on="feature",
        how="left",
        validate="one_to_one",
    )

    require(
        coefficient_table["information_value"].notna().all(),
        "Missing Information Value.",
    )

    coefficient_table = coefficient_table.sort_values(
        "absolute_coefficient",
        ascending=False,
    )

    coefficient_table.to_csv(
        output / "original_scorecard_coefficients.csv",
        index=False,
    )

    print("\nORIGINAL SCORECARD COEFFICIENTS")
    print("-" * 78)

    print(
        coefficient_table.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    negative = coefficient_table.loc[
        coefficient_table["negative_coefficient"]
    ]

    print("\nNEGATIVE COEFFICIENTS")
    print("-" * 78)

    if negative.empty:
        print("None detected.")
    else:
        print(negative[[
            "feature",
            "coefficient",
            "information_value",
        ]].to_string(index=False))

    # -------------------------------------------------------
    # 5. Training-only WoE correlation audit
    # -------------------------------------------------------

    W_named = pd.DataFrame(
        np.asarray(W_train),
        columns=feature_order,
        index=X_train.index,
    )

    correlation = W_named.corr()

    correlation.to_csv(
        output / "training_woe_correlation_matrix.csv"
    )

    pairs = []

    for i, a in enumerate(feature_order):

        for b in feature_order[i + 1:]:

            value = correlation.loc[a, b]

            if (
                pd.notna(value)
                and abs(value) >= CORRELATION_THRESHOLD
            ):

                pairs.append({
                    "feature_1": a,
                    "feature_2": b,
                    "woe_correlation": float(value),
                    "absolute_correlation": float(abs(value)),
                })

    correlated_pairs = pd.DataFrame(
        pairs,
        columns=[
            "feature_1",
            "feature_2",
            "woe_correlation",
            "absolute_correlation",
        ],
    ).sort_values(
        "absolute_correlation",
        ascending=False,
    )

    correlated_pairs.to_csv(
        output / "highly_correlated_woe_pairs.csv",
        index=False,
    )

    print("\nHIGHLY CORRELATED WOE FEATURE PAIRS")
    print("-" * 78)
    print(correlated_pairs.to_string(index=False))

    # -------------------------------------------------------
    # 6. Apply predefined feature reduction
    # -------------------------------------------------------

    require(
        np.allclose(
            X_train["mean_payment_amount"],
            X_train["total_payment_amount"] / 6,
            atol=1e-9,
            rtol=1e-12,
        ),
        "Expected payment redundancy not verified.",
    )

    require(
        np.allclose(
            X_selection["mean_payment_amount"],
            X_selection["total_payment_amount"] / 6,
            atol=1e-9,
            rtol=1e-12,
        ),
        "Payment redundancy differs on selection data.",
    )

    print("\nPASS: Mean payment equals total payment / 6.")

    payment_woe_identical = np.allclose(
        W_named["mean_payment_amount"],
        W_named["total_payment_amount"],
        atol=1e-12,
        rtol=0,
    )

    print(
        "Payment WoE columns identical:",
        bool(payment_woe_identical),
    )

    removed = ["mean_payment_amount"]

    mean_delay = "prior_mean_positive_delay_code"

    comparison_features = [
        "prior_positive_delay_count",
        "prior_max_positive_delay_code",
        "prior_three_positive_delay_count",
        "prior_longest_positive_delay_run",
    ]

    delay_correlations = correlation.loc[
        mean_delay, comparison_features
    ]

    print("\nPRIOR MEAN DELAY REDUNDANCY")
    print("-" * 78)
    print(delay_correlations.to_string())

    max_delay_correlation = (
        delay_correlations.abs().max()
    )

    if (
        pd.notna(max_delay_correlation)
        and max_delay_correlation >= CORRELATION_THRESHOLD
    ):
        removed.append(mean_delay)

    retained = [
        f for f in feature_order if f not in removed
    ]

    indices = [
        feature_order.index(f) for f in retained
    ]

    print("\nRemoved predictors:", removed)
    print("Retained predictors:", len(retained))

    # Preserve the existing transformation specification.
    # Select the same frozen WoE columns for the reduced model.

    if isinstance(W_train, pd.DataFrame):

        W_train_reduced = W_train.iloc[:, indices]
        W_selection_reduced = W_selection.iloc[:, indices]

    else:

        W_train_reduced = np.asarray(W_train)[:, indices]
        W_selection_reduced = np.asarray(W_selection)[:, indices]

    # -------------------------------------------------------
    # 7. Fit exactly one new scorecard on train only
    # -------------------------------------------------------

    revised = clone(original)

    revised.fit(
        W_train_reduced,
        y_train,
    )

    revised_scores = revised.predict_proba(
        W_selection_reduced
    )[:, 1]

    revised_metrics = evaluate(
        y_selection,
        revised_scores,
    )

    revised_path = (
        revised_models / f"{REDUCED_MODEL}.joblib"
    )

    joblib.dump(revised, revised_path)

    revised_coefficients = pd.DataFrame({
        "feature": retained,
        "coefficient": revised.coef_.reshape(-1),
    })

    revised_coefficients["negative_coefficient"] = (
        revised_coefficients["coefficient"] < -1e-10
    )

    revised_coefficients = revised_coefficients.merge(
        iv[["feature", "information_value"]],
        on="feature",
        how="left",
    )

    revised_coefficients.to_csv(
        output / "reduced_scorecard_coefficients.csv",
        index=False,
    )

    # -------------------------------------------------------
    # 8. Compare original and reduced scorecards
    # -------------------------------------------------------

    comparison = pd.DataFrame([
        {
            "model": ORIGINAL_MODEL,
            "predictors": len(feature_order),
            "negative_coefficients": len(negative),
            **original_metrics,
        },
        {
            "model": REDUCED_MODEL,
            "predictors": len(retained),
            "negative_coefficients": int(
                revised_coefficients[
                    "negative_coefficient"
                ].sum()
            ),
            **revised_metrics,
        },
    ])

    comparison.to_csv(
        output / "scorecard_comparison.csv",
        index=False,
    )

    auc_loss = (
        original_metrics["roc_auc"]
        - revised_metrics["roc_auc"]
    )

    brier_increase = (
        revised_metrics["brier_score"]
        - original_metrics["brier_score"]
    )

    accepted = (
        auc_loss <= MAX_AUC_LOSS
        and brier_increase <= MAX_BRIER_INCREASE
    )

    selected = (
        REDUCED_MODEL if accepted else ORIGINAL_MODEL
    )

    print("\nSCORECARD COMPARISON")
    print("-" * 78)

    print(
        comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print(f"\nAUC loss: {auc_loss:.8f}")
    print(f"Brier increase: {brier_increase:.8f}")
    print("Reduction acceptance:", "PASS" if accepted else "FAIL")
    print("Calibration scorecard candidate:", selected)

    # -------------------------------------------------------
    # 9. Verify preservation and save evidence
    # -------------------------------------------------------

    for path, digest in protected_hashes.items():
        verify(Path(path), digest)

    b4 = development / "B4_xgboost_F1.joblib"

    require(
        sha256(b4) in known_hashes,
        "XGBoost fingerprint mismatch.",
    )

    manifest = {
        "status": "COMPLETE",
        "feature_version": "F1_v2",
        "original_scorecard": ORIGINAL_MODEL,
        "reduced_scorecard": REDUCED_MODEL,
        "selected_scorecard": selected,
        "xgboost_challenger": "B4_xgboost_F1",
        "training_records": len(X_train),
        "model_selection_records": len(X_selection),
        "original_feature_order": feature_order,
        "retained_feature_order": retained,
        "retained_woe_indices": indices,
        "removed_predictors": removed,
        "original_predictor_count": len(feature_order),
        "revised_predictor_count": len(retained),
        "original_woe_path": str(
            woe_path.relative_to(root)
        ),
        "original_woe_sha256": sha256(woe_path),
        "revised_model_path": str(
            revised_path.relative_to(root)
        ),
        "revised_model_sha256": sha256(revised_path),
        "original_model_sha256": sha256(model_path),
        "xgboost_sha256": sha256(b4),
        "original_negative_coefficients": int(len(negative)),
        "revised_negative_coefficients": int(
            revised_coefficients[
                "negative_coefficient"
            ].sum()
        ),
        "maximum_mean_delay_woe_correlation": (
            float(max_delay_correlation)
            if pd.notna(max_delay_correlation)
            else None
        ),
        "payment_woe_identical": bool(payment_woe_identical),
        "auc_loss": float(auc_loss),
        "brier_increase": float(brier_increase),
        "reduction_accepted": bool(accepted),
        "policy_sha256": sha256(policy_path),
        "portable_source_sha256": sha256(Path(__file__)),
        "original_evidence_preserved": True,
        "xgboost_retrained": False,
        "additional_scorecard_models_trained": 1,
        "probability_calibration": False,
        "decision_validation_used": False,
        "holdout_model_evaluation": False,
    }

    manifest_path = output / "scorecard_reduction_manifest.json"

    manifest_path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print("\nPASS: All protected evidence unchanged.")
    print("PASS: Original XGBoost fingerprint verified.")

    print("\n" + "=" * 78)
    print("CR2.2 — SCORECARD DEVELOPMENT AUDIT COMPLETE")
    print("=" * 78)

    print("Original models: PRESERVED")
    print("Coefficient audit: COMPLETE")
    print("Redundancy audit: COMPLETE")
    print("New scorecards trained: 1")
    print("XGBoost retraining: NO")
    print("Probability calibration: NO")
    print("Decision-validation used: NO")
    print("Final holdout evaluation: NO")
    print("Selected scorecard:", selected)
    print("XGBoost candidate: B4_xgboost_F1")
    print("Evidence:", manifest_path)
    print("Manifest SHA-256:", sha256(manifest_path))

    print("\nNEXT: CR3 — Champion–challenger calibration.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--root", required=True)

    args = parser.parse_args()

    main(args.root)
