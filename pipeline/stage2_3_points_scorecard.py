
import argparse
import hashlib
import json
import runpy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.special import expit

from sklearn.base import clone

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_curve,
)


TARGET = "default payment next month"

MODEL_NAME = "B2P_scorecard_F1"

MIN_IV = 0.02
MAX_CORRELATION = 0.70
VIF_TARGET = 5.0
MAX_AUC_LOSS = 0.015

BASE_SCORE = 600
BASE_ODDS = 20
PDO = 20

FACTOR = PDO / np.log(2)

EXPECTED_REDUCTION_SHA = (
    "c0d742342ff4999154ade065bb65fb810"
    "8ef13a2e81e2f61e03b5799a2146161"
)


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_json(path, value):

    path.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def verify(path, expected):

    require(
        path.is_file(),
        f"Missing file: {path}",
    )

    require(
        sha256(path) == expected,
        f"Fingerprint mismatch: {path.name}",
    )


def evaluate(y, p):

    auc = roc_auc_score(y, p)

    fpr, tpr, _ = roc_curve(y, p)

    return {
        "roc_auc": float(auc),
        "average_precision": float(
            average_precision_score(y, p)
        ),
        "gini": float(2 * auc - 1),
        "ks": float(np.max(tpr - fpr)),
        "brier_score": float(
            brier_score_loss(y, p)
        ),
        "log_loss": float(log_loss(y, p)),
    }


# ==========================================================
# Score scaling
# ==========================================================

def logit_to_points(logit):

    return (
        BASE_SCORE
        - FACTOR * np.log(BASE_ODDS)
        - FACTOR * np.asarray(logit)
    )


def points_to_probability(points):

    logit = (
        BASE_SCORE
        - FACTOR * np.log(BASE_ODDS)
        - np.asarray(points)
    ) / FACTOR

    return expit(logit)


def base_points(intercept):

    return float(
        BASE_SCORE
        - FACTOR * np.log(BASE_ODDS)
        - FACTOR * intercept
    )


# ==========================================================
# Capture exact frozen WoE bin assignments
# ==========================================================

def transform_with_bins(
    X,
    specifications,
    transform_woe,
    expected_order,
):

    namespace = transform_woe.__globals__

    require(
        "assign_bins" in namespace,
        "Frozen assign_bins function not available.",
    )

    original_assign_bins = namespace["assign_bins"]

    captured = []

    def recording_assign_bins(*args, **kwargs):

        result = original_assign_bins(
            *args, **kwargs
        )

        name = getattr(
            args[0], "name", None
        ) if args else None

        captured.append(
            (name, np.asarray(result))
        )

        return result

    # Instrument the in-memory transformation only.
    # Original source files remain unchanged.

    namespace["assign_bins"] = recording_assign_bins

    try:

        W = transform_woe(
            X,
            specifications,
        )

    finally:

        namespace["assign_bins"] = original_assign_bins

    require(
        len(captured) == len(expected_order),
        "Unexpected frozen bin-assignment call count.",
    )

    if isinstance(W, pd.DataFrame):

        resolved = []

        for column in W.columns:

            matches = [
                f for f in X.columns
                if str(column) in {
                    f,
                    f"woe_{f}",
                    f"{f}_woe",
                }
            ]

            require(
                len(matches) == 1,
                f"Unknown transformed feature: {column}",
            )

            resolved.append(matches[0])

        require(
            resolved == expected_order,
            "Original transformed feature order changed.",
        )

    else:

        require(
            isinstance(specifications, dict)
            and list(specifications) == expected_order,
            "Cannot verify WoE array feature order.",
        )

    W_named = pd.DataFrame(
        np.asarray(W),
        columns=expected_order,
        index=X.index,
    )

    require(
        np.isfinite(W_named.to_numpy()).all(),
        "Non-finite WoE values.",
    )

    bin_data = {}

    for feature, (observed_name, values) in zip(
        expected_order,
        captured,
    ):

        if observed_name in X.columns:

            require(
                observed_name == feature,
                "Bin assignment feature order mismatch.",
            )

        require(
            values.ndim == 1
            and len(values) == len(X),
            f"Invalid bin assignments: {feature}",
        )

        bin_data[feature] = pd.Series(
            values,
            index=X.index,
        ).astype(str)

    bins = pd.DataFrame(
        bin_data,
        index=X.index,
    )

    return W, W_named, bins


# ==========================================================
# VIF diagnostics
# ==========================================================

def calculate_vif(W):

    values = W.to_numpy(dtype=float)

    rows = []

    for i, feature in enumerate(W.columns):

        y = values[:, i]

        others = np.delete(
            values,
            i,
            axis=1,
        )

        design = np.column_stack([
            np.ones(len(values)),
            others,
        ])

        coefficients = np.linalg.lstsq(
            design,
            y,
            rcond=None,
        )[0]

        fitted = design @ coefficients

        ss_total = np.sum(
            (y - y.mean()) ** 2
        )

        ss_residual = np.sum(
            (y - fitted) ** 2
        )

        if ss_total <= 1e-15:

            vif = np.inf

        else:

            r_squared = np.clip(
                1 - ss_residual / ss_total,
                0,
                1,
            )

            denominator = 1 - r_squared

            vif = (
                1 / denominator
                if denominator > 1e-12
                else np.inf
            )

        rows.append({
            "feature": feature,
            "vif": vif,
            "below_target": bool(
                vif < VIF_TARGET
            ),
        })

    return pd.DataFrame(rows).sort_values(
        "vif",
        ascending=False,
    )


def main(root):

    root = Path(root)

    print("=" * 78)
    print("CR2.3 — PARSIMONIOUS POINTS-BASED SCORECARD")
    print("=" * 78)

    output = root / "reports/stage2_3"

    model_dir = (
        root / "models/development_points"
    )

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    require(
        not (
            output / "points_scorecard_freeze.json"
        ).exists(),
        "Completed CR2.3 freeze already exists. "
        "Do not overwrite it.",
    )

    # ======================================================
    # 1. Verify all prior evidence
    # ======================================================

    reduction_path = (
        root / "reports/stage2_2"
        / "scorecard_reduction_manifest.json"
    )

    verify(
        reduction_path,
        EXPECTED_REDUCTION_SHA,
    )

    reduction = read_json(
        reduction_path
    )

    freeze_path = (
        root / "reports/stage2"
        / "development_freeze.json"
    )

    freeze = read_json(freeze_path)

    raw = (
        root / "data/raw"
        / "default of credit card clients.xls"
    )

    partitions = (
        root / "data/partitions"
        / "frozen_partition_assignments.csv"
    )

    features = (
        root / "data/features"
        / "F1_sql_engineered_features_v2.parquet"
    )

    source = (
        root / "pipeline/stage2_development.py"
    )

    original_model_path = (
        root / "models/development"
        / "B2_scorecard_F1.joblib"
    )

    reduced_model_path = (
        root / reduction["revised_model_path"]
    )

    woe_path = (
        root / reduction["original_woe_path"]
    )

    xgboost_path = (
        root / "models/development"
        / "B4_xgboost_F1.joblib"
    )

    iv_path = (
        root / "reports/stage2"
        / "B2_scorecard_F1_information_value.csv"
    )

    baseline_metrics_path = (
        root / "reports/stage2/baseline_metrics.csv"
    )

    verify(raw, freeze["source_sha256"])

    verify(
        partitions,
        freeze["partition_sha256"],
    )

    verify(
        features,
        freeze["F1_sha256"],
    )

    verify(
        source,
        freeze["development_source_sha256"],
    )

    verify(
        baseline_metrics_path,
        freeze["metrics_sha256"],
    )

    verify(
        original_model_path,
        reduction["original_model_sha256"],
    )

    verify(
        reduced_model_path,
        reduction["revised_model_sha256"],
    )

    verify(
        xgboost_path,
        reduction["xgboost_sha256"],
    )

    verify(
        woe_path,
        reduction["original_woe_sha256"],
    )

    protected = [
        raw,
        partitions,
        features,
        source,
        original_model_path,
        reduced_model_path,
        xgboost_path,
        woe_path,
        iv_path,
        baseline_metrics_path,
        freeze_path,
        reduction_path,
    ]

    protected_hashes = {
        str(p): sha256(p)
        for p in protected
    }

    print("PASS: Original dataset verified.")
    print("PASS: Frozen partitions verified.")
    print("PASS: Original B2 and B2R models verified.")
    print("PASS: Frozen XGBoost verified.")

    # ======================================================
    # 2. Freeze policy before fitting
    # ======================================================

    policy = {
        "minimum_iv": MIN_IV,
        "maximum_absolute_woe_correlation":
            MAX_CORRELATION,
        "correlation_priority":
            "descending_iv_then_feature_name",
        "required_coefficient_sign":
            "strictly_positive",
        "coefficient_removal_priority":
            "lowest_iv_then_feature_name",
        "vif_diagnostic_target": VIF_TARGET,
        "maximum_auc_loss_vs_B2": MAX_AUC_LOSS,
        "reference_score": BASE_SCORE,
        "reference_good_bad_odds": BASE_ODDS,
        "points_to_double_odds": PDO,
        "feature_selection_partition": "train",
        "model_fit_partition": "train",
        "acceptance_partition": "model_selection",
        "xgboost_retraining": False,
        "calibration_used": False,
        "decision_validation_used": False,
        "holdout_used": False,
    }

    policy_path = (
        output / "points_scorecard_policy.json"
    )

    if policy_path.exists():

        require(
            read_json(policy_path) == policy,
            "Existing scorecard policy differs.",
        )

    else:

        save_json(policy_path, policy)

    print("PASS: Development policy frozen.")

    # ======================================================
    # 3. Load training data only for development
    # ======================================================

    assignment = pd.read_csv(
        partitions
    )

    train_ids = assignment.loc[
        assignment["partition"] == "train",
        "ID",
    ].tolist()

    require(
        len(train_ids) == 17959,
        "Incorrect training population.",
    )

    def load_partition(ids):

        labels = pd.read_excel(
            raw,
            header=1,
            usecols=["ID", TARGET],
        )

        labels = labels.loc[
            labels["ID"].isin(ids)
        ].set_index("ID")

        X = pd.read_parquet(
            features,
            filters=[
                ("ID", "in", ids)
            ],
        ).set_index("ID")

        require(
            X.index.is_unique,
            "Duplicate feature IDs.",
        )

        require(
            set(X.index) == set(ids),
            "Feature population mismatch.",
        )

        X = X.loc[ids]

        y = labels.loc[
            ids, TARGET
        ].astype(int)

        require(
            X.shape[1] == 30,
            "Incorrect original predictor count.",
        )

        forbidden = {
            "ID",
            "AGE",
            "SEX",
            "EDUCATION",
            "MARRIAGE",
            TARGET,
        }

        require(
            not forbidden.intersection(X.columns),
            "Forbidden predictor detected.",
        )

        return X, y

    X_train, y_train = load_partition(
        train_ids
    )

    require(
        int(y_train.sum()) == 3967,
        "Incorrect training defaults.",
    )

    namespace = runpy.run_path(
        str(source)
    )

    transform_woe = namespace[
        "transform_woe"
    ]

    specifications = read_json(
        woe_path
    )

    original_order = reduction[
        "original_feature_order"
    ]

    _, W_train, train_bins = transform_with_bins(
        X_train,
        specifications,
        transform_woe,
        original_order,
    )

    original_model = joblib.load(
        original_model_path
    )

    print("PASS: Training population verified.")
    print("Training records:", len(y_train))
    print("Training defaults:", int(y_train.sum()))

    # ======================================================
    # 4. Training Information Value screening
    # ======================================================

    iv = pd.read_csv(iv_path)

    require(
        set(iv["feature"]) == set(original_order),
        "IV feature inventory mismatch.",
    )

    require(
        iv["feature"].is_unique,
        "Duplicate IV feature entries.",
    )

    iv_lookup = dict(zip(
        iv["feature"],
        iv["information_value"],
    ))

    selection_log = []

    eligible = []

    for feature in original_order:

        value = float(
            iv_lookup[feature]
        )

        if value < MIN_IV:

            selection_log.append({
                "feature": feature,
                "information_value": value,
                "stage": "iv_screening",
                "decision": "REMOVE",
                "reason": "IV below 0.02",
            })

        else:

            eligible.append(feature)

    print("\nIV SCREENING")
    print("-" * 78)

    print(
        iv.loc[
            iv["information_value"] < MIN_IV
        ].to_string(index=False)
    )

    print(
        "Predictors after IV screening:",
        len(eligible),
    )

    # ======================================================
    # 5. Training-only correlation screening
    # ======================================================

    ranking = sorted(
        eligible,
        key=lambda f: (
            -iv_lookup[f],
            f,
        ),
    )

    correlation = W_train[
        eligible
    ].corr()

    correlation.to_csv(
        output / "training_woe_correlation.csv"
    )

    retained = []

    for feature in ranking:

        conflicts = []

        for existing in retained:

            value = correlation.loc[
                feature,
                existing,
            ]

            if (
                pd.notna(value)
                and abs(value) > MAX_CORRELATION
            ):

                conflicts.append((
                    existing,
                    float(value),
                ))

        if conflicts:

            strongest = max(
                conflicts,
                key=lambda x: abs(x[1]),
            )

            selection_log.append({
                "feature": feature,
                "information_value":
                    float(iv_lookup[feature]),
                "stage": "correlation_screening",
                "decision": "REMOVE",
                "reason": (
                    f"Correlation with {strongest[0]} "
                    f"= {strongest[1]:.8f}"
                ),
            })

        else:

            retained.append(feature)

    print("\nCORRELATION SCREENING")
    print("-" * 78)

    print(
        "Predictors retained:",
        len(retained),
    )

    require(
        len(retained) > 0,
        "No predictors survived screening.",
    )

    # ======================================================
    # 6. Iterative coefficient-sign enforcement
    # ======================================================

    iteration = 0

    iteration_log = []

    while True:

        iteration += 1

        candidate = clone(
            original_model
        )

        candidate.fit(
            W_train[retained],
            y_train,
        )

        coefficients = pd.Series(
            candidate.coef_.reshape(-1),
            index=retained,
        )

        offenders = coefficients.loc[
            coefficients <= 0
        ]

        iteration_log.append({
            "iteration": iteration,
            "predictors": len(retained),
            "non_positive_coefficients":
                len(offenders),
        })

        if offenders.empty:
            break

        require(
            len(retained) > 1,
            "No sign-consistent scorecard found.",
        )

        remove = sorted(
            offenders.index,
            key=lambda f: (
                iv_lookup[f],
                f,
            ),
        )[0]

        selection_log.append({
            "feature": remove,
            "information_value":
                float(iv_lookup[remove]),
            "stage": "coefficient_sign",
            "decision": "REMOVE",
            "reason": (
                f"Coefficient = "
                f"{coefficients[remove]:.8f}"
            ),
        })

        retained.remove(remove)

    require(
        (coefficients > 0).all(),
        "Non-positive coefficient remains.",
    )

    print("\nCOEFFICIENT SIGN ENFORCEMENT")
    print("-" * 78)

    print("Model fits:", iteration)
    print("Final predictor count:", len(retained))
    print("Non-positive coefficients: 0")

    for feature in retained:

        selection_log.append({
            "feature": feature,
            "information_value":
                float(iv_lookup[feature]),
            "stage": "final",
            "decision": "RETAIN",
            "reason": "All selection stages passed",
        })

    pd.DataFrame(selection_log).to_csv(
        output / "feature_selection_log.csv",
        index=False,
    )

    pd.DataFrame(iteration_log).to_csv(
        output / "model_fit_iterations.csv",
        index=False,
    )

    final_correlation = W_train[
        retained
    ].corr()

    final_correlation.to_csv(
        output / "final_woe_correlation.csv"
    )

    off_diagonal = np.abs(
        final_correlation.to_numpy()
    )

    np.fill_diagonal(
        off_diagonal,
        0,
    )

    maximum_correlation = float(
        np.nanmax(off_diagonal)
    )

    require(
        maximum_correlation
        <= MAX_CORRELATION + 1e-12,
        "Final correlation threshold exceeded.",
    )

    # ======================================================
    # 7. VIF diagnostics
    # ======================================================

    vif = calculate_vif(
        W_train[retained]
    )

    vif.to_csv(
        output / "variance_inflation_factors.csv",
        index=False,
    )

    coefficient_table = pd.DataFrame({
        "feature": retained,
        "information_value": [
            iv_lookup[f]
            for f in retained
        ],
        "coefficient": coefficients.loc[
            retained
        ].to_numpy(),
    })

    coefficient_table = coefficient_table.merge(
        vif,
        on="feature",
        validate="one_to_one",
    )

    coefficient_table.to_csv(
        output / "final_scorecard_coefficients.csv",
        index=False,
    )

    print("\nFINAL SCORECARD COEFFICIENTS")
    print("-" * 78)

    print(
        coefficient_table.to_string(
            index=False,
            float_format=lambda v: f"{v:.6f}",
        )
    )

    vif_pass = bool(
        vif["below_target"].all()
    )

    print(
        "All VIF values below 5:",
        vif_pass,
    )

    # ======================================================
    # 8. Build real bin-level points table
    # ======================================================

    intercept = float(
        candidate.intercept_[0]
    )

    base = base_points(intercept)

    scorecard_rows = []

    point_lookup = {}

    for feature in retained:

        beta = float(
            coefficients[feature]
        )

        feature_data = pd.DataFrame({
            "bin": train_bins[
                feature
            ].to_numpy(),

            "woe": W_train[
                feature
            ].to_numpy(),

            "target": y_train.to_numpy(),
        })

        point_lookup[feature] = {}

        for bin_name, group in feature_data.groupby(
            "bin",
            sort=True,
        ):

            woe_values = group[
                "woe"
            ].to_numpy()

            require(
                np.allclose(
                    woe_values,
                    woe_values[0],
                    atol=1e-12,
                    rtol=0,
                ),
                f"Inconsistent WoE within bin: "
                f"{feature} / {bin_name}",
            )

            woe = float(
                woe_values[0]
            )

            n = len(group)

            defaults = int(
                group["target"].sum()
            )

            points = float(
                -FACTOR * beta * woe
            )

            point_lookup[
                feature
            ][str(bin_name)] = points

            scorecard_rows.append({
                "feature": feature,
                "bin": str(bin_name),
                "training_records": n,
                "training_defaults": defaults,
                "training_non_defaults":
                    n - defaults,
                "observed_default_rate":
                    defaults / n,
                "information_value":
                    float(iv_lookup[feature]),
                "woe": woe,
                "coefficient": beta,
                "exact_points": points,
                "display_points": int(
                    np.rint(points)
                ),
            })

    scorecard_table = pd.DataFrame(
        scorecard_rows
    )

    scorecard_table.to_csv(
        output / "points_scorecard_table.csv",
        index=False,
    )

    require(
        scorecard_table.groupby(
            "feature"
        )["training_records"].sum().eq(
            len(y_train)
        ).all(),
        "Scorecard bin population mismatch.",
    )

    scaling = {
        "reference_score": BASE_SCORE,
        "reference_good_bad_odds": BASE_ODDS,
        "points_to_double_odds": PDO,
        "factor": float(FACTOR),
        "logistic_intercept": intercept,
        "base_points_exact": base,
        "base_points_display": int(
            np.rint(base)
        ),
        "higher_score_means":
            "lower_raw_default_probability",
        "rounding_policy":
            "integer display only; exact points for inference",
        "unseen_woe_fallback": 0.0,
        "unseen_points_fallback": 0.0,
    }

    scaling_path = (
        output / "scorecard_scaling.json"
    )

    save_json(
        scaling_path,
        scaling,
    )

    save_json(
        output / "point_lookup.json",
        point_lookup,
    )

    # Preserve complete original bin definitions alongside
    # the derived points table for future implementation.

    save_json(
        output / "frozen_woe_specifications.json",
        specifications,
    )

    def calculate_table_points(
        bins,
        W,
    ):

        total = np.full(
            len(W),
            base,
            dtype=float,
        )

        for feature in retained:

            contribution = bins[
                feature
            ].map(
                point_lookup[feature]
            )

            unknown = contribution.isna()

            if unknown.any():

                require(
                    np.allclose(
                        W.loc[
                            unknown,
                            feature,
                        ],
                        0.0,
                        atol=1e-12,
                        rtol=0,
                    ),
                    "Unknown bin does not use neutral WoE.",
                )

            contribution = contribution.fillna(
                0.0
            )

            total += contribution.to_numpy()

        return total

    train_points = calculate_table_points(
        train_bins,
        W_train,
    )

    direct_train_points = logit_to_points(
        candidate.decision_function(
            W_train[retained]
        )
    )

    require(
        np.allclose(
            train_points,
            direct_train_points,
            atol=1e-9,
            rtol=0,
        ),
        "Training points reconstruction failed.",
    )

    train_raw_probability = candidate.predict_proba(
        W_train[retained]
    )[:, 1]

    train_pd_error = float(
        np.max(np.abs(
            points_to_probability(train_points)
            - train_raw_probability
        ))
    )

    require(
        train_pd_error <= 1e-12,
        "Training probability reconstruction failed.",
    )

    require(
        np.isclose(
            points_to_probability(BASE_SCORE),
            1 / 21,
            atol=1e-12,
            rtol=0,
        ),
        "Reference odds scaling failed.",
    )

    require(
        np.isclose(
            points_to_probability(BASE_SCORE + PDO),
            1 / 41,
            atol=1e-12,
            rtol=0,
        ),
        "Points-to-double-odds scaling failed.",
    )

    print("\nPOINTS SCORECARD")
    print("-" * 78)

    print("Reference score:", BASE_SCORE)
    print("Reference good-to-bad odds:", BASE_ODDS)
    print("PDO:", PDO)
    print("Exact base points:", base)
    print("Scorecard bins:", len(scorecard_table))
    print("Maximum training PD error:", train_pd_error)

    print("PASS: Training points reconstruction.")
    print("PASS: Score-to-probability equivalence.")
    print("PASS: Reference odds and PDO checks.")

    # ======================================================
    # 9. Freeze completed training candidate
    #    before accessing model-selection features
    # ======================================================

    model_path = (
        model_dir / f"{MODEL_NAME}.joblib"
    )

    joblib.dump(
        candidate,
        model_path,
    )

    training_manifest = {
        "model": MODEL_NAME,
        "training_records": len(y_train),
        "retained_features": retained,
        "predictor_count": len(retained),
        "model_sha256": sha256(model_path),
        "model_path": str(
            model_path.relative_to(root)
        ),
        "policy_sha256": sha256(policy_path),
        "coefficients_all_positive": True,
        "maximum_retained_woe_correlation":
            maximum_correlation,
        "vif_target_passed": vif_pass,
        "training_pd_equivalence_error":
            train_pd_error,
        "model_selection_used_for_feature_selection":
            False,
    }

    save_json(
        output / "training_candidate_freeze.json",
        training_manifest,
    )

    print("PASS: Training candidate frozen.")

    # ======================================================
    # 10. Single model-selection performance comparison
    # ======================================================

    selection_ids = assignment.loc[
        assignment["partition"]
        == "model_selection",
        "ID",
    ].tolist()

    require(
        len(selection_ids) == 2984,
        "Incorrect model-selection population.",
    )

    X_selection, y_selection = load_partition(
        selection_ids
    )

    require(
        int(y_selection.sum()) == 623,
        "Incorrect model-selection defaults.",
    )

    W_original, W_selection, selection_bins = (
        transform_with_bins(
            X_selection,
            specifications,
            transform_woe,
            original_order,
        )
    )

    original_raw = original_model.predict_proba(
        W_original
    )[:, 1]

    original_metrics = evaluate(
        y_selection,
        original_raw,
    )

    saved_metrics = pd.read_csv(
        baseline_metrics_path
    )

    expected_auc = float(
        saved_metrics.loc[
            saved_metrics["model"]
            == "B2_scorecard_F1",
            "roc_auc",
        ].iloc[0]
    )

    require(
        np.isclose(
            original_metrics["roc_auc"],
            expected_auc,
            atol=1e-6,
            rtol=0,
        ),
        "Original B2 AUC reproduction failed.",
    )

    restored_model = joblib.load(
        model_path
    )

    candidate_raw = restored_model.predict_proba(
        W_selection[retained]
    )[:, 1]

    candidate_metrics = evaluate(
        y_selection,
        candidate_raw,
    )

    selection_points = calculate_table_points(
        selection_bins,
        W_selection,
    )

    reconstructed_raw = points_to_probability(
        selection_points
    )

    selection_error = float(
        np.max(np.abs(
            reconstructed_raw
            - candidate_raw
        ))
    )

    require(
        selection_error <= 1e-12,
        "Model-selection points equivalence failed.",
    )

    require(
        np.isclose(
            roc_auc_score(
                y_selection,
                -selection_points,
            ),
            candidate_metrics["roc_auc"],
            atol=1e-12,
            rtol=0,
        ),
        "Points-based ranking equivalence failed.",
    )

    comparison = pd.DataFrame([
        {
            "model": "B2_scorecard_F1",
            "predictors": 30,
            **original_metrics,
        },
        {
            "model": "B2P_scorecard_F1",
            "predictors": len(retained),
            **candidate_metrics,
        },
    ])

    comparison.to_csv(
        output / "points_scorecard_comparison.csv",
        index=False,
    )

    auc_loss = (
        original_metrics["roc_auc"]
        - candidate_metrics["roc_auc"]
    )

    accepted = bool(
        auc_loss <= MAX_AUC_LOSS
        and (coefficients > 0).all()
    )

    print("\nMODEL-SELECTION PERFORMANCE")
    print("-" * 78)

    print(
        comparison.to_string(
            index=False,
            float_format=lambda v: f"{v:.6f}",
        )
    )

    print("Observed AUC loss:", auc_loss)

    print(
        "Maximum permitted AUC loss:",
        MAX_AUC_LOSS,
    )

    print(
        "Points equivalence maximum error:",
        selection_error,
    )

    print(
        "Scorecard acceptance:",
        "PASS" if accepted else "FAIL",
    )

    # ======================================================
    # 11. Verify unresolved XGBoost questions
    # ======================================================

    xgboost = joblib.load(
        xgboost_path
    )

    xgb_parameters = xgboost.get_params(
        deep=True
    )

    weighting_parameters = {
        key: value
        for key, value in xgb_parameters.items()
        if key.endswith("scale_pos_weight")
        or key.endswith("class_weight")
    }

    for key, value in weighting_parameters.items():

        if key.endswith("scale_pos_weight"):

            require(
                value in (None, 1, 1.0),
                "Unexpected XGBoost positive-class weighting.",
            )

        elif key.endswith("class_weight"):

            require(
                value is None,
                "Unexpected class weighting.",
            )

    source_text = source.read_text(
        encoding="utf-8"
    )

    relevant_source_lines = [
        line.strip()
        for line in source_text.splitlines()
        if any(
            token in line
            for token in [
                "scale_pos_weight",
                "sample_weight",
                "class_weight",
                "GridSearchCV",
                "RandomizedSearchCV",
                "hyperparameter_search",
                "class_resampling",
            ]
        )
    ]

    development_audit = {
        "hyperparameter_search_record":
            freeze.get("hyperparameter_search"),
        "class_resampling_record":
            freeze.get("class_resampling"),
        "saved_weighting_parameters":
            weighting_parameters,
        "relevant_development_source_lines":
            relevant_source_lines,
        "payment_ratio_definition":
            "sum(PAY_AMT1..PAY_AMT6) / "
            "sum(max(BILL_AMT1..BILL_AMT6, 0))",
        "payment_bill_pairing": False,
    }

    save_json(
        output / "development_method_audit.json",
        development_audit,
    )

    print("\nDEVELOPMENT METHOD AUDIT")
    print("-" * 78)

    print(
        "Hyperparameter search record:",
        freeze.get("hyperparameter_search"),
    )

    print(
        "Class resampling record:",
        freeze.get("class_resampling"),
    )

    print(
        "Saved weighting parameters:",
        weighting_parameters,
    )

    print(
        "Individual payment-bill pairing: NO"
    )

    print(
        "Payment ratio: six-month aggregate "
        "payment-to-positive-bill ratio."
    )

    # ======================================================
    # 12. Preserve original evidence and finalise
    # ======================================================

    for path, expected in protected_hashes.items():

        verify(
            Path(path),
            expected,
        )

    manifest = {
        **training_manifest,
        "status": (
            "ACCEPTED"
            if accepted
            else "NOT_ACCEPTED"
        ),
        "original_B2_auc":
            original_metrics["roc_auc"],
        "points_scorecard_auc":
            candidate_metrics["roc_auc"],
        "auc_loss": float(auc_loss),
        "maximum_auc_loss": MAX_AUC_LOSS,
        "model_selection_records": len(y_selection),
        "model_selection_defaults":
            int(y_selection.sum()),
        "scorecard_bin_count":
            len(scorecard_table),
        "base_points": base,
        "points_to_double_odds": PDO,
        "model_selection_pd_equivalence_error":
            selection_error,
        "original_woe_path": str(
            woe_path.relative_to(root)
        ),
        "original_woe_sha256":
            sha256(woe_path),
        "original_feature_order":
            original_order,
        "retained_feature_order":
            retained,
        "points_table_sha256": sha256(
            output / "points_scorecard_table.csv"
        ),
        "scaling_sha256":
            sha256(scaling_path),
        "point_lookup_sha256": sha256(
            output / "point_lookup.json"
        ),
        "xgboost_sha256":
            sha256(xgboost_path),
        "portable_source_sha256":
            sha256(Path(__file__)),
        "original_models_preserved": True,
        "xgboost_retrained": False,
        "calibration_used": False,
        "decision_validation_used": False,
        "holdout_model_evaluation": False,
        "calibration_scorecard": (
            MODEL_NAME if accepted else None
        ),
    }

    manifest_path = (
        output / "points_scorecard_freeze.json"
    )

    save_json(
        manifest_path,
        manifest,
    )

    print("\nPASS: All previous evidence preserved.")

    print("\n" + "=" * 78)
    print("CR2.3 — SCORECARD DEVELOPMENT COMPLETE")
    print("=" * 78)

    print(
        "Status:",
        manifest["status"],
    )

    print("Original predictors: 30")
    print("Final predictors:", len(retained))
    print("Non-positive coefficients: 0")

    print(
        "Maximum retained correlation:",
        maximum_correlation,
    )

    print("VIF target passed:", vif_pass)
    print("Points table: SAVED")
    print("Probability equivalence: VERIFIED")
    print("Original models: PRESERVED")
    print("XGBoost retraining: NO")
    print("Probability calibration: NO")
    print("Decision-validation used: NO")
    print("Final holdout evaluation: NO")

    print("\nFreeze record:", manifest_path)

    print(
        "Freeze SHA-256:",
        sha256(manifest_path),
    )

    if accepted:

        print("\nCR3 AUTHORISED:")
        print("B2P_scorecard_F1")
        print("B4_xgboost_F1")

    else:

        print("\nSTOP: B2P acceptance criteria not met.")
        print("Preserve the failed record.")
        print("Do not change the acceptance criteria.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        required=True,
    )

    args = parser.parse_args()

    main(args.root)
