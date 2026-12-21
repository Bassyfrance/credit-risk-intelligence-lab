
import argparse
import hashlib
import json
import runpy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone


TARGET = "default payment next month"
MODEL_NAME = "B2C_scorecard_F1"

MIN_BIN_SIZE = 100
SMOOTHING = 0.5

MAX_CORRELATION = 0.70
MAX_VIF = 5.0
MAX_AUC_LOSS = 0.015
EQUIVALENCE_TOLERANCE = 1e-12

REMOVED_FEATURES = [
    "payment_change_six_month",
    "prior_status_zero_count",
]

REBINNED_FEATURES = [
    "latest_repayment_status",
    "prior_positive_delay_count",
    "zero_payment_count",
]

EXPECTED_POINTS_FREEZE = (
    "25a50d98a51090b8160f7fb178fba5b203"
    "7e58182580a860ecdcc3c41541641a"
)


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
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


# ==========================================================
# 1. Training-only coarse classing
# ==========================================================

def make_block(values, x, y):

    mask = np.isin(
        x,
        values,
    )

    return {
        "values": [int(v) for v in values],
        "records": int(mask.sum()),
        "defaults": int(y[mask].sum()),
    }


def risk_statistic(block):

    defaults = block["defaults"]

    non_defaults = (
        block["records"] - defaults
    )

    return float(np.log(
        (defaults + SMOOTHING)
        / (non_defaults + SMOOTHING)
    ))


def merge_blocks(a, b):

    return {
        "values":
            a["values"] + b["values"],

        "records":
            a["records"] + b["records"],

        "defaults":
            a["defaults"] + b["defaults"],
    }


def pool_ordered_blocks(
    blocks,
    enforce_monotonic,
    feature,
    audit,
):

    blocks = [
        dict(block)
        for block in blocks
    ]

    # Pool sparse adjacent categories.

    while len(blocks) > 1:

        sparse = [
            i
            for i, block in enumerate(blocks)
            if block["records"] < MIN_BIN_SIZE
        ]

        if not sparse:
            break

        i = sparse[0]

        neighbours = [
            j
            for j in [i - 1, i + 1]
            if 0 <= j < len(blocks)
        ]

        # Choose the adjacent category with the nearest
        # smoothed training log-odds; break ties to the left.

        j = min(
            neighbours,
            key=lambda k: (
                abs(
                    risk_statistic(blocks[i])
                    - risk_statistic(blocks[k])
                ),
                k,
            ),
        )

        left = min(i, j)
        right = max(i, j)

        merged = merge_blocks(
            blocks[left],
            blocks[right],
        )

        audit.append({
            "feature": feature,
            "reason": "sparse_bin",
            "left_values": blocks[left]["values"],
            "right_values": blocks[right]["values"],
            "merged_values": merged["values"],
            "merged_records": merged["records"],
        })

        blocks[left:right + 1] = [
            merged
        ]

    # Pool adjacent violations in smoothed default odds.

    if enforce_monotonic:

        while len(blocks) > 1:

            violation = None

            for i in range(len(blocks) - 1):

                if (
                    risk_statistic(blocks[i])
                    > risk_statistic(blocks[i + 1])
                    + 1e-12
                ):

                    violation = i
                    break

            if violation is None:
                break

            i = violation

            merged = merge_blocks(
                blocks[i],
                blocks[i + 1],
            )

            audit.append({
                "feature": feature,
                "reason": "monotonicity_violation",
                "left_values": blocks[i]["values"],
                "right_values": blocks[i + 1]["values"],
                "merged_values": merged["values"],
                "merged_records": merged["records"],
            })

            blocks[i:i + 2] = [
                merged
            ]

    require(
        all(
            b["records"] >= MIN_BIN_SIZE
            for b in blocks
        ),
        f"Insufficient ordered-bin population: {feature}",
    )

    return blocks


def validate_integer_values(series, allowed):

    values = series.to_numpy(
        dtype=float
    )

    require(
        np.isfinite(values).all(),
        f"Missing or invalid category: {series.name}",
    )

    require(
        np.equal(
            values,
            np.floor(values),
        ).all(),
        f"Non-integer category: {series.name}",
    )

    values = values.astype(int)

    require(
        set(np.unique(values)).issubset(
            set(allowed)
        ),
        f"Unexpected category: {series.name}",
    )

    return values


def fit_coarse_woe(
    X,
    y,
):

    y = np.asarray(
        y,
        dtype=int,
    )

    audit = []
    specifications = {}

    for feature in REBINNED_FEATURES:

        if feature == "latest_repayment_status":

            allowed = list(
                range(-2, 9)
            )

            x = validate_integer_values(
                X[feature],
                allowed,
            )

            # Preserve non-positive PAY_0 codes as
            # distinct categories without declaring their
            # economic risk order.

            nominal_blocks = [
                make_block([v], x, y)
                for v in [-2, -1, 0]
            ]

            require(
                all(
                    b["records"] >= MIN_BIN_SIZE
                    for b in nominal_blocks
                ),
                "A nominal PAY_0 category is too sparse.",
            )

            ordered_blocks = [
                make_block([1], x, y),
                make_block([2], x, y),
                make_block(
                    list(range(3, 9)),
                    x,
                    y,
                ),
            ]

            audit.append({
                "feature": feature,
                "reason": "predefined_severe_delay_pool",
                "merged_values": list(range(3, 9)),
                "merged_records":
                    ordered_blocks[-1]["records"],
            })

            ordered_blocks = pool_ordered_blocks(
                ordered_blocks,
                True,
                feature,
                audit,
            )

            blocks = (
                nominal_blocks
                + ordered_blocks
            )

            monotonic_start = 3

        else:

            maximum = (
                5
                if feature
                == "prior_positive_delay_count"
                else 6
            )

            allowed = list(
                range(maximum + 1)
            )

            x = validate_integer_values(
                X[feature],
                allowed,
            )

            initial = [
                make_block([v], x, y)
                for v in allowed
            ]

            enforce = (
                feature
                == "prior_positive_delay_count"
            )

            blocks = pool_ordered_blocks(
                initial,
                enforce,
                feature,
                audit,
            )

            monotonic_start = (
                0 if enforce else None
            )

        require(
            sum(
                b["records"]
                for b in blocks
            ) == len(y),
            "Coarse bin coverage mismatch.",
        )

        k = len(blocks)

        total_defaults = int(
            y.sum()
        )

        total_non_defaults = int(
            len(y) - total_defaults
        )

        iv = 0.0

        for block in blocks:

            defaults = block[
                "defaults"
            ]

            non_defaults = (
                block["records"]
                - defaults
            )

            bad_dist = (
                defaults + SMOOTHING
            ) / (
                total_defaults
                + SMOOTHING * k
            )

            good_dist = (
                non_defaults + SMOOTHING
            ) / (
                total_non_defaults
                + SMOOTHING * k
            )

            woe = float(np.log(
                bad_dist / good_dist
            ))

            values = block["values"]

            label = (
                str(values[0])
                if len(values) == 1
                else f"{values[0]}_to_{values[-1]}"
            )

            block["bin"] = label

            block["non_defaults"] = non_defaults

            block["observed_default_rate"] = (
                defaults / block["records"]
            )

            block["woe"] = woe

            iv += (
                bad_dist - good_dist
            ) * woe

        if monotonic_start is not None:

            ordered_woe = np.array([
                b["woe"]
                for b in blocks[monotonic_start:]
            ])

            require(
                (np.diff(ordered_woe)
                 >= -1e-12).all(),
                f"Monotonicity failed: {feature}",
            )

        specifications[feature] = {
            "allowed_values": allowed,
            "blocks": blocks,
            "information_value": float(iv),
            "monotonic_start": monotonic_start,
            "minimum_bin_size": MIN_BIN_SIZE,
        }

    return specifications, audit


# ==========================================================
# 2. Portable frozen coarse-WoE transformation
# ==========================================================

def apply_coarse_woe(
    X,
    W_original,
    bins_original,
    coarse_specifications,
    retained,
):

    W = W_original.copy()

    bins = bins_original.copy()

    for feature, spec in (
        coarse_specifications.items()
    ):

        values = validate_integer_values(
            X[feature],
            spec["allowed_values"],
        )

        woe_map = {}
        bin_map = {}

        for block in spec["blocks"]:

            for value in block["values"]:

                woe_map[value] = block["woe"]
                bin_map[value] = block["bin"]

        series = pd.Series(
            values,
            index=X.index,
        )

        W[feature] = series.map(
            woe_map
        )

        bins[feature] = series.map(
            bin_map
        )

    W = W[retained]

    bins = bins[retained]

    require(
        np.isfinite(
            W.to_numpy()
        ).all(),
        "Invalid transformed WoE.",
    )

    require(
        not bins.isna().any().any(),
        "Missing coarse bin assignments.",
    )

    return W, bins


# ==========================================================
# 3. Main pipeline
# ==========================================================

def main(root):

    root = Path(root)

    output = root / "reports/stage2_4"

    model_dir = (
        root / "models/development_coarse"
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
            output / "coarse_scorecard_freeze.json"
        ).exists(),
        "A completed CR2.4 freeze already exists.",
    )

    print("=" * 78)
    print("CR2.4 — COARSE-CLASSED POINTS SCORECARD")
    print("=" * 78)

    # ------------------------------------------------------
    # Verify previous evidence
    # ------------------------------------------------------

    prior_dir = root / "reports/stage2_3"

    prior_freeze_path = (
        prior_dir / "points_scorecard_freeze.json"
    )

    verify(
        prior_freeze_path,
        EXPECTED_POINTS_FREEZE,
    )

    prior = read_json(
        prior_freeze_path
    )

    require(
        prior["status"] == "ACCEPTED",
        "B2P not accepted.",
    )

    development_freeze_path = (
        root / "reports/stage2"
        / "development_freeze.json"
    )

    development = read_json(
        development_freeze_path
    )

    reduction = read_json(
        root / "reports/stage2_2"
        / "scorecard_reduction_manifest.json"
    )

    raw = (
        root / "data/raw"
        / "default of credit card clients.xls"
    )

    partition_path = (
        root / "data/partitions"
        / "frozen_partition_assignments.csv"
    )

    features_path = (
        root / "data/features"
        / "F1_sql_engineered_features_v2.parquet"
    )

    development_source = (
        root / "pipeline/stage2_development.py"
    )

    points_source = (
        root / "pipeline/stage2_3_points_scorecard.py"
    )

    prior_model_path = (
        root / prior["model_path"]
    )

    original_model_path = (
        root / "models/development/B2_scorecard_F1.joblib"
    )

    xgboost_path = (
        root / "models/development/B4_xgboost_F1.joblib"
    )

    woe_path = (
        root / prior["original_woe_path"]
    )

    prior_table_path = (
        prior_dir / "points_scorecard_table.csv"
    )

    prior_lookup_path = (
        prior_dir / "point_lookup.json"
    )

    prior_scaling_path = (
        prior_dir / "scorecard_scaling.json"
    )

    baseline_path = (
        root / "reports/stage2/baseline_metrics.csv"
    )

    checks = [
        (raw, development["source_sha256"]),
        (
            partition_path,
            development["partition_sha256"],
        ),
        (
            features_path,
            development["F1_sha256"],
        ),
        (
            development_source,
            development["development_source_sha256"],
        ),
        (
            points_source,
            prior["portable_source_sha256"],
        ),
        (
            prior_model_path,
            prior["model_sha256"],
        ),
        (
            original_model_path,
            reduction["original_model_sha256"],
        ),
        (
            xgboost_path,
            prior["xgboost_sha256"],
        ),
        (
            woe_path,
            prior["original_woe_sha256"],
        ),
        (
            prior_table_path,
            prior["points_table_sha256"],
        ),
        (
            prior_lookup_path,
            prior["point_lookup_sha256"],
        ),
        (
            prior_scaling_path,
            prior["scaling_sha256"],
        ),
        (
            baseline_path,
            development["metrics_sha256"],
        ),
    ]

    for path, expected in checks:

        verify(path, expected)

    protected = {
        str(path): sha256(path)
        for path, _ in checks
    }

    protected[str(prior_freeze_path)] = sha256(
        prior_freeze_path
    )

    protected[str(development_freeze_path)] = sha256(
        development_freeze_path
    )

    print("PASS: Prior scorecard evidence verified.")
    print("PASS: Original B2, B2P and XGBoost verified.")

    # ------------------------------------------------------
    # Freeze CR2.4 policy
    # ------------------------------------------------------

    policy = {
        "minimum_ordered_bin_size": MIN_BIN_SIZE,
        "woe_smoothing": SMOOTHING,
        "removed_features": REMOVED_FEATURES,
        "rebinned_features": REBINNED_FEATURES,
        "PAY_0_nominal_codes": [-2, -1, 0],
        "PAY_0_initial_positive_bins": [
            [1],
            [2],
            list(range(3, 9)),
        ],
        "monotonic_features": [
            "latest_repayment_status_positive_codes",
            "prior_positive_delay_count",
        ],
        "zero_payment_count_monotonicity":
            "not_imposed",
        "max_bill_amount": "retained",
        "maximum_absolute_correlation":
            MAX_CORRELATION,
        "maximum_vif_exclusive": MAX_VIF,
        "required_coefficient_sign":
            "strictly_positive",
        "maximum_auc_loss_vs_B2":
            MAX_AUC_LOSS,
        "probability_equivalence_tolerance":
            EQUIVALENCE_TOLERANCE,
        "classifier_fits": 1,
        "training_only_binning": True,
        "acceptance_partition": "model_selection",
        "failure_policy": "retain_B2P",
    }

    policy_path = (
        output / "coarse_scorecard_policy.json"
    )

    if policy_path.exists():

        require(
            read_json(policy_path) == policy,
            "Existing CR2.4 policy differs.",
        )

    else:

        save_json(
            policy_path,
            policy,
        )

    print("PASS: CR2.4 policy frozen.")

    # ------------------------------------------------------
    # Load reusable verified functions
    # ------------------------------------------------------

    dev = runpy.run_path(
        str(development_source)
    )

    p = runpy.run_path(
        str(points_source)
    )

    transform_woe = dev["transform_woe"]

    transform_with_bins = p[
        "transform_with_bins"
    ]

    evaluate = p["evaluate"]

    calculate_vif = p["calculate_vif"]

    logit_to_points = p["logit_to_points"]

    points_to_probability = p[
        "points_to_probability"
    ]

    base_points = p["base_points"]

    factor = float(p["FACTOR"])

    specifications = read_json(
        woe_path
    )

    retained = [
        feature
        for feature in prior[
            "retained_feature_order"
        ]
        if feature not in REMOVED_FEATURES
    ]

    require(
        len(retained) == 11,
        "Expected 11 retained predictors.",
    )

    assignments = pd.read_csv(
        partition_path
    )

    def load_partition(name, count, defaults):

        ids = assignments.loc[
            assignments["partition"] == name,
            "ID",
        ].tolist()

        require(
            len(ids) == count,
            f"Incorrect population: {name}",
        )

        labels = pd.read_excel(
            raw,
            header=1,
            usecols=["ID", TARGET],
        )

        labels = labels.loc[
            labels["ID"].isin(ids)
        ].set_index("ID")

        X = pd.read_parquet(
            features_path,
            filters=[("ID", "in", ids)],
        ).set_index("ID")

        require(
            X.index.is_unique
            and set(X.index) == set(ids),
            "Feature inventory mismatch.",
        )

        X = X.loc[ids]

        y = labels.loc[
            ids,
            TARGET,
        ].astype(int)

        require(
            int(y.sum()) == defaults,
            f"Incorrect defaults: {name}",
        )

        require(
            X.shape[1] == 30,
            "Incorrect raw engineered feature count.",
        )

        require(
            not {
                "SEX", "AGE", "EDUCATION",
                "MARRIAGE", "ID", TARGET,
            }.intersection(X.columns),
            "Forbidden predictor detected.",
        )

        return X, y

    # ------------------------------------------------------
    # Training-only binning
    # ------------------------------------------------------

    X_train, y_train = load_partition(
        "train",
        17959,
        3967,
    )

    _, W_original, bins_original = (
        transform_with_bins(
            X_train,
            specifications,
            transform_woe,
            prior["original_feature_order"],
        )
    )

    coarse_spec, merge_audit = fit_coarse_woe(
        X_train,
        y_train,
    )

    coarse_path = (
        output / "coarse_woe_specifications.json"
    )

    save_json(
        coarse_path,
        coarse_spec,
    )

    pd.DataFrame(merge_audit).to_csv(
        output / "coarse_bin_merge_audit.csv",
        index=False,
    )

    print("\nCOARSE BINNING RESULTS")
    print("-" * 78)

    bin_summary = []

    for feature, spec in coarse_spec.items():

        for block in spec["blocks"]:

            bin_summary.append({
                "feature": feature,
                "bin": block["bin"],
                "records": block["records"],
                "defaults": block["defaults"],
                "default_rate":
                    block["observed_default_rate"],
                "woe": block["woe"],
                "information_value":
                    spec["information_value"],
            })

    bin_summary = pd.DataFrame(
        bin_summary
    )

    bin_summary.to_csv(
        output / "coarse_bin_summary.csv",
        index=False,
    )

    print(
        bin_summary.to_string(
            index=False,
            float_format=lambda v: f"{v:.6f}",
        )
    )

    print("PASS: Sparse ordered bins pooled.")
    print("PASS: Required WoE monotonicity verified.")

    W_train, train_bins = apply_coarse_woe(
        X_train,
        W_original,
        bins_original,
        coarse_spec,
        retained,
    )

    # ------------------------------------------------------
    # Exactly one scorecard fit
    # ------------------------------------------------------

    original_model = joblib.load(
        original_model_path
    )

    candidate = clone(
        original_model
    )

    candidate.fit(
        W_train,
        y_train,
    )

    coefficients = pd.Series(
        candidate.coef_.reshape(-1),
        index=retained,
    )

    signs_pass = bool(
        (coefficients > 0).all()
    )

    correlation = W_train.corr()

    correlations = np.abs(
        correlation.to_numpy()
    )

    require(
        np.isfinite(correlations).all(),
        "Undefined predictor correlation.",
    )

    np.fill_diagonal(
        correlations,
        0,
    )

    max_correlation = float(
        correlations.max()
    )

    correlation_pass = (
        max_correlation
        <= MAX_CORRELATION + 1e-12
    )

    correlation.to_csv(
        output / "final_woe_correlation.csv"
    )

    vif = calculate_vif(
        W_train
    )

    vif.to_csv(
        output / "variance_inflation_factors.csv",
        index=False,
    )

    max_vif = float(
        vif["vif"].max()
    )

    vif_pass = (
        max_vif < MAX_VIF
    )

    # The unchanged WoE features retain their original
    # training-derived IV. Recalculate IV for rebinned features.

    prior_table = pd.read_csv(
        prior_table_path
    )

    iv_lookup = (
        prior_table.groupby("feature")
        ["information_value"]
        .first()
        .to_dict()
    )

    for feature, spec in coarse_spec.items():

        iv_lookup[feature] = (
            spec["information_value"]
        )

    coefficient_table = pd.DataFrame({
        "feature": retained,
        "information_value": [
            iv_lookup[f]
            for f in retained
        ],
        "coefficient": coefficients.to_numpy(),
    }).merge(
        vif,
        on="feature",
    )

    coefficient_table.to_csv(
        output / "coarse_scorecard_coefficients.csv",
        index=False,
    )

    print("\nFINAL COEFFICIENTS")
    print("-" * 78)

    print(
        coefficient_table.to_string(
            index=False,
            float_format=lambda v: f"{v:.6f}",
        )
    )

    print("All coefficients positive:", signs_pass)
    print("Maximum absolute correlation:", max_correlation)
    print("Maximum VIF:", max_vif)

    # ------------------------------------------------------
    # Exact points table
    # ------------------------------------------------------

    intercept = float(
        candidate.intercept_[0]
    )

    base = float(
        base_points(intercept)
    )

    lookup = {}
    point_rows = []

    for feature in retained:

        beta = float(
            coefficients[feature]
        )

        lookup[feature] = {}

        data = pd.DataFrame({
            "bin": train_bins[
                feature
            ].to_numpy(),

            "woe": W_train[
                feature
            ].to_numpy(),

            "target": y_train.to_numpy(),
        })

        for bin_name, group in data.groupby(
            "bin"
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
                "Inconsistent bin-level WoE.",
            )

            woe = float(
                woe_values[0]
            )

            exact_points = float(
                -factor * beta * woe
            )

            lookup[
                feature
            ][str(bin_name)] = exact_points

            point_rows.append({
                "feature": feature,
                "bin": str(bin_name),
                "training_records": len(group),
                "training_defaults": int(
                    group["target"].sum()
                ),
                "training_non_defaults": int(
                    len(group)
                    - group["target"].sum()
                ),
                "default_rate": float(
                    group["target"].mean()
                ),
                "information_value": float(
                    iv_lookup[feature]
                ),
                "woe": woe,
                "coefficient": beta,
                "exact_points": exact_points,
                "display_points": int(
                    np.rint(exact_points)
                ),
            })

    table = pd.DataFrame(
        point_rows
    )

    table_path = (
        output / "coarse_points_table.csv"
    )

    table.to_csv(
        table_path,
        index=False,
    )

    require(
        table.groupby("feature")[
            "training_records"
        ].sum().eq(
            len(y_train)
        ).all(),
        "Scorecard bin coverage failed.",
    )

    lookup_path = (
        output / "point_lookup.json"
    )

    save_json(
        lookup_path,
        lookup,
    )

    scaling = {
        "reference_score": 600,
        "reference_good_bad_odds": 20,
        "points_to_double_odds": 20,
        "factor": factor,
        "logistic_intercept": intercept,
        "base_points_exact": base,
        "base_points_display": int(
            np.rint(base)
        ),
        "rounding_policy":
            "integer display only",
        "coarse_unknown_category_policy":
            "reject",
        "original_woe_unknown_policy":
            "neutral WoE and zero points",
    }

    scaling_path = (
        output / "scorecard_scaling.json"
    )

    save_json(
        scaling_path,
        scaling,
    )

    def reconstruct_points(W, bins):

        scores = np.full(
            len(W),
            base,
            dtype=float,
        )

        for feature in retained:

            contribution = bins[
                feature
            ].map(
                lookup[feature]
            )

            missing = contribution.isna()

            if missing.any():

                require(
                    feature not in REBINNED_FEATURES,
                    "Unknown coarse bin.",
                )

                require(
                    np.allclose(
                        W.loc[missing, feature],
                        0,
                        atol=1e-12,
                        rtol=0,
                    ),
                    "Unexpected unknown-bin WoE.",
                )

            scores += (
                contribution.fillna(0).to_numpy()
            )

        return scores

    train_points = reconstruct_points(
        W_train,
        train_bins,
    )

    require(
        np.allclose(
            train_points,
            logit_to_points(
                candidate.decision_function(W_train)
            ),
            atol=1e-9,
            rtol=0,
        ),
        "Training score reconstruction failed.",
    )

    train_error = float(np.max(np.abs(
        points_to_probability(train_points)
        - candidate.predict_proba(W_train)[:, 1]
    )))

    require(
        train_error <= EQUIVALENCE_TOLERANCE,
        "Training probability equivalence failed.",
    )

    print("PASS: Exact points reconstruction.")
    print("Training PD equivalence error:", train_error)

    # ------------------------------------------------------
    # Freeze model before accessing model selection
    # ------------------------------------------------------

    model_path = (
        model_dir / f"{MODEL_NAME}.joblib"
    )

    joblib.dump(
        candidate,
        model_path,
    )

    training_freeze = {
        "model": MODEL_NAME,
        "model_sha256": sha256(model_path),
        "model_path": str(
            model_path.relative_to(root)
        ),
        "retained_features": retained,
        "policy_sha256": sha256(policy_path),
        "coarse_specifications_sha256":
            sha256(coarse_path),
        "classifier_fits": 1,
        "training_pd_error": train_error,
        "all_coefficients_positive": signs_pass,
        "correlation_pass": bool(correlation_pass),
        "vif_pass": bool(vif_pass),
        "model_selection_used_for_fitting": False,
    }

    save_json(
        output / "training_candidate_freeze.json",
        training_freeze,
    )

    print("PASS: Training candidate frozen.")

    # ------------------------------------------------------
    # One model-selection comparison
    # ------------------------------------------------------

    X_sel, y_sel = load_partition(
        "model_selection",
        2984,
        623,
    )

    W_base, W_full, bins_full = (
        transform_with_bins(
            X_sel,
            specifications,
            transform_woe,
            prior["original_feature_order"],
        )
    )

    W_sel, bins_sel = apply_coarse_woe(
        X_sel,
        W_full,
        bins_full,
        coarse_spec,
        retained,
    )

    original_scores = original_model.predict_proba(
        W_base
    )[:, 1]

    original_metrics = evaluate(
        y_sel,
        original_scores,
    )

    baseline = pd.read_csv(
        baseline_path
    )

    expected_auc = float(
        baseline.loc[
            baseline["model"]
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

    restored = joblib.load(
        model_path
    )

    candidate_scores = restored.predict_proba(
        W_sel
    )[:, 1]

    candidate_metrics = evaluate(
        y_sel,
        candidate_scores,
    )

    prior_model = joblib.load(
        prior_model_path
    )

    prior_scores = prior_model.predict_proba(
        W_full[
            prior["retained_feature_order"]
        ]
    )[:, 1]

    prior_metrics = evaluate(
        y_sel,
        prior_scores,
    )

    selection_points = reconstruct_points(
        W_sel,
        bins_sel,
    )

    selection_error = float(
        np.max(np.abs(
            points_to_probability(selection_points)
            - candidate_scores
        ))
    )

    require(
        selection_error <= EQUIVALENCE_TOLERANCE,
        "Selection probability equivalence failed.",
    )

    auc_loss = float(
        original_metrics["roc_auc"]
        - candidate_metrics["roc_auc"]
    )

    comparison = pd.DataFrame([
        {
            "model": "B2_scorecard_F1",
            "predictors": 30,
            **original_metrics,
        },
        {
            "model": "B2P_scorecard_F1",
            "predictors": 13,
            **prior_metrics,
        },
        {
            "model": MODEL_NAME,
            "predictors": len(retained),
            **candidate_metrics,
        },
    ])

    comparison.to_csv(
        output / "coarse_scorecard_comparison.csv",
        index=False,
    )

    accepted = bool(
        signs_pass
        and correlation_pass
        and vif_pass
        and auc_loss <= MAX_AUC_LOSS
    )

    print("\nMODEL-SELECTION COMPARISON")
    print("-" * 78)

    print(
        comparison.to_string(
            index=False,
            float_format=lambda v: f"{v:.6f}",
        )
    )

    print("AUC loss:", auc_loss)
    print("Maximum allowed AUC loss:", MAX_AUC_LOSS)

    print(
        "Points probability error:",
        selection_error,
    )

    # ------------------------------------------------------
    # Final evidence freeze
    # ------------------------------------------------------

    for path, expected in protected.items():

        verify(
            Path(path),
            expected,
        )

    selected_scorecard = (
        MODEL_NAME
        if accepted
        else "B2P_scorecard_F1"
    )

    manifest = {
        **training_freeze,
        "status": (
            "ACCEPTED"
            if accepted
            else "NOT_ACCEPTED"
        ),
        "calibration_scorecard":
            selected_scorecard,
        "original_feature_order":
            prior["original_feature_order"],
        "retained_feature_order":
            retained,
        "removed_features":
            REMOVED_FEATURES,
        "rebinned_features":
            REBINNED_FEATURES,
        "coarse_specifications_path":
            str(coarse_path.relative_to(root)),
        "original_woe_path":
            str(woe_path.relative_to(root)),
        "original_woe_sha256":
            sha256(woe_path),
        "original_B2_auc":
            original_metrics["roc_auc"],
        "candidate_auc":
            candidate_metrics["roc_auc"],
        "auc_loss": auc_loss,
        "maximum_correlation":
            max_correlation,
        "maximum_vif": (
            max_vif
            if np.isfinite(max_vif)
            else None
        ),
        "selection_pd_equivalence_error":
            selection_error,
        "points_table_sha256":
            sha256(table_path),
        "point_lookup_sha256":
            sha256(lookup_path),
        "scaling_sha256":
            sha256(scaling_path),
        "xgboost_sha256":
            sha256(xgboost_path),
        "portable_source_sha256":
            sha256(Path(__file__)),
        "previous_points_freeze_sha256":
            sha256(prior_freeze_path),
        "original_models_preserved": True,
        "xgboost_retraining": False,
        "calibration_used": False,
        "decision_validation_used": False,
        "holdout_model_evaluation": False,
    }

    manifest_path = (
        output / "coarse_scorecard_freeze.json"
    )

    save_json(
        manifest_path,
        manifest,
    )

    print("\nPASS: Previous evidence preserved.")

    print("\n" + "=" * 78)
    print("CR2.4 — FINAL COARSE SCORECARD REVIEW")
    print("=" * 78)

    print(
        "Status:",
        manifest["status"],
    )

    print("Original predictors: 30")
    print("B2P predictors: 13")
    print("B2C predictors:", len(retained))

    print(
        "Non-positive coefficients:",
        int((coefficients <= 0).sum()),
    )

    print("Sparse-bin screening: COMPLETE")
    print("Required monotonicity: VERIFIED")
    print("Correlation acceptance:", correlation_pass)
    print("VIF acceptance:", vif_pass)
    print("AUC loss:", auc_loss)
    print("Points equivalence: VERIFIED")
    print("Original models: PRESERVED")
    print("XGBoost retraining: NO")
    print("Calibration used: NO")
    print("Decision-validation used: NO")
    print("Holdout evaluation: NO")

    print(
        "\nSelected calibration scorecard:",
        selected_scorecard,
    )

    print("XGBoost challenger: B4_xgboost_F1")

    print("\nFreeze record:", manifest_path)

    print(
        "Freeze SHA-256:",
        sha256(manifest_path),
    )

    if accepted:

        print("\nB2C accepted. Proceed to CR3.")

    else:

        print(
            "\nB2C not accepted. Preserve the experiment."
        )

        print(
            "B2P remains the scorecard candidate."
        )

    print(
        "No further scorecard optimisation authorised."
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        required=True,
    )

    args = parser.parse_args()

    main(args.root)
