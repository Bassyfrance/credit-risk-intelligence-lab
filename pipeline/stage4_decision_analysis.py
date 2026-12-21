
import argparse
import hashlib
import json
import runpy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_curve,
)


REFERENCE = "B2C_scorecard_F1"
CHALLENGER = "B4_xgboost_F1"

COST_RATIOS = [3, 5, 10]
PRIMARY_RATIO = 5

N_BOOTSTRAP = 2000
SEED = 2027

MIN_COST_REDUCTION = 0.05
MAX_BRIER_DISADVANTAGE = 0.005

TARGET = "default payment next month"

EXPECTED_CALIBRATION_FREEZE = (
    "b038cb65f0c0f113990a4db351f4bfc3b"
    "729dc0f8805435888d5268cb825b2d4"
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


def safe_divide(a, b):

    return float(a / b) if b else np.nan


# ==========================================================
# 1. Frozen model inference
# ==========================================================

def frozen_decision_predictions(root):

    root = Path(root)

    calibration_path = (
        root / "reports/stage3_final"
        / "calibration_freeze.json"
    )

    verify(
        calibration_path,
        EXPECTED_CALIBRATION_FREEZE,
    )

    calibration = read_json(
        calibration_path
    )

    coarse_dir = root / "reports/stage2_4"

    coarse_path = (
        coarse_dir / "coarse_scorecard_freeze.json"
    )

    verify(
        coarse_path,
        calibration[
            "coarse_scorecard_freeze_sha256"
        ],
    )

    coarse = read_json(coarse_path)

    require(
        coarse["calibration_scorecard"] == REFERENCE,
        "Incorrect reference scorecard.",
    )

    prior_path = (
        root / "reports/stage2_3"
        / "points_scorecard_freeze.json"
    )

    verify(
        prior_path,
        coarse["previous_points_freeze_sha256"],
    )

    prior = read_json(prior_path)

    development_path = (
        root / "reports/stage2"
        / "development_freeze.json"
    )

    development = read_json(
        development_path
    )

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

    dev_source = (
        root / "pipeline/stage2_development.py"
    )

    points_source = (
        root / "pipeline/stage2_3_points_scorecard.py"
    )

    coarse_source = (
        root / "pipeline/stage2_4_coarse_scorecard.py"
    )

    cal_source = (
        root / "pipeline/stage3_final_calibration.py"
    )

    scorecard_path = (
        root / coarse["model_path"]
    )

    xgboost_path = (
        root / "models/development/B4_xgboost_F1.joblib"
    )

    woe_path = (
        root / coarse["original_woe_path"]
    )

    coarse_spec_path = (
        root / coarse["coarse_specifications_path"]
    )

    checks = [
        (
            raw,
            development["source_sha256"],
        ),
        (
            partitions,
            development["partition_sha256"],
        ),
        (
            features,
            development["F1_sha256"],
        ),
        (
            dev_source,
            development["development_source_sha256"],
        ),
        (
            points_source,
            prior["portable_source_sha256"],
        ),
        (
            coarse_source,
            coarse["portable_source_sha256"],
        ),
        (
            cal_source,
            calibration["portable_source_sha256"],
        ),
        (
            scorecard_path,
            calibration["scorecard_sha256"],
        ),
        (
            xgboost_path,
            calibration["xgboost_sha256"],
        ),
        (
            woe_path,
            coarse["original_woe_sha256"],
        ),
        (
            coarse_spec_path,
            coarse["coarse_specifications_sha256"],
        ),
    ]

    for path, expected in checks:

        verify(path, expected)

    protected = {
        str(path): sha256(path)
        for path, _ in checks
    }

    for path in [
        calibration_path,
        coarse_path,
        prior_path,
        development_path,
    ]:

        protected[str(path)] = sha256(path)

    assignments = pd.read_csv(partitions)

    decision = assignments.loc[
        assignments["partition"]
        == "decision_validation"
    ].copy()

    require(
        len(decision) == 2985
        and decision["ID"].is_unique,
        "Incorrect decision-validation population.",
    )

    ids = decision["ID"].tolist()

    groups = decision["profile_group"].to_numpy()

    require(
        not pd.isna(groups).any(),
        "Missing profile group.",
    )

    labels = pd.read_excel(
        raw,
        header=1,
        usecols=["ID", TARGET],
    )

    labels = labels.loc[
        labels["ID"].isin(ids)
    ].set_index("ID")

    y = labels.loc[
        ids,
        TARGET,
    ].to_numpy(dtype=int)

    require(
        int(y.sum()) == 654,
        "Incorrect default count.",
    )

    X = pd.read_parquet(
        features,
        filters=[
            ("ID", "in", ids)
        ],
    ).set_index("ID")

    require(
        X.index.is_unique
        and set(X.index) == set(ids),
        "Decision feature inventory mismatch.",
    )

    X = X.loc[ids]

    require(
        X.shape == (2985, 30),
        "Unexpected feature dimensions.",
    )

    require(
        not {
            "ID", "SEX", "AGE", "MARRIAGE",
            "EDUCATION", TARGET,
        }.intersection(X.columns),
        "Forbidden model predictor.",
    )

    dev = runpy.run_path(str(dev_source))
    pts = runpy.run_path(str(points_source))
    cc = runpy.run_path(str(coarse_source))
    cal = runpy.run_path(str(cal_source))

    _, W_original, bins_original = (
        pts["transform_with_bins"](
            X,
            read_json(woe_path),
            dev["transform_woe"],
            coarse["original_feature_order"],
        )
    )

    retained = coarse["retained_feature_order"]

    W, _ = cc["apply_coarse_woe"](
        X,
        W_original,
        bins_original,
        read_json(coarse_spec_path),
        retained,
    )

    scorecard = joblib.load(scorecard_path)

    require(
        list(scorecard.feature_names_in_)
        == retained,
        "Scorecard feature order mismatch.",
    )

    xgboost = joblib.load(xgboost_path)

    raw_scores = {
        REFERENCE:
            scorecard.predict_proba(W)[:, 1],

        CHALLENGER:
            xgboost.predict_proba(X)[:, 1],
    }

    probabilities = {}

    for model, scores in raw_scores.items():

        artifact = calibration[
            "calibrator_artifacts"
        ][model]

        artifact_path = root / artifact["path"]

        verify(
            artifact_path,
            artifact["sha256"],
        )

        protected[str(artifact_path)] = sha256(
            artifact_path
        )

        fitted = joblib.load(
            artifact_path
        )

        probabilities[model] = (
            cal["apply_calibrator"](
                fitted,
                scores,
            )
        )

    return (
        ids,
        y,
        groups,
        probabilities,
        protected,
    )


# ==========================================================
# 2. Decision policy and cost calculations
# ==========================================================

def theoretical_threshold(ratio):

    return 1 / (ratio + 1)


def decision_cost_vector(y, p, threshold, ratio):

    y = np.asarray(y, dtype=int)

    decline = p >= threshold

    return (
        ratio * ((y == 1) & ~decline)
        + ((y == 0) & decline)
    ).astype(float)


def decision_metrics(y, p, ratio, threshold):

    decline = p >= threshold
    approve = ~decline

    tp = int(((y == 1) & decline).sum())
    fp = int(((y == 0) & decline).sum())
    fn = int(((y == 1) & approve).sum())
    tn = int(((y == 0) & approve).sum())

    observed_cost = ratio * fn + fp

    model_expected_cost = np.where(
        approve,
        ratio * p,
        1 - p,
    )

    return {
        "hypothetical_approvals":
            int(approve.sum()),

        "hypothetical_declines":
            int(decline.sum()),

        "approval_rate":
            float(approve.mean()),

        "default_rate_among_approved":
            safe_divide(fn, tn + fn),

        "defaulting_clients_approved": fn,

        "non_defaulting_clients_declined": fp,

        "detected_defaults": tp,

        "non_defaulting_clients_approved": tn,

        "precision":
            safe_divide(tp, tp + fp),

        "recall":
            safe_divide(tp, tp + fn),

        "specificity":
            safe_divide(tn, tn + fp),

        "observed_cost_total":
            float(observed_cost),

        "observed_cost_per_1000":
            float(1000 * observed_cost / len(y)),

        "model_expected_cost_per_1000":
            float(1000 * model_expected_cost.mean()),
    }


# ==========================================================
# 3. Empirical optimum: retrospective diagnostic only
# ==========================================================

def empirical_optimum(y, p, ratio):

    fpr, tpr, thresholds = roc_curve(
        y,
        p,
        drop_intermediate=False,
    )

    defaults = int(y.sum())

    non_defaults = len(y) - defaults

    tp = np.rint(
        tpr * defaults
    ).astype(int)

    fp = np.rint(
        fpr * non_defaults
    ).astype(int)

    fn = defaults - tp

    costs = ratio * fn + fp

    # Infinite ROC threshold represents approve-all.

    thresholds = np.where(
        np.isinf(thresholds),
        np.nextafter(1.0, np.inf),
        thresholds,
    )

    best = np.flatnonzero(
        costs == costs.min()
    )

    theory = theoretical_threshold(ratio)

    # Deterministic tie-breaking:
    # closest threshold to theoretical policy.

    index = sorted(
        best,
        key=lambda i: (
            abs(thresholds[i] - theory),
            -thresholds[i],
        ),
    )[0]

    return float(thresholds[index])


# ==========================================================
# 4. Paired financial-profile cluster bootstrap
# ==========================================================

def paired_cost_bootstrap(
    y,
    probabilities,
    groups,
    ratio,
):

    threshold = theoretical_threshold(ratio)

    reference_losses = decision_cost_vector(
        y,
        probabilities[REFERENCE],
        threshold,
        ratio,
    )

    challenger_losses = decision_cost_vector(
        y,
        probabilities[CHALLENGER],
        threshold,
        ratio,
    )

    unique, inverse = np.unique(
        groups,
        return_inverse=True,
    )

    number_groups = len(unique)

    group_counts = np.bincount(inverse)

    reference_group_cost = np.bincount(
        inverse,
        weights=reference_losses,
    )

    challenger_group_cost = np.bincount(
        inverse,
        weights=challenger_losses,
    )

    rng = np.random.default_rng(SEED)

    differences = []

    relative_reductions = []

    for _ in range(N_BOOTSTRAP):

        sample = rng.integers(
            0,
            number_groups,
            size=number_groups,
        )

        n = group_counts[sample].sum()

        a = reference_group_cost[sample].sum()

        b = challenger_group_cost[sample].sum()

        differences.append(
            1000 * (a - b) / n
        )

        if a > 0:

            relative_reductions.append(
                (a - b) / a
            )

    require(
        len(relative_reductions) == N_BOOTSTRAP,
        "Zero reference cost in bootstrap replicate.",
    )

    observed_difference = float(
        1000 * (
            reference_losses.mean()
            - challenger_losses.mean()
        )
    )

    reference_total = reference_losses.sum()

    require(
        reference_total > 0,
        "Relative cost reduction undefined.",
    )

    relative = float(
        (
            reference_total
            - challenger_losses.sum()
        ) / reference_total
    )

    difference_ci = np.percentile(
        differences, [2.5, 97.5]
    )

    relative_ci = np.percentile(
        relative_reductions, [2.5, 97.5]
    )

    return {
        "cost_ratio": ratio,

        "profile_groups": number_groups,

        "bootstrap_repetitions": N_BOOTSTRAP,

        "cost_reduction_per_1000":
            observed_difference,

        "cost_reduction_ci_lower":
            float(difference_ci[0]),

        "cost_reduction_ci_upper":
            float(difference_ci[1]),

        "relative_cost_reduction":
            relative,

        "relative_ci_lower":
            float(relative_ci[0]),

        "relative_ci_upper":
            float(relative_ci[1]),

        "confidence_interval_favours_xgboost":
            bool(difference_ci[0] > 0),
    }


# ==========================================================
# 5. Main experiment
# ==========================================================

def main(root):

    root = Path(root)

    output = root / "reports/stage4"

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    require(
        not (
            output / "decision_policy_freeze.json"
        ).exists(),
        "CR4 already completed.",
    )

    print("=" * 78)
    print("CR4 — COST-SENSITIVE CREDIT DECISION ANALYSIS")
    print("=" * 78)

    # Freeze decision and comparison policies before
    # accessing decision-validation observations.

    policy = {
        "reference": REFERENCE,
        "challenger": CHALLENGER,
        "cost_ratios": COST_RATIOS,
        "primary_cost_ratio": PRIMARY_RATIO,
        "wrong_decline_cost": 1,
        "decision_rule": "decline_if_PD_gte_threshold",
        "threshold_rule": "1/(cost_ratio+1)",
        "primary_threshold": theoretical_threshold(5),
        "empirical_optimum": "diagnostic_only",
        "cost_advantage_required_exclusive":
            MIN_COST_REDUCTION,
        "bootstrap_repetitions": N_BOOTSTRAP,
        "bootstrap_seed": SEED,
        "bootstrap_unit": "financial_profile",
        "confidence_level": 0.95,
        "maximum_brier_disadvantage":
            MAX_BRIER_DISADVANTAGE,
        "comparative_fairness_review": {
            "primary_groups": ["SEX", "AGE_BAND"],
            "maximum_gap_increase": 0.05,
            "metrics": ["TPR", "FPR"],
            "minimum_defaults_per_group": 30,
            "minimum_non_defaults_per_group": 30,
            "insufficient_support":
                "review_not_automatic_pass",
            "intersectional_analysis":
                "supplementary",
        },
        "final_model_preference":
            "pending_CR5_fairness_review",
        "classifier_retraining": False,
        "threshold_retuning": False,
        "holdout_used": False,
        "real_lending_decision": False,
    }

    policy_path = (
        output / "preregistered_decision_policy.json"
    )

    if policy_path.exists():

        require(
            read_json(policy_path) == policy,
            "Existing decision policy differs.",
        )

    else:

        save_json(
            policy_path,
            policy,
        )

    print("PASS: Decision comparison policy frozen.")

    (
        ids,
        y,
        groups,
        probabilities,
        protected,
    ) = frozen_decision_predictions(root)

    print("PASS: Frozen models and calibrators verified.")

    print("\nDECISION-VALIDATION POPULATION")
    print("-" * 78)

    print("Records:", len(y))
    print("Defaults:", int(y.sum()))
    print("Default rate:", f"{y.mean():.6%}")

    print(
        "Financial profile groups:",
        len(np.unique(groups)),
    )

    # Independent predictive performance.

    predictive = []

    for model, p in probabilities.items():

        predictive.append({
            "model": model,
            "roc_auc": float(
                roc_auc_score(y, p)
            ),
            "average_precision": float(
                average_precision_score(y, p)
            ),
            "brier_score": float(
                brier_score_loss(y, p)
            ),
            "log_loss": float(
                log_loss(y, p)
            ),
            "mean_pd": float(p.mean()),
            "observed_default_rate": float(y.mean()),
        })

    predictive = pd.DataFrame(predictive)

    predictive.to_csv(
        output / "decision_validation_predictive_metrics.csv",
        index=False,
    )

    print("\nINDEPENDENT PREDICTIVE PERFORMANCE")
    print("-" * 78)

    print(
        predictive.to_string(
            index=False,
            float_format=lambda v: f"{v:.6f}",
        )
    )

    # Evaluate frozen theoretical policy and diagnostic optimum.

    decision_rows = []
    empirical_rows = []
    curve_rows = []
    bootstrap_rows = []
    baseline_rows = []

    for ratio in COST_RATIOS:

        threshold = theoretical_threshold(ratio)

        baseline_rows.append({
            "cost_ratio": ratio,
            "approve_all_cost_per_1000":
                float(1000 * ratio * np.mean(y)),
            "decline_all_cost_per_1000":
                float(1000 * np.mean(y == 0)),
        })

        for model, p in probabilities.items():

            observed_optimum = empirical_optimum(
                y,
                p,
                ratio,
            )

            decision_rows.append({
                "model": model,
                "cost_ratio": ratio,
                "threshold": threshold,
                **decision_metrics(
                    y, p, ratio, threshold
                ),
            })

            empirical_rows.append({
                "model": model,
                "cost_ratio": ratio,
                "theoretical_threshold": threshold,
                "empirical_threshold": observed_optimum,
                "threshold_difference":
                    observed_optimum - threshold,
                **decision_metrics(
                    y, p, ratio, observed_optimum
                ),
            })

            # Aggregate threshold curve only.
            # Do not export individual client predictions.

            for t in np.linspace(0, 1, 201):

                m = decision_metrics(
                    y,
                    p,
                    ratio,
                    float(t),
                )

                curve_rows.append({
                    "model": model,
                    "cost_ratio": ratio,
                    "threshold": float(t),
                    "observed_cost_per_1000":
                        m["observed_cost_per_1000"],
                    "model_expected_cost_per_1000":
                        m["model_expected_cost_per_1000"],
                    "approval_rate":
                        m["approval_rate"],
                    "default_rate_among_approved":
                        m["default_rate_among_approved"],
                })

        bootstrap_rows.append(
            paired_cost_bootstrap(
                y,
                probabilities,
                groups,
                ratio,
            )
        )

    decisions = pd.DataFrame(decision_rows)

    empirical = pd.DataFrame(empirical_rows)

    curves = pd.DataFrame(curve_rows)

    bootstraps = pd.DataFrame(bootstrap_rows)

    baselines = pd.DataFrame(baseline_rows)

    decisions.to_csv(
        output / "frozen_policy_decisions.csv",
        index=False,
    )

    empirical.to_csv(
        output / "empirical_threshold_diagnostics.csv",
        index=False,
    )

    curves.to_csv(
        output / "aggregate_threshold_curves.csv",
        index=False,
    )

    bootstraps.to_csv(
        output / "paired_cost_bootstrap.csv",
        index=False,
    )

    baselines.to_csv(
        output / "decision_baselines.csv",
        index=False,
    )

    print("\nFROZEN POLICY DECISIONS")
    print("-" * 78)

    display_columns = [
        "model",
        "cost_ratio",
        "threshold",
        "approval_rate",
        "default_rate_among_approved",
        "defaulting_clients_approved",
        "non_defaulting_clients_declined",
        "observed_cost_per_1000",
        "model_expected_cost_per_1000",
    ]

    print(
        decisions[display_columns].to_string(
            index=False,
            float_format=lambda v: f"{v:.6f}",
        )
    )

    print("\nEMPIRICAL THRESHOLDS — DIAGNOSTIC ONLY")
    print("-" * 78)

    print(
        empirical[[
            "model",
            "cost_ratio",
            "theoretical_threshold",
            "empirical_threshold",
            "observed_cost_per_1000",
        ]].to_string(
            index=False,
            float_format=lambda v: f"{v:.6f}",
        )
    )

    print("\nPAIRED CLUSTER BOOTSTRAP")
    print("-" * 78)

    print(
        bootstraps.to_string(
            index=False,
            float_format=lambda v: f"{v:.6f}",
        )
    )

    # ======================================================
    # 6. Apply the pre-registered preference rule
    # ======================================================

    primary = bootstraps.loc[
        bootstraps["cost_ratio"] == PRIMARY_RATIO
    ].iloc[0]

    reduction_pass = bool(
        primary["relative_cost_reduction"]
        > MIN_COST_REDUCTION
    )

    uncertainty_pass = bool(
        primary["cost_reduction_ci_lower"] > 0
    )

    brier = predictive.set_index(
        "model"
    )["brier_score"]

    brier_disadvantage = float(
        brier[CHALLENGER]
        - brier[REFERENCE]
    )

    calibration_pass = (
        brier_disadvantage
        <= MAX_BRIER_DISADVANTAGE
    )

    provisional = (
        CHALLENGER
        if (
            reduction_pass
            and uncertainty_pass
            and calibration_pass
        )
        else REFERENCE
    )

    # ======================================================
    # 7. Cost sensitivity figures
    # ======================================================

    colours = {
        REFERENCE: "#0072B2",
        CHALLENGER: "#009E73",
    }

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5),
        sharey=True,
    )

    for ax, ratio in zip(axes, COST_RATIOS):

        for model in [REFERENCE, CHALLENGER]:

            subset = curves.loc[
                (curves["model"] == model)
                & (curves["cost_ratio"] == ratio)
            ]

            ax.plot(
                subset["threshold"],
                subset["observed_cost_per_1000"],
                color=colours[model],
                linewidth=2,
                label=(
                    "B2C scorecard"
                    if model == REFERENCE
                    else "B4 XGBoost"
                ),
            )

            optimum = empirical.loc[
                (empirical["model"] == model)
                & (empirical["cost_ratio"] == ratio)
            ].iloc[0]

            ax.scatter(
                optimum["empirical_threshold"],
                optimum["observed_cost_per_1000"],
                color=colours[model],
                marker="x",
                s=60,
            )

        ax.axvline(
            theoretical_threshold(ratio),
            color="#D97706",
            linestyle="--",
            label="Frozen theoretical threshold",
        )

        ax.set_title(
            f"Wrong-approval cost {ratio}:1"
        )

        ax.set_xlabel("Default probability threshold")
        ax.set_ylabel("Observed cost units per 1,000")
        ax.grid(alpha=0.15)

    axes[0].legend(fontsize=8)

    fig.suptitle(
        "Hypothetical credit decision cost sensitivity",
        fontsize=15,
        fontweight="bold",
    )

    fig.text(
        0.5, 0.02,
        "Decision validation n = 2,985 | "
        "Crosses: retrospective empirical minima | "
        "No threshold retuning",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0.06, 1, 0.94]
    )

    for extension in ["png", "svg", "pdf"]:

        fig.savefig(
            output / (
                "Figure_01_Decision_Cost_Sensitivity."
                + extension
            ),
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)

    # ======================================================
    # 8. Preserve and freeze decision evidence
    # ======================================================

    for path, expected in protected.items():

        verify(Path(path), expected)

    manifest = {
        "status": "COMPLETE",
        "decision_validation_records": len(y),
        "decision_validation_defaults": int(y.sum()),
        "financial_profile_groups":
            int(len(np.unique(groups))),
        "primary_cost_ratio": PRIMARY_RATIO,
        "frozen_threshold":
            theoretical_threshold(PRIMARY_RATIO),
        "minimum_relative_cost_reduction":
            MIN_COST_REDUCTION,
        "observed_relative_cost_reduction":
            float(primary["relative_cost_reduction"]),
        "cost_reduction_per_1000":
            float(primary["cost_reduction_per_1000"]),
        "cost_reduction_ci_lower":
            float(primary["cost_reduction_ci_lower"]),
        "cost_reduction_ci_upper":
            float(primary["cost_reduction_ci_upper"]),
        "relative_improvement_pass": reduction_pass,
        "bootstrap_confidence_pass": uncertainty_pass,
        "brier_disadvantage": brier_disadvantage,
        "calibration_guardrail_pass":
            bool(calibration_pass),
        "provisional_preferred_model": provisional,
        "final_model_selection":
            "PENDING_CR5_FAIRNESS_REVIEW",
        "decision_policy_sha256":
            sha256(policy_path),
        "decision_results_sha256": sha256(
            output / "frozen_policy_decisions.csv"
        ),
        "bootstrap_results_sha256": sha256(
            output / "paired_cost_bootstrap.csv"
        ),
        "predictive_metrics_sha256": sha256(
            output / "decision_validation_predictive_metrics.csv"
        ),
        "calibration_freeze_sha256":
            EXPECTED_CALIBRATION_FREEZE,
        "portable_source_sha256":
            sha256(Path(__file__)),
        "classifier_retraining": False,
        "calibrator_refitting": False,
        "threshold_retuning": False,
        "row_level_predictions_exported": False,
        "holdout_evaluated": False,
    }

    freeze_path = (
        output / "decision_policy_freeze.json"
    )

    save_json(
        freeze_path,
        manifest,
    )

    print("\n" + "=" * 78)
    print("CR4 — DECISION ANALYSIS COMPLETE")
    print("=" * 78)

    print("Primary ratio: 5:1")
    print("Frozen threshold:", theoretical_threshold(5))

    print(
        "Relative cost reduction:",
        f"{primary['relative_cost_reduction']:.6%}",
    )

    print("Greater than 5%:", reduction_pass)

    print(
        "Confidence interval favours XGBoost:",
        uncertainty_pass,
    )

    print(
        "Calibration guardrail:",
        calibration_pass,
    )

    print("Provisional preferred model:", provisional)
    print("Final model selection: PENDING FAIRNESS REVIEW")
    print("Classifier retraining: NO")
    print("Calibration refitting: NO")
    print("Threshold retuning: NO")
    print("Holdout evaluation: NO")
    print("Original evidence: PRESERVED")

    print("\nFreeze record:", freeze_path)

    print(
        "Freeze SHA-256:",
        sha256(freeze_path),
    )

    print("\nNEXT: CR5 — Fairness and explainability.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        required=True,
    )

    args = parser.parse_args()

    main(args.root)
