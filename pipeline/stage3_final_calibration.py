
import argparse
import hashlib
import json
import runpy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedGroupKFold

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
)


SEED = 42
N_SPLITS = 5
EPS = 1e-7
BRIER_TOLERANCE = 0.0001

METHODS = [
    "identity",
    "sigmoid",
    "isotonic",
]

TARGET = "default payment next month"

EXPECTED_COARSE_FREEZE = (
    "0635f96133d2faba635a387b049e09a5"
    "ddca23b876d4bbaa7e628fb342dcaa17"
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
# Portable calibration functions
# ==========================================================

def probability_logit(p):

    p = np.clip(
        np.asarray(p, dtype=float),
        EPS,
        1 - EPS,
    )

    return np.log(
        p / (1 - p)
    ).reshape(-1, 1)


def fit_calibrator(method, scores, y):

    scores = np.asarray(scores, dtype=float)

    require(
        np.isfinite(scores).all()
        and ((scores >= 0) & (scores <= 1)).all(),
        "Invalid raw probabilities.",
    )

    if method == "identity":

        estimator = None

    elif method == "sigmoid":

        estimator = LogisticRegression(
            penalty=None,
            solver="lbfgs",
            max_iter=1000,
        )

        estimator.fit(
            probability_logit(scores),
            y,
        )

        require(
            estimator.coef_[0, 0] > 0,
            "Sigmoid mapping is not increasing.",
        )

    elif method == "isotonic":

        estimator = IsotonicRegression(
            increasing=True,
            out_of_bounds="clip",
            y_min=0,
            y_max=1,
        )

        estimator.fit(scores, y)

    else:

        raise ValueError(
            f"Unknown calibration method: {method}"
        )

    return {
        "method": method,
        "estimator": estimator,
        "epsilon": EPS,
    }


def apply_calibrator(calibrator, scores):

    scores = np.asarray(scores, dtype=float)

    method = calibrator["method"]

    estimator = calibrator["estimator"]

    if method == "identity":

        p = scores.copy()

    elif method == "sigmoid":

        p = estimator.predict_proba(
            probability_logit(scores)
        )[:, 1]

    elif method == "isotonic":

        p = estimator.predict(scores)

    else:

        raise ValueError(
            f"Unknown calibration method: {method}"
        )

    require(
        np.isfinite(p).all()
        and ((p >= 0) & (p <= 1)).all(),
        "Invalid calibrated probability.",
    )

    return p


def reliability_table(y, p):

    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    bins = np.minimum(
        np.floor(p * 10).astype(int),
        9,
    )

    rows = []

    for i in range(10):

        mask = bins == i

        n = int(mask.sum())

        if n == 0:
            continue

        rows.append({
            "bin": i + 1,
            "lower": i / 10,
            "upper": (i + 1) / 10,
            "records": n,
            "defaults": int(y[mask].sum()),
            "mean_prediction": float(
                p[mask].mean()
            ),
            "observed_default_rate": float(
                y[mask].mean()
            ),
        })

    return pd.DataFrame(rows)


def evaluate(y, p):

    reliability = reliability_table(y, p)

    ece = (
        reliability["records"]
        * (
            reliability["mean_prediction"]
            - reliability["observed_default_rate"]
        ).abs()
    ).sum() / len(y)

    return {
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
        "mean_prediction": float(np.mean(p)),
        "observed_default_rate": float(np.mean(y)),
        "calibration_gap": float(
            np.mean(p) - np.mean(y)
        ),
        "ece_10_bins": float(ece),
    }


def main(root):

    root = Path(root)

    output = root / "reports/stage3_final"

    model_dir = root / "models/calibration_final"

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
            output / "calibration_freeze.json"
        ).exists(),
        "Completed CR3 freeze already exists.",
    )

    print("=" * 78)
    print("CR3 — FINAL SCORECARD AND XGBOOST CALIBRATION")
    print("=" * 78)

    # ======================================================
    # 1. Verify frozen candidates
    # ======================================================

    coarse_dir = root / "reports/stage2_4"

    coarse_freeze_path = (
        coarse_dir / "coarse_scorecard_freeze.json"
    )

    verify(
        coarse_freeze_path,
        EXPECTED_COARSE_FREEZE,
    )

    coarse = read_json(coarse_freeze_path)

    require(
        coarse["status"] == "ACCEPTED"
        and coarse["calibration_scorecard"]
        == "B2C_scorecard_F1",
        "Incorrect scorecard candidate.",
    )

    prior_freeze_path = (
        root / "reports/stage2_3"
        / "points_scorecard_freeze.json"
    )

    verify(
        prior_freeze_path,
        coarse["previous_points_freeze_sha256"],
    )

    prior = read_json(prior_freeze_path)

    development_freeze_path = (
        root / "reports/stage2/development_freeze.json"
    )

    development = read_json(
        development_freeze_path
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

    development_source = (
        root / "pipeline/stage2_development.py"
    )

    points_source = (
        root / "pipeline/stage2_3_points_scorecard.py"
    )

    coarse_source = (
        root / "pipeline/stage2_4_coarse_scorecard.py"
    )

    scorecard_path = root / coarse["model_path"]

    woe_path = root / coarse["original_woe_path"]

    coarse_spec_path = (
        root / coarse["coarse_specifications_path"]
    )

    xgboost_path = (
        root / "models/development/B4_xgboost_F1.joblib"
    )

    lookup_path = (
        coarse_dir / "point_lookup.json"
    )

    scaling_path = (
        coarse_dir / "scorecard_scaling.json"
    )

    table_path = (
        coarse_dir / "coarse_points_table.csv"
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
            development_source,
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
            scorecard_path,
            coarse["model_sha256"],
        ),
        (
            woe_path,
            coarse["original_woe_sha256"],
        ),
        (
            coarse_spec_path,
            coarse["coarse_specifications_sha256"],
        ),
        (
            xgboost_path,
            coarse["xgboost_sha256"],
        ),
        (
            lookup_path,
            coarse["point_lookup_sha256"],
        ),
        (
            scaling_path,
            coarse["scaling_sha256"],
        ),
        (
            table_path,
            coarse["points_table_sha256"],
        ),
    ]

    for path, expected in checks:

        verify(path, expected)

    protected = {
        str(path): sha256(path)
        for path, _ in checks
    }

    for path in [
        coarse_freeze_path,
        prior_freeze_path,
        development_freeze_path,
    ]:

        protected[str(path)] = sha256(path)

    print("PASS: CR2.4 acceptance verified.")
    print("PASS: B2C and B4 fingerprints verified.")
    print("PASS: Coarse bins and points table verified.")

    # ======================================================
    # 2. Freeze calibration method selection policy
    # ======================================================

    policy = {
        "candidates": [
            "B2C_scorecard_F1",
            "B4_xgboost_F1",
        ],
        "methods": METHODS,
        "folds": N_SPLITS,
        "seed": SEED,
        "grouping": "financial_profile",
        "primary_metric": "oof_brier_score",
        "simplicity_tolerance": BRIER_TOLERANCE,
        "simplicity_order": METHODS,
        "classifier_retraining": False,
        "decision_validation_used": False,
        "holdout_used": False,
    }

    policy_path = output / "calibration_policy.json"

    if policy_path.exists():

        require(
            read_json(policy_path) == policy,
            "Calibration policy conflict.",
        )

    else:

        save_json(policy_path, policy)

    print("PASS: Calibration policy frozen.")

    # ======================================================
    # 3. Load authorised calibration records
    # ======================================================

    assignment = pd.read_csv(partitions)

    cal = assignment.loc[
        assignment["partition"] == "calibration"
    ].copy()

    require(
        len(cal) == 3014
        and cal["ID"].is_unique,
        "Incorrect calibration population.",
    )

    ids = cal["ID"].tolist()

    groups = cal["profile_group"].to_numpy()

    require(
        not pd.isna(groups).any(),
        "Missing profile groups.",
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
        ids, TARGET
    ].to_numpy(dtype=int)

    require(
        int(y.sum()) == 681,
        "Unexpected calibration default count.",
    )

    X = pd.read_parquet(
        features,
        filters=[("ID", "in", ids)],
    ).set_index("ID")

    require(
        X.index.is_unique
        and set(X.index) == set(ids),
        "Calibration feature inventory mismatch.",
    )

    X = X.loc[ids]

    require(
        X.shape == (3014, 30),
        "Incorrect engineered feature dimensions.",
    )

    require(
        not {
            "ID", "SEX", "AGE", "MARRIAGE",
            "EDUCATION", TARGET,
        }.intersection(X.columns),
        "Forbidden model predictor.",
    )

    print("\nCALIBRATION POPULATION")
    print("-" * 78)

    print("Records:", len(y))
    print("Defaults:", int(y.sum()))
    print("Default rate:", f"{np.mean(y):.6%}")

    print(
        "Financial profile groups:",
        len(np.unique(groups)),
    )

    # ======================================================
    # 4. Frozen B2C and B4 inference
    # ======================================================

    dev = runpy.run_path(
        str(development_source)
    )

    pts = runpy.run_path(
        str(points_source)
    )

    coarse_module = runpy.run_path(
        str(coarse_source)
    )

    specifications = read_json(woe_path)

    coarse_specifications = read_json(
        coarse_spec_path
    )

    _, W_original, bins_original = (
        pts["transform_with_bins"](
            X,
            specifications,
            dev["transform_woe"],
            coarse["original_feature_order"],
        )
    )

    retained = coarse[
        "retained_feature_order"
    ]

    require(
        len(retained) == 11,
        "Incorrect B2C feature count.",
    )

    W, bins = coarse_module[
        "apply_coarse_woe"
    ](
        X,
        W_original,
        bins_original,
        coarse_specifications,
        retained,
    )

    scorecard = joblib.load(
        scorecard_path
    )

    xgboost = joblib.load(
        xgboost_path
    )

    require(
        list(scorecard.feature_names_in_)
        == retained,
        "B2C feature order changed.",
    )

    raw_scores = {
        "B2C_scorecard_F1":
            scorecard.predict_proba(W)[:, 1],

        "B4_xgboost_F1":
            xgboost.predict_proba(X)[:, 1],
    }

    # Independently reconstruct B2C from its point table.

    lookup = read_json(lookup_path)

    scaling = read_json(scaling_path)

    total_points = np.full(
        len(y),
        scaling["base_points_exact"],
        dtype=float,
    )

    for feature in retained:

        contribution = bins[feature].map(
            lookup[feature]
        )

        missing = contribution.isna()

        if missing.any():

            require(
                feature not in coarse_specifications,
                "Unknown coarse category.",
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

        total_points += (
            contribution.fillna(0).to_numpy()
        )

    reconstructed = pts[
        "points_to_probability"
    ](total_points)

    point_error = float(
        np.max(np.abs(
            reconstructed
            - raw_scores["B2C_scorecard_F1"]
        ))
    )

    require(
        point_error <= 1e-12,
        "Calibration scorecard points mismatch.",
    )

    print("PASS: Frozen classifier inference.")
    print("PASS: B2C points equivalence.")
    print("Maximum probability error:", point_error)

    # ======================================================
    # 5. Group-aware calibration folds
    # ======================================================

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )

    folds = list(
        splitter.split(
            np.zeros(len(y)),
            y,
            groups,
        )
    )

    assigned = np.full(len(y), -1)

    fold_summary = []

    for fold, (fit_idx, eval_idx) in enumerate(folds):

        require(
            not set(groups[fit_idx]).intersection(
                groups[eval_idx]
            ),
            "Calibration profile overlap.",
        )

        require(
            len(np.unique(y[fit_idx])) == 2
            and len(np.unique(y[eval_idx])) == 2,
            "Missing outcome class in fold.",
        )

        require(
            (assigned[eval_idx] == -1).all(),
            "Repeated out-of-fold assignment.",
        )

        assigned[eval_idx] = fold

        fold_summary.append({
            "fold": fold,
            "fit_records": len(fit_idx),
            "evaluation_records": len(eval_idx),
            "evaluation_defaults": int(
                y[eval_idx].sum()
            ),
        })

    require(
        (assigned >= 0).all(),
        "Incomplete calibration assignments.",
    )

    pd.DataFrame(fold_summary).to_csv(
        output / "calibration_fold_summary.csv",
        index=False,
    )

    print("PASS: Five calibration folds verified.")
    print("PASS: Zero financial-profile overlap.")

    # ======================================================
    # 6. Compare all calibration alternatives
    # ======================================================

    results = []

    reliability_results = []

    selected_methods = {}

    artifacts = {}

    for model_name, scores in raw_scores.items():

        model_results = []

        for method in METHODS:

            oof = np.full(len(y), np.nan)

            for fit_idx, eval_idx in folds:

                fitted = fit_calibrator(
                    method,
                    scores[fit_idx],
                    y[fit_idx],
                )

                oof[eval_idx] = apply_calibrator(
                    fitted,
                    scores[eval_idx],
                )

            require(
                np.isfinite(oof).all(),
                "Incomplete out-of-fold probabilities.",
            )

            row = {
                "model": model_name,
                "method": method,
                **evaluate(y, oof),
            }

            results.append(row)
            model_results.append(row)

            reliability = reliability_table(y, oof)

            reliability.insert(0, "method", method)
            reliability.insert(0, "model", model_name)

            reliability_results.append(
                reliability
            )

        comparison = pd.DataFrame(model_results)

        best_brier = comparison[
            "brier_score"
        ].min()

        eligible = set(
            comparison.loc[
                comparison["brier_score"]
                <= best_brier + BRIER_TOLERANCE,
                "method",
            ]
        )

        selected = next(
            method
            for method in METHODS
            if method in eligible
        )

        selected_methods[model_name] = selected

        print("\nCALIBRATION COMPARISON:", model_name)
        print("-" * 78)

        print(
            comparison[[
                "method",
                "roc_auc",
                "average_precision",
                "brier_score",
                "log_loss",
                "ece_10_bins",
            ]].to_string(
                index=False,
                float_format=lambda v: f"{v:.6f}",
            )
        )

        print("Selected method:", selected)

        # Final calibrator fit uses only calibration data.

        fitted = fit_calibrator(
            selected,
            scores,
            y,
        )

        artifact_path = (
            model_dir
            / f"{model_name}_calibrator.joblib"
        )

        joblib.dump(
            fitted,
            artifact_path,
        )

        restored = joblib.load(artifact_path)

        require(
            np.array_equal(
                apply_calibrator(restored, scores),
                apply_calibrator(fitted, scores),
            ),
            "Calibrator reload mismatch.",
        )

        artifacts[model_name] = {
            "method": selected,
            "path": str(
                artifact_path.relative_to(root)
            ),
            "sha256": sha256(artifact_path),
        }

    # ======================================================
    # 7. Aggregate evidence
    # ======================================================

    results_df = pd.DataFrame(results)

    results_df["selected"] = [
        selected_methods[model] == method
        for model, method in zip(
            results_df["model"],
            results_df["method"],
        )
    ]

    metrics_path = (
        output / "calibration_oof_metrics.csv"
    )

    results_df.to_csv(
        metrics_path,
        index=False,
    )

    reliability_df = pd.concat(
        reliability_results,
        ignore_index=True,
    )

    reliability_path = (
        output / "calibration_reliability_bins.csv"
    )

    reliability_df.to_csv(
        reliability_path,
        index=False,
    )

    # ======================================================
    # 8. Professional reliability figures
    # ======================================================

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5.6),
        sharex=True,
        sharey=True,
    )

    colours = {
        "identity": "#64748B",
        "sigmoid": "#0072B2",
        "isotonic": "#009E73",
    }

    titles = {
        "B2C_scorecard_F1":
            "A  Coarse-classed scorecard",
        "B4_xgboost_F1":
            "B  XGBoost",
    }

    for ax, model_name in zip(axes, raw_scores):

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="#888888",
            label="Perfect calibration",
        )

        for method in METHODS:

            subset = reliability_df.loc[
                (
                    reliability_df["model"]
                    == model_name
                )
                & (
                    reliability_df["method"]
                    == method
                )
            ]

            chosen = (
                selected_methods[model_name]
                == method
            )

            ax.plot(
                subset["mean_prediction"],
                subset["observed_default_rate"],
                marker="o",
                markersize=4,
                linewidth=2.5 if chosen else 1.3,
                color=colours[method],
                label=(
                    method.capitalize()
                    + (" (selected)" if chosen else "")
                ),
            )

        ax.set_title(
            titles[model_name],
            loc="left",
            fontweight="bold",
        )

        ax.set_xlabel(
            "Mean predicted default probability"
        )

        ax.set_ylabel("Observed default rate")

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        ax.grid(alpha=0.15)

        ax.legend(fontsize=8)

    fig.suptitle(
        "Probability calibration of frozen credit risk models",
        fontsize=15,
        fontweight="bold",
    )

    fig.text(
        0.5, 0.02,
        "Calibration n = 3,014 (681 defaults) | "
        "Five group-aware folds | "
        "Out-of-fold predictions",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(
        rect=[0, 0.06, 1, 0.94]
    )

    for extension in ["png", "svg", "pdf"]:

        fig.savefig(
            output / (
                "Figure_01_Probability_Calibration."
                + extension
            ),
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)

    # ======================================================
    # 9. Preserve and freeze calibration evidence
    # ======================================================

    for path, expected in protected.items():

        verify(Path(path), expected)

    manifest = {
        "status": "COMPLETE",
        "calibration_records": len(y),
        "calibration_defaults": int(y.sum()),
        "financial_profile_groups":
            int(len(np.unique(groups))),
        "calibration_folds": N_SPLITS,
        "selected_methods": selected_methods,
        "calibrator_artifacts": artifacts,
        "points_equivalence_error": point_error,
        "scorecard_sha256": sha256(scorecard_path),
        "xgboost_sha256": sha256(xgboost_path),
        "coarse_scorecard_freeze_sha256":
            sha256(coarse_freeze_path),
        "calibration_policy_sha256":
            sha256(policy_path),
        "calibration_metrics_sha256":
            sha256(metrics_path),
        "reliability_bins_sha256":
            sha256(reliability_path),
        "portable_source_sha256":
            sha256(Path(__file__)),
        "classifier_retraining": False,
        "threshold_selection": False,
        "final_preferred_model_selected": False,
        "decision_validation_used": False,
        "holdout_used": False,
    }

    manifest_path = (
        output / "calibration_freeze.json"
    )

    save_json(
        manifest_path,
        manifest,
    )

    print("\nPASS: Frozen classifier fingerprints unchanged.")
    print("PASS: Coarse scorecard evidence preserved.")
    print("PASS: Calibrator persistence verified.")

    print("\n" + "=" * 78)
    print("CR3 — PROBABILITY CALIBRATION COMPLETE")
    print("=" * 78)

    for model, method in selected_methods.items():

        print(f"{model}: {method.upper()}")

    print("Calibration records:", len(y))
    print("Calibration defaults:", int(y.sum()))
    print("Classifier retraining: NO")
    print("Points scorecard modified: NO")
    print("Decision threshold selected: NO")
    print("Decision-validation used: NO")
    print("Final holdout evaluated: NO")

    print("\nFreeze record:", manifest_path)

    print(
        "Freeze SHA-256:",
        sha256(manifest_path),
    )

    print("\nNEXT: CR4 — Cost-sensitive decision analysis.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--root", required=True)

    args = parser.parse_args()

    main(args.root)
