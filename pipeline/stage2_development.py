
from pathlib import Path

import argparse
import hashlib
import json
import joblib
import sklearn
import xgboost

import pandas as pd
import numpy as np

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_curve
)

from xgboost import XGBClassifier


SEED = 42

TARGET = "default payment next month"

STATUS_COLUMNS = [
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "latest_repayment_status"
]

FORBIDDEN = {
    "ID",
    "SEX",
    "AGE",
    "EDUCATION",
    "MARRIAGE",
    TARGET,
    "target",
    "partition",
    "profile_group"
}


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def sha256_file(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# ------------------------------------------------------------
# Training-only WoE transformation
# ------------------------------------------------------------

def assign_bins(series, spec):

    values = pd.to_numeric(
        series,
        errors="raise"
    ).to_numpy(dtype=float)

    missing = np.isnan(values)

    result = np.full(
        len(values),
        "MISSING",
        dtype=object
    )

    if spec["kind"] == "categorical":

        result[~missing] = [
            str(float(value))
            for value in values[~missing]
        ]

    else:

        edges = np.asarray(
            spec["edges"],
            dtype=float
        )

        bins = np.searchsorted(
            edges,
            values[~missing],
            side="left"
        )

        result[~missing] = [
            f"BIN_{number}"
            for number in bins
        ]

    return result


def fit_woe(X, y):

    specifications = {}

    information_values = []

    for col in X.columns:

        nonmissing = X[col].dropna()

        if (
            col in STATUS_COLUMNS
            or nonmissing.nunique() <= 10
        ):

            spec = {"kind": "categorical"}

        else:

            quantiles = np.quantile(

                nonmissing,

                [0.2, 0.4, 0.6, 0.8]

            )

            spec = {

                "kind": "numeric",

                "edges": sorted({

                    float(v)

                    for v in quantiles

                    if v < nonmissing.max()

                })

            }

        bins = assign_bins(
            X[col],
            spec
        )

        counts = pd.crosstab(

            pd.Series(bins, name="bin"),

            pd.Series(
                np.asarray(y),
                name="target"
            )

        ).reindex(

            columns=[0, 1],

            fill_value=0

        )

        # Prespecified additive smoothing.

        alpha = 0.5

        good = counts[0].astype(float) + alpha

        bad = counts[1].astype(float) + alpha

        good_dist = good / good.sum()

        bad_dist = bad / bad.sum()

        woe = np.log(
            bad_dist / good_dist
        )

        iv = float(

            (
                (bad_dist - good_dist) * woe
            ).sum()

        )

        spec["woe"] = {

            str(key): float(value)

            for key, value in woe.items()

        }

        specifications[col] = spec

        information_values.append({

            "feature": col,

            "information_value": iv

        })

    return specifications, pd.DataFrame(
        information_values
    )


def transform_woe(X, specifications):

    transformed = {}

    for col, spec in specifications.items():

        bins = assign_bins(X[col], spec)

        transformed[col] = [

            spec["woe"].get(str(value), 0.0)

            for value in bins

        ]

    result = pd.DataFrame(

        transformed,

        index=X.index

    )

    require(
        np.isfinite(result.to_numpy()).all(),
        "Invalid WoE-transformed values."
    )

    return result


# ------------------------------------------------------------
# Evaluation measures
# ------------------------------------------------------------

def evaluate(name, family, feature_set, y, probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    require(
        np.isfinite(probabilities).all(),
        "Non-finite model predictions."
    )

    require(
        (
            (probabilities >= 0)
            & (probabilities <= 1)
        ).all(),
        "Prediction outside probability scale."
    )

    auc = roc_auc_score(
        y,
        probabilities
    )

    fpr, tpr, _ = roc_curve(
        y,
        probabilities
    )

    return {

        "model": name,

        "family": family,

        "feature_set": feature_set,

        "roc_auc": float(auc),

        "average_precision": float(
            average_precision_score(y, probabilities)
        ),

        "gini": float(2 * auc - 1),

        "ks": float(np.max(tpr - fpr)),

        "brier_score": float(
            brier_score_loss(y, probabilities)
        ),

        "log_loss": float(
            log_loss(
                y,
                probabilities,
                labels=[0, 1]
            )
        )

    }


# ------------------------------------------------------------
# Controlled development workflow
# ------------------------------------------------------------

def main(root):

    root = Path(root)

    print("=" * 75)
    print("CR2 - CORRECTED BASELINE MODELLING")
    print("=" * 75)

    feature_dir = root / "data" / "features"

    model_dir = root / "models" / "development"

    report_dir = root / "reports" / "stage2"

    require(

        not model_dir.exists()
        or not any(model_dir.iterdir()),

        "Existing development models found. "
        "Refusing to overwrite."

    )

    manifest_path = (

        root / "reports" / "stage1" /

        "cr1_2_feature_manifest.json"

    )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    require(

        manifest["feature_version"] == "F1_v2",

        "Unexpected engineered feature version."

    )

    expected_f1 = (
        "9fd95d33f5d3d7c492aedb06d3a01d70"
        "9baa83828d536c55632240ef014d4ada"
    )

    require(

        manifest["F1_sha256"] == expected_f1,

        "Corrected F1 fingerprint differs."

    )

    raw_path = (

        root / "data" / "raw" /

        "default of credit card clients.xls"

    )

    split_path = (

        root / "data" / "partitions" /

        "frozen_partition_assignments.csv"

    )

    F0_PATH = (

        feature_dir /

        "F0_raw_financial_features.parquet"

    )

    F1_PATH = (

        feature_dir /

        "F1_sql_engineered_features_v2.parquet"

    )

    protected = {

        raw_path: manifest["source_sha256"],

        split_path: manifest["partition_sha256"],

        F0_PATH: manifest["F0_sha256"],

        F1_PATH: manifest["F1_sha256"]

    }

    for path, expected in protected.items():

        require(

            sha256_file(path) == expected,

            f"Protected artefact changed: {path.name}"

        )

    print("PASS: Original source and partitions verified.")
    print("PASS: Original F0 and corrected F1 v2 verified.")

    # --------------------------------------------------------
    # Authorised development data
    # --------------------------------------------------------

    assignments = pd.read_csv(split_path)

    train_ids = assignments.loc[

        assignments["partition"] == "train",

        "ID"

    ].to_numpy()

    val_ids = assignments.loc[

        assignments["partition"] == "model_selection",

        "ID"

    ].to_numpy()

    require(
        len(train_ids) == 17959,
        "Unexpected training count."
    )

    require(
        len(val_ids) == 2984,
        "Unexpected model-selection count."
    )

    require(

        not set(train_ids).intersection(val_ids),

        "Development partition overlap."

    )

    allowed_ids = np.concatenate(
        [train_ids, val_ids]
    )

    # Only authorised development labels are retained.

    labels = pd.read_excel(

        raw_path,

        header=1,

        engine="xlrd",

        usecols=["ID", TARGET]

    )

    labels = (

        labels[labels["ID"].isin(allowed_ids)]

        .set_index("ID")[TARGET]

    )

    y_train = labels.loc[train_ids].to_numpy()

    y_val = labels.loc[val_ids].to_numpy()

    require(
        int(y_train.sum()) == 3967,
        "Training label distribution changed."
    )

    require(
        int(y_val.sum()) == 623,
        "Model-selection label distribution changed."
    )

    data = {}

    for name, path, count in [

        ("F0", F0_PATH, 19),

        ("F1_v2", F1_PATH, 30)

    ]:

        # Filter client rows when reading the Parquet table.
        # No calibration or holdout features retained.

        frame = pd.read_parquet(

            path,

            filters=[
                ("ID", "in", allowed_ids.tolist())
            ]

        ).set_index("ID")

        X_train = frame.loc[train_ids].copy()

        X_val = frame.loc[val_ids].copy()

        require(
            X_train.shape[1] == count,
            "Unexpected feature count."
        )

        require(

            not set(X_train.columns).intersection(FORBIDDEN),

            "Forbidden development predictor."

        )

        data[name] = (
            X_train,
            X_val
        )

        print(
            f"PASS: {name}: {count} predictors."
        )

    require(

        "latest_repayment_status"
        in data["F1_v2"][0].columns,

        "Corrected categorical feature missing."

    )

    print("PASS: PAY_0 categorical handling authorised.")

    # Store candidates in memory until all five fit.

    results = []
    fitted_models = {}
    woe_specs = {}
    iv_tables = {}

    print("\nTRAINING FIXED BASELINE CANDIDATES")
    print("-" * 75)

    # --------------------------------------------------------
    # B0: Training prevalence dummy
    # --------------------------------------------------------

    X_train, X_val = data["F0"]

    dummy = DummyClassifier(
        strategy="prior"
    )

    dummy.fit(
        X_train,
        y_train
    )

    results.append(

        evaluate(

            "B0_dummy",

            "Reference",

            "F0",

            y_val,

            dummy.predict_proba(X_val)[:, 1]

        )

    )

    fitted_models["B0_dummy"] = dummy

    print("PASS: B0_dummy")

    # --------------------------------------------------------
    # B1 and B2: WoE logistic scorecards
    # --------------------------------------------------------

    for name, feature_set in [

        ("B1_scorecard_F0", "F0"),

        ("B2_scorecard_F1", "F1_v2")

    ]:

        X_train, X_val = data[feature_set]

        specs, iv = fit_woe(
            X_train,
            y_train
        )

        if feature_set == "F1_v2":

            require(

                specs["latest_repayment_status"]["kind"]
                == "categorical",

                "Latest status not categorical."

            )

        X_train_woe = transform_woe(
            X_train,
            specs
        )

        X_val_woe = transform_woe(
            X_val,
            specs
        )

        model = LogisticRegression(

            C=1.0,

            max_iter=1000,

            solver="lbfgs",

            random_state=SEED

        )

        model.fit(

            X_train_woe,

            y_train

        )

        require(

            model.n_iter_.max() < 1000,

            f"{name}: convergence limit reached."

        )

        results.append(

            evaluate(

                name,

                "WoE logistic scorecard",

                feature_set,

                y_val,

                model.predict_proba(X_val_woe)[:, 1]

            )

        )

        fitted_models[name] = model

        woe_specs[name] = specs

        iv_tables[name] = iv

        print(f"PASS: {name}")

    # --------------------------------------------------------
    # B3 and B4: XGBoost benchmarks
    # --------------------------------------------------------

    for name, feature_set in [

        ("B3_xgboost_F0", "F0"),

        ("B4_xgboost_F1", "F1_v2")

    ]:

        X_train, X_val = data[feature_set]

        categorical = [

            c for c in STATUS_COLUMNS

            if c in X_train.columns

        ]

        numerical = [

            c for c in X_train.columns

            if c not in categorical

        ]

        if feature_set == "F1_v2":

            require(

                categorical == ["latest_repayment_status"],

                "Incorrect F1 categorical specification."

            )

        preprocessor = ColumnTransformer(

            transformers=[

                (
                    "status",

                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False
                    ),

                    categorical
                ),

                (
                    "financial",

                    "passthrough",

                    numerical
                )

            ],

            remainder="drop"

        )

        classifier = XGBClassifier(

            n_estimators=300,

            max_depth=3,

            learning_rate=0.05,

            min_child_weight=5,

            subsample=0.8,

            colsample_bytree=0.8,

            reg_lambda=1.0,

            objective="binary:logistic",

            eval_metric="logloss",

            tree_method="hist",

            random_state=SEED,

            n_jobs=2

        )

        model = Pipeline([

            ("preprocessing", preprocessor),

            ("classifier", classifier)

        ])

        model.fit(

            X_train,

            y_train

        )

        results.append(

            evaluate(

                name,

                "XGBoost",

                feature_set,

                y_val,

                model.predict_proba(X_val)[:, 1]

            )

        )

        fitted_models[name] = model

        print(f"PASS: {name}")

    # --------------------------------------------------------
    # Validation ranking
    # --------------------------------------------------------

    metrics = (

        pd.DataFrame(results)

        .sort_values(

            ["roc_auc", "brier_score", "model"],

            ascending=[False, True, True]

        )

        .reset_index(drop=True)

    )

    print("\nMODEL-SELECTION PERFORMANCE")
    print("-" * 75)

    print(
        metrics.round(6).to_string(index=False)
    )

    best_scorecard = metrics.loc[

        metrics["family"] == "WoE logistic scorecard",

        "model"

    ].iloc[0]

    best_xgboost = metrics.loc[

        metrics["family"] == "XGBoost",

        "model"

    ].iloc[0]

    champion = metrics.loc[

        metrics["family"] != "Reference",

        "model"

    ].iloc[0]

    # --------------------------------------------------------
    # Save frozen development artefacts
    # --------------------------------------------------------

    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for name, model in fitted_models.items():

        joblib.dump(

            model,

            model_dir / f"{name}.joblib"

        )

    for name, specs in woe_specs.items():

        (
            model_dir / f"{name}_woe.json"
        ).write_text(

            json.dumps(specs, indent=2),

            encoding="utf-8"

        )

        iv_tables[name].sort_values(

            "information_value",

            ascending=False

        ).to_csv(

            report_dir /

            f"{name}_information_value.csv",

            index=False

        )

    metrics_path = report_dir / "baseline_metrics.csv"

    metrics.to_csv(
        metrics_path,
        index=False
    )

    fingerprints = {

        path.name: sha256_file(path)

        for path in model_dir.iterdir()

        if path.is_file()

    }

    freeze = {

        "stage": "CR2",

        "source_sha256": manifest["source_sha256"],

        "partition_sha256": manifest["partition_sha256"],

        "F0_sha256": manifest["F0_sha256"],

        "F1_sha256": manifest["F1_sha256"],

        "feature_version": "F1_v2",

        "feature_manifest_sha256":
            sha256_file(manifest_path),

        "development_source_sha256":
            sha256_file(Path(__file__)),

        "metrics_sha256":
            sha256_file(metrics_path),

        "random_seed": SEED,

        "sklearn_version": sklearn.__version__,

        "xgboost_version": xgboost.__version__,

        "training_records": len(train_ids),

        "model_selection_records": len(val_ids),

        "selection_rule": (
            "Maximum model-selection ROC-AUC; "
            "lower Brier score as tie-breaker"
        ),

        "ranking_selected_champion": champion,

        "best_scorecard": best_scorecard,

        "best_xgboost": best_xgboost,

        "model_fingerprints": fingerprints,

        "class_resampling": False,

        "hyperparameter_search": False,

        "probability_calibration": False,

        "decision_threshold_selected": False,

        "holdout_model_evaluation": False

    }

    (
        report_dir / "development_freeze.json"
    ).write_text(

        json.dumps(freeze, indent=2),

        encoding="utf-8"

    )

    for path, expected in protected.items():

        require(

            sha256_file(path) == expected,

            f"Protected artefact changed: {path.name}"

        )

    print("\n" + "=" * 75)
    print("CR2 - CORRECTED DEVELOPMENT COMPLETE")
    print("=" * 75)

    print("Models fitted: 5")
    print("Feature version: F1_v2")
    print("Training records:", len(train_ids))
    print("Model-selection records:", len(val_ids))
    print("Best scorecard:", best_scorecard)
    print("Best XGBoost:", best_xgboost)
    print("Ranking-selected champion:", champion)
    print("Portable development source: SAVED")
    print("Model fingerprints: SAVED")
    print("Original dataset: PRESERVED")
    print("Frozen partitions: PRESERVED")
    print("Hyperparameter search: NO")
    print("Class resampling: NO")
    print("Probability calibration: NO")
    print("Decision threshold selected: NO")
    print("Holdout model evaluation: NO")

    print("\nNEXT: CR3 - Probability calibration.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        required=True
    )

    arguments = parser.parse_args()

    main(arguments.root)
