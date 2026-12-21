# Reproducibility and evidence integrity

**Research only.** The pre-registered fairness screen was not passed, so neither model is endorsed for operational lending. Costs and decisions are hypothetical.

## Verify this package
Run `python verify_release.py` from its root. The [public manifest](../PROJECT_MANIFEST.json) lists the exact SHA-256 of each included file, excluding the manifest itself.

## Historical evaluation
The original project used a 30,000-account historical dataset, group-disjoint partitions, financial-only features, separate model selection and calibration, a frozen cost threshold, demographic and proxy audits, and one independent final holdout. The holdout freeze SHA-256 is `fcae9978d44c3d8a72b86d5ea1bab0ce740ba76a2a2f6ae5f25007815f6e0b81`.

## Evidence and scope
Selected aggregate CSV files are in [evidence](../evidence); figures are in [figures](../figures). Tables and figures can be inspected without loading individual records or models. The package contains reviewed modelling source but no model binaries, raw account records, or private audit working files. It is a verified documentation release candidate, not a standalone training reproduction or deployed model. A validated clean-room training reproduction is not provided. See the [pipeline guide](../PIPELINE_README.md) for historical fingerprint and environment limitations.

Public-facing wording and figures are derived from archived evidence. The fairness replication table retains numeric results with its internal disposition label translated into plain language. Cost and calibration-support plots are reporting-only renderings; no predictions or statistics were refit. Original model and evaluation artifacts were preserved.
