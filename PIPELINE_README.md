# Modelling source and reproduction boundary

**Research only. Neither model is endorsed for operational lending.**

This repository provides the early-stage audit, grouped partitioning and DuckDB feature-engineering code (five portable copies of the original notebook input cells), plus 11 byte-identical original modelling and evaluation scripts and the frozen fairness protocol. Historical reporting builders are excluded. The 11 original scripts retain their exact archived fingerprint checks.

## Execution order for code inspection

| Stage | Python source |
|---|---|
| CR0.1 | `pipeline/stage0_1_data_audit.py` |
| CR0.2 | `pipeline/stage0_2_feature_policy.py` |
| CR0.3 | `pipeline/stage0_3_frozen_partitions.py` |
| CR1.1 | `pipeline/stage1_1_sql_features.py` |
| CR1.2 | `pipeline/stage1_2_corrected_features.py` |
| CR2 | `pipeline/stage2_development.py` |
| CR2.2 | `pipeline/stage2_2_scorecard_audit.py` |
| CR2.3 | `pipeline/stage2_3_points_scorecard.py` |
| CR2.4 | `pipeline/stage2_4_coarse_scorecard.py` |
| CR3 | `pipeline/stage3_final_calibration.py` |
| CR4 | `pipeline/stage4_decision_analysis.py` |
| CR5a | `pipeline/stage5a_fairness_proxy.py` |
| CR5b | `pipeline/stage5b_explainability.py` |
| CR5b.1 | `pipeline/stage5b_1_reason_reporting.py` |
| CR6 | `pipeline/stage6_final_holdout.py` (archival inspection only; do not rerun the completed holdout) |
| Supplementary | `pipeline/stage8_2_supplementary_explanations.py` (archival inspection only) |

The fairness protocol is `protocols/preregistered_fairness_policy.json`, originally located under `reports/stage5/` in the private research workspace.

## Reproduction limitations

This is a source-inspection release, not a validated clean-room training reproduction. The early stages accept an explicit `--root` outside the repository, remove notebook package-install and mounting commands, and retain the original analytical implementation and data checks. They were syntax checked, not executed on account data. Historical later stages require fixed SHA-256 fingerprints of private/generated data, manifests and model artifacts. New training runs can produce different byte fingerprints because of dependency versions, serialization, environment and timestamps. A fresh run may stop at a historical fingerprint guard. Do not bypass those guards or rerun the completed original holdout.

`requirements-training.txt` is an unpinned dependency inventory except for the original explicitly installed legacy Excel reader; it is not a tested historical lock file. Training source must never be run as part of dashboard startup or CI. Automated tests cover the public dashboard, manifest integrity and source syntax only.

Use a separate workspace outside the repository for any authorized future reproduction. Generated datasets, partitions, models, SQL outputs and reports stay there. The dataset is the public UCI Default of Credit Card Clients dataset (https://doi.org/10.24432/C55S3H). The project does not bundle the data. The original finished evaluation is frozen and is not part of any new model-selection process.

[Source lineage manifest](PIPELINE_SOURCE_MANIFEST.json) provides original and release code fingerprints. See [data card](docs/DATA_CARD.md), [validation report](docs/VALIDATION_REPORT.md) and [dashboard guide](DASHBOARD_GUIDE.md).
