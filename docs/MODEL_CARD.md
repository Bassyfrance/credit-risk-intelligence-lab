# Model card

**Research only.** The pre-registered fairness screen was not passed, so neither model is endorsed for operational lending. Costs and decisions are hypothetical.

## Model identity
- B2C_scorecard_F1: WoE logistic scorecard, 11 characteristics, historical points-to-PD mapping.
- B4_xgboost_F1: XGBoost, 30 corrected F1_v2 predictors; frozen fixed configuration (no hyperparameter search recorded; no class weighting recorded).
- Identity probability calibration selected for both on separate calibration evidence.
- The historical scorecard is the research reference; XGBoost is a research challenger. No deployable model was selected.

## Intended use
Education, reproducibility and historical retrospective comparison only. Not for actual approval/decline, pricing, limit setting, adverse-action notices, legal compliance certification, or processing live personal financial data.

## Results
| Metric | Scorecard estimate [95% CI] | XGBoost estimate [95% CI] |
| --- | --- | --- |
| roc_auc | 0.7640 [0.7421, 0.7837] | 0.7682 [0.7465, 0.7875] |
| average_precision | 0.5269 [0.4871, 0.5685] | 0.5522 [0.5124, 0.5913] |
| gini | 0.5280 [0.4842, 0.5674] | 0.5365 [0.4930, 0.5751] |
| ks | 0.4161 [0.3785, 0.4566] | 0.4284 [0.3932, 0.4677] |
| brier_score | 0.1445 [0.1351, 0.1537] | 0.1420 [0.1330, 0.1513] |
| log_loss | 0.4547 [0.4312, 0.4777] | 0.4491 [0.4256, 0.4731] |
| ece_10_bins | 0.0189 [0.0131, 0.0349] | 0.0210 [0.0137, 0.0357] |
| mean_pd | 0.2245 [0.2143, 0.2359] | 0.2240 [0.2133, 0.2360] |
| observed_default_rate | 0.2325 [0.2141, 0.2518] | 0.2325 [0.2141, 0.2518] |
| calibration_gap | -0.0080 [-0.0213, 0.0057] | -0.0086 [-0.0214, 0.0047] |

Calibration diagnostics (intercept and slope are diagnostic fits, not refitted model calibrators):
| model | calibration_intercept | calibration_slope | calibration_in_the_large | diagnostic_only |
| --- | --- | --- | --- | --- |
| B2C_scorecard_F1 | -0.0029 | 0.9459 | 0.0579 | Yes |
| B4_xgboost_F1 | -0.0339 | 0.9095 | 0.0633 | Yes |

## Features
Scorecard characteristics:
- latest_repayment_status
- prior_positive_delay_count
- zero_payment_count
- mean_payment_amount
- credit_limit
- payment_to_positive_bill_ratio
- mean_bill_limit_ratio
- bill_change_six_month
- latest_bill_limit_ratio
- zero_bill_count
- max_bill_amount

The 30-feature challenger uses the approved corrected financial feature family. No demographic predictor enters either model.

## Limitations and screening outcome
One historical random group-disjoint holdout; no external validation or observed lending economics. Error-rate disparities can coexist with subgroup calibration. Under-30 scorecard FPR gap replicated under a pointwise screen, not a definitive legal or causal conclusion. See FAIRNESS_REPORT.md. No group-specific thresholds, mitigation, retraining or score revision was performed after freeze.

## Frozen model fingerprints
- Scorecard: `14db24420bf2252760dbe5151d01bb33adce993abe6a9523e2a57538bb01a271`
- XGBoost: `96a2e65b896b23e723e5ebe74faa0772fcac13e26022275280898fbdb1f629be`
