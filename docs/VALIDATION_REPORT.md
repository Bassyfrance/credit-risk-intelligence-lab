# Independent validation report

**Research only.** The pre-registered fairness screen was not passed, so neither model is endorsed for operational lending. Costs and decisions are hypothetical.

## Design
Frozen inference on 3,058 records with 711 defaults, 2,923 financial profile clusters. Observed prevalence 23.25%. 2,000 paired financial-profile cluster bootstrap draws (seed 2027); pointwise percentile 95% intervals. No tuning, recalibration, or model reselection.

## Predictive metrics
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

## Paired model differences: XGBoost minus scorecard
| metric | contrast | estimate | ci_lower | ci_upper | valid_bootstrap |
| --- | --- | --- | --- | --- | --- |
| roc_auc | XGBoost minus scorecard | 0.0042 | -0.0043 | 0.0125 | 2000.0000 |
| average_precision | XGBoost minus scorecard | 0.0253 | 0.0044 | 0.0433 | 2000.0000 |
| gini | XGBoost minus scorecard | 0.0085 | -0.0086 | 0.0250 | 2000.0000 |
| ks | XGBoost minus scorecard | 0.0123 | -0.0074 | 0.0353 | 2000.0000 |
| brier_score | XGBoost minus scorecard | -0.0025 | -0.0045 | -0.0004 | 2000.0000 |
| log_loss | XGBoost minus scorecard | -0.0057 | -0.0112 | 0.0000 | 2000.0000 |
| mean_pd | XGBoost minus scorecard | -0.0005 | -0.0033 | 0.0022 | 2000.0000 |
| observed_default_rate | XGBoost minus scorecard | 0.0000 | 0.0000 | 0.0000 | 2000.0000 |
| calibration_gap | XGBoost minus scorecard | -0.0005 | -0.0033 | 0.0022 | 2000.0000 |
| ece_10_bins | XGBoost minus scorecard | 0.0021 | -0.0104 | 0.0119 | 2000.0000 |

Use the paired interval rather than inferring significance from overlap of marginal model intervals. No equivalence or non-inferiority test was pre-specified.

## Decision-validation versus holdout
| model | metric | estimate | ci_lower | ci_upper | valid_bootstrap | decision_validation_value | holdout_minus_decision_validation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B2C_scorecard_F1 | roc_auc | 0.7640 | 0.7421 | 0.7837 | 2000.0000 | 0.7753 | -0.0113 |
| B2C_scorecard_F1 | average_precision | 0.5269 | 0.4871 | 0.5685 | 2000.0000 | 0.5269 | 0.0000 |
| B2C_scorecard_F1 | brier_score | 0.1445 | 0.1351 | 0.1537 | 2000.0000 | 0.1361 | 0.0084 |
| B2C_scorecard_F1 | log_loss | 0.4547 | 0.4312 | 0.4777 | 2000.0000 | 0.4335 | 0.0213 |
| B4_xgboost_F1 | roc_auc | 0.7682 | 0.7465 | 0.7875 | 2000.0000 | 0.7813 | -0.0130 |
| B4_xgboost_F1 | average_precision | 0.5522 | 0.5124 | 0.5913 | 2000.0000 | 0.5503 | 0.0020 |
| B4_xgboost_F1 | brier_score | 0.1420 | 0.1330 | 0.1513 | 2000.0000 | 0.1343 | 0.0077 |
| B4_xgboost_F1 | log_loss | 0.4491 | 0.4256 | 0.4731 | 2000.0000 | 0.4268 | 0.0223 |

## Calibration diagnostics
| model | calibration_intercept | calibration_slope | calibration_in_the_large | diagnostic_only |
| --- | --- | --- | --- | --- |
| B2C_scorecard_F1 | -0.0029 | 0.9459 | 0.0579 | Yes |
| B4_xgboost_F1 | -0.0339 | 0.9095 | 0.0633 | Yes |

Mean PD and observed default rate can differ across partitions. Reliability bins are equal-width. Bins with fewer than 30 records are displayed for transparency but not interpreted. XGBoost's highest bin contains exactly one record and its observed rate of 100% is not evidence of reliable extreme-risk calibration.
| model | bin | lower | upper | records | defaults | mean_pd | observed_default_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B2C_scorecard_F1 | 0.0000 | 0.0000 | 0.1000 | 800.0000 | 68.0000 | 0.0829 | 0.0850 |
| B2C_scorecard_F1 | 1.0000 | 0.1000 | 0.2000 | 1281.0000 | 192.0000 | 0.1365 | 0.1499 |
| B2C_scorecard_F1 | 2.0000 | 0.2000 | 0.3000 | 294.0000 | 80.0000 | 0.2503 | 0.2721 |
| B2C_scorecard_F1 | 3.0000 | 0.3000 | 0.4000 | 119.0000 | 38.0000 | 0.3451 | 0.3193 |
| B2C_scorecard_F1 | 4.0000 | 0.4000 | 0.5000 | 217.0000 | 110.0000 | 0.4444 | 0.5069 |
| B2C_scorecard_F1 | 5.0000 | 0.5000 | 0.6000 | 96.0000 | 55.0000 | 0.5478 | 0.5729 |
| B2C_scorecard_F1 | 6.0000 | 0.6000 | 0.7000 | 95.0000 | 54.0000 | 0.6519 | 0.5684 |
| B2C_scorecard_F1 | 7.0000 | 0.7000 | 0.8000 | 118.0000 | 84.0000 | 0.7467 | 0.7119 |
| B2C_scorecard_F1 | 8.0000 | 0.8000 | 0.9000 | 38.0000 | 30.0000 | 0.8288 | 0.7895 |
| B4_xgboost_F1 | 0.0000 | 0.0000 | 0.1000 | 962.0000 | 75.0000 | 0.0642 | 0.0780 |
| B4_xgboost_F1 | 1.0000 | 0.1000 | 0.2000 | 1031.0000 | 159.0000 | 0.1411 | 0.1542 |
| B4_xgboost_F1 | 2.0000 | 0.2000 | 0.3000 | 290.0000 | 77.0000 | 0.2434 | 0.2655 |
| B4_xgboost_F1 | 3.0000 | 0.3000 | 0.4000 | 225.0000 | 70.0000 | 0.3471 | 0.3111 |
| B4_xgboost_F1 | 4.0000 | 0.4000 | 0.5000 | 178.0000 | 87.0000 | 0.4448 | 0.4888 |
| B4_xgboost_F1 | 5.0000 | 0.5000 | 0.6000 | 114.0000 | 59.0000 | 0.5555 | 0.5175 |
| B4_xgboost_F1 | 6.0000 | 0.6000 | 0.7000 | 110.0000 | 73.0000 | 0.6503 | 0.6636 |
| B4_xgboost_F1 | 7.0000 | 0.7000 | 0.8000 | 104.0000 | 72.0000 | 0.7560 | 0.6923 |
| B4_xgboost_F1 | 8.0000 | 0.8000 | 0.9000 | 43.0000 | 38.0000 | 0.8227 | 0.8837 |
| B4_xgboost_F1 | 9.0000 | 0.9000 | 1.0000 | 1.0000 | 1.0000 | 0.9194 | 1.0000 |

![Final independent holdout](../figures/holdout_performance.png)

![Calibration with bin support](../figures/calibration_support.png)

## Interpretation
The final holdout is a replication of frozen modelling and decision evaluation, not a second chance to optimise. Both models have predictive signal on this dataset; neither is endorsed for real lending.
